"""Estimation du prix d'un appartement avec la version servie du modèle (models/registry.json → "current").

Pour une date de vente postérieure à la dernière vente vue par le modèle, l'estimation est projetée :
prix au niveau du dernier mois connu, actualisé avec l'inflation (IPC INSEE, voir src/features.projeter).
Les dates sont acceptées jusqu'à `projection.date_max` de config.yaml (fin 2026).

Les versions de l'itération 2 (v3 et suivantes) ajoutent le prix des 10 ventes voisines ; celles de l'itération 1
(v1, v2) restent utilisables (src/modeles.charger_version).

Utilisé par l'app Streamlit ; utilisable aussi en ligne de commande :
    python -m src.predict --surface 60 --pieces 3 --voie "AV DU GENERAL LECLERC" [--date 2026-11-15]
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from src.config import load_config
from src.features import add_model_features, parametres_projection, projeter, section_la_plus_proche
from src.modeles import NOMS, charger_version
from src.package import load_registry, version_dir

# Abréviations des types de voie DVF → libellé lisible (pour la liste déroulante de l'app)
TYPES_VOIE = {
    "ALL": "Allée", "AV": "Avenue", "BD": "Boulevard", "CAR": "Carrefour", "CHE": "Chemin", "CHEM": "Chemin",
    "CITE": "Cité", "CRS": "Cours", "DOM": "Domaine", "ESP": "Esplanade", "FG": "Faubourg", "HAM": "Hameau",
    "IMP": "Impasse", "LOT": "Lotissement", "PAS": "Passage", "PL": "Place", "PROM": "Promenade",
    "QUA": "Quartier", "R": "Rue", "RES": "Résidence", "RPT": "Rond-point", "RTE": "Route", "SQ": "Square",
    "SENT": "Sentier", "VLA": "Villa",
}
MOTS_MINUSCULES = {"de", "du", "des", "la", "le", "les", "et", "a", "au", "aux", "en", "sur", "sous"}


def libelle_voie(nom: str) -> str:
    """'AV DU GENERAL LECLERC' → 'Avenue du General Leclerc'."""
    mots = nom.split()
    if mots and mots[0] in TYPES_VOIE:
        mots[0] = TYPES_VOIE[mots[0]]
    sortie = []
    for i, m in enumerate(mots):
        bas = m.lower()
        if i > 0 and bas in MOTS_MINUSCULES:
            sortie.append(bas)
        else:
            # D'ARSONVAL → d'Arsonval ; JEAN-JAURES → Jean-Jaures
            sortie.append(re.sub(r"(^|[-'])(\w)", lambda g: g.group(1) + g.group(2).upper(), bas))
            if i > 0 and re.match(r"^[dl]'", bas):
                sortie[-1] = bas[:2] + sortie[-1][2:]
    return " ".join(sortie)


@dataclass
class Estimation:
    surface: float
    pieces: int
    dependances: int
    date_vente: date
    prix: float
    prix_bas: float
    prix_haut: float
    prix_m2: float
    prix_m2_ref_section: float
    section: str
    code_postal: str
    latitude: float
    longitude: float
    version: str
    modele: str
    autres_modeles: dict = field(default_factory=dict)   # nom du modèle → prix estimé (second avis)
    # Projection dans le temps : vente postérieure à la dernière vente vue par le modèle (date_donnees)
    projete: bool = False
    date_donnees: date | None = None
    coef_inflation: float = 1.0          # IPC du mois de la vente / IPC du dernier mois connu
    ipc_extrapole: bool = False          # IPC du mois de la vente pas encore publié (prolongé)
    pm2_voisins: float | None = None     # prix au m² médian des 10 ventes voisines (versions de l'itération 2)


class Estimateur:
    """Charge une version du modèle (le modèle servi + les autres modèles de la version) et ses objets
    de prétraitement."""

    def __init__(self, version: str | None = None, cfg: dict | None = None) -> None:
        self.cfg = cfg or load_config()
        registry = load_registry(self.cfg)
        self.version = version or registry["current"]
        if not self.version:
            raise FileNotFoundError("Aucun modèle servi : lancer `python -m src.pipeline`.")
        dossier = version_dir(self.cfg, self.version)
        self.metrics = json.loads((dossier / "metrics.json").read_text(encoding="utf-8"))
        self.nom_modele = self.metrics["modele_servi"]
        self.modeles, prep = charger_version(dossier)
        self.modele = self.modeles[self.nom_modele]
        self.tables = prep["tables"]
        # Projection : paramètres sauvegardés avec le modèle (ceux de config.yaml pour une version plus ancienne)
        self.projection = prep.get("projection") or parametres_projection(self.cfg)
        self.date_max_donnees = date.fromisoformat(self.tables["date_max_train"])
        self.date_max_estimation = date.fromisoformat(str(self.cfg["projection"]["date_max"]))
        voies = self.tables["voies"].copy()
        voies["libelle"] = voies["adresse_nom_voie"].map(libelle_voie) + " (" + voies["code_postal"] + ")"
        self.voies = voies.sort_values("libelle").reset_index(drop=True)

    def localiser_voie(self, nom_voie: str) -> dict:
        ligne = self.voies[self.voies["adresse_nom_voie"] == nom_voie]
        if ligne.empty:
            raise ValueError(f"Voie inconnue : {nom_voie}")
        r = ligne.iloc[0]
        return {"latitude": float(r["latitude"]), "longitude": float(r["longitude"]),
                "section": str(r["section"]), "code_postal": str(r["code_postal"])}

    def localiser_point(self, latitude: float, longitude: float) -> dict:
        section, code_postal = section_la_plus_proche(latitude, longitude, self.tables)
        return {"latitude": latitude, "longitude": longitude, "section": section, "code_postal": code_postal}

    def _features(self, surfaces, pieces: int, dependances: int, lieu: dict, jour: date) -> pd.DataFrame:
        """Variables du modèle : saisies, prix de référence de la section et prix des ventes voisines."""
        return add_model_features(pd.DataFrame([{
            "surface_reelle_bati": float(s), "nombre_pieces_principales": int(pieces),
            "nb_dependances": int(dependances), "latitude": lieu["latitude"], "longitude": lieu["longitude"],
            "annee": jour.year, "mois": jour.month, "section": lieu["section"], "code_postal": lieu["code_postal"],
        } for s in surfaces]), self.tables)

    def _predire(self, nom: str, X: pd.DataFrame, jour: date) -> np.ndarray:
        """Prix en euros, projeté si `jour` est postérieur à la dernière vente vue par le modèle."""
        X, coef = projeter(X, [pd.Timestamp(jour)] * len(X), self.date_max_donnees, self.projection)
        return self.modeles[nom].predire_euros(X) * coef

    def estimer(self, surface: float, pieces: int, dependances: int = 0, voie: str | None = None,
                latitude: float | None = None, longitude: float | None = None,
                date_vente: date | None = None) -> Estimation:
        c = self.cfg["cleaning"]
        if not c["min_surface"] <= surface <= c["max_surface"]:
            raise ValueError(f"La surface doit être entre {c['min_surface']} et {c['max_surface']} m².")
        if pieces < 0 or dependances < 0:
            raise ValueError("Le nombre de pièces et de dépendances doit être positif.")
        if voie:
            lieu = self.localiser_voie(voie)
        elif latitude is not None and longitude is not None:
            lieu = self.localiser_point(latitude, longitude)
        else:
            raise ValueError("Indiquer une voie ou des coordonnées.")
        jour = date_vente or min(date.today(), self.date_max_estimation)
        if jour > self.date_max_estimation:
            raise ValueError(f"Pas d'estimation après le {self.date_max_estimation:%d/%m/%Y} : au-delà, il faudrait "
                             "prévoir le marché (taux, conjoncture), ce que les données DVF ne permettent pas.")

        X = self._features([surface], pieces, dependances, lieu, jour)
        prix = float(self._predire(self.nom_modele, X, jour)[0])
        autres = {nom: float(self._predire(nom, X, jour)[0]) for nom in self.modeles if nom != self.nom_modele}
        _, coef = projeter(X, [pd.Timestamp(jour)], self.date_max_donnees, self.projection)
        dernier_ipc = self.projection.get("ipc_dernier_mois")
        inter = self.metrics["intervalle"]
        return Estimation(
            surface=float(surface), pieces=int(pieces), dependances=int(dependances), date_vente=jour,
            prix=prix, prix_bas=prix * inter["ratio_bas"], prix_haut=prix * inter["ratio_haut"],
            prix_m2=prix / surface, prix_m2_ref_section=float(X["prix_m2_ref_section"].iat[0]),
            section=lieu["section"], code_postal=lieu["code_postal"], latitude=lieu["latitude"],
            longitude=lieu["longitude"], version=self.version, modele=self.nom_modele, autres_modeles=autres,
            projete=jour > self.date_max_donnees, date_donnees=self.date_max_donnees, coef_inflation=float(coef[0]),
            ipc_extrapole=bool(jour > self.date_max_donnees and dernier_ipc and f"{jour:%Y-%m}" > dernier_ipc),
            pm2_voisins=float(X["pm2_voisins"].iat[0]) if "pm2_voisins" in X else None,
        )

    def courbe_surface(self, e: Estimation, facteurs=np.linspace(0.6, 1.4, 33)) -> pd.DataFrame:
        """Prix estimé par chaque modèle quand seule la surface varie (même adresse, pièces, date)."""
        c = self.cfg["cleaning"]
        surfaces = np.clip(np.round(e.surface * facteurs), c["min_surface"], c["max_surface"])
        lieu = {"latitude": e.latitude, "longitude": e.longitude, "section": e.section, "code_postal": e.code_postal}
        X = self._features(surfaces, e.pieces, e.dependances, lieu, e.date_vente)
        return pd.concat([pd.DataFrame({"surface": surfaces, "modele": nom,
                                        "prix": self._predire(nom, X, e.date_vente)})
                          for nom in self.modeles], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimer le prix d'un appartement à Limoges")
    parser.add_argument("--surface", type=float, required=True)
    parser.add_argument("--pieces", type=int, required=True)
    parser.add_argument("--dependances", type=int, default=0)
    parser.add_argument("--voie", help="nom de voie DVF, ex. 'AV DU GENERAL LECLERC'")
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--date", type=date.fromisoformat, help="date de la vente AAAA-MM-JJ (défaut : aujourd'hui)")
    a = parser.parse_args()
    e = Estimateur().estimer(a.surface, a.pieces, a.dependances, a.voie, a.lat, a.lon, a.date)
    print(f"{e.prix:,.0f} € (fourchette {e.prix_bas:,.0f} – {e.prix_haut:,.0f} €), {e.prix_m2:,.0f} €/m², "
          f"section {e.section[-2:]}, modèle {NOMS.get(e.modele, e.modele)} {e.version}".replace(",", " "))
    if e.projete:
        inflation = f"{100 * (e.coef_inflation - 1):+.2f} %".replace(".", ",")
        prolonge = ", IPC du mois pas encore publié, prolongé" if e.ipc_extrapole else ""
        print(f"Vente du {e.date_vente:%d/%m/%Y}, après la dernière vente connue du modèle "
              f"({e.date_donnees:%d/%m/%Y}) : prix actualisé avec l'inflation ({inflation}{prolonge}).")


if __name__ == "__main__":
    main()
