"""Prétraitement : DVF brutes de Limoges → data/processed/base.parquet.

Règles (justifiées dans notebooks/01_eda.ipynb, section 9) :
1. nature_mutation == "Vente"
2. mutations à un seul logement (Maison ou Appartement), qui est un appartement ; on garde sa ligne
3. (décision du 15/12/2026) sans local commercial dans la mutation
4. prix et surface renseignés et > 0
5. bornes physiques de config.yaml (prix, surface)
6. coordonnées renseignées
7. split chronologique : les `test_months` derniers mois = test
8. prix au m² entre P1 et P99 (percentiles calculés sur le train, appliqués partout)
9. features, dont le prix au m² de référence par section cadastrale et le prix des ventes voisines
   (calculés sur le train uniquement)

Itération 2 : des ventes sont signalées, pas supprimées (« isoler avant de retirer », cours PDD) :
- `coherent` : au moins une pièce et 8 à 60 m² par pièce (les autres ne servent pas à apprendre) ;
- `coeur_marche` : prix au m² entre P5 et P95 du train (indicateur principal, filtre d'entraînement possible) ;
- `vente_serie` : au moins 3 ventes le même jour dans la même voie (suivies comme un segment).

Lancement : python -m src.preprocess
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.config import affiche, chemin, load_config
from src.features import add_model_features, fit_reference_tables, section_cadastrale

log = logging.getLogger(__name__)

# Codes lus en texte pour garder les zéros initiaux
DTYPES_TEXTE = {
    "id_mutation": str, "code_postal": str, "code_commune": str, "code_departement": str,
    "id_parcelle": str, "numero_disposition": str, "adresse_code_voie": str,
    "ancien_code_commune": str, "ancien_id_parcelle": str, "numero_volume": str,
}

COLONNES_SORTIE = [
    "id_mutation", "date_mutation", "valeur_fonciere", "surface_reelle_bati",
    "nombre_pieces_principales", "nb_dependances", "code_postal", "section", "adresse_nom_voie",
    "latitude", "longitude", "annee", "mois", "prix_m2", "prix_m2_ref_section", "pm2_voisins", "dist_voisins",
    "coherent", "coeur_marche", "vente_serie", "jeu",
]


def fichiers_bruts(cfg: dict) -> list[Path]:
    """Fichiers bruts de la commune (data/raw) + lots déjà ingérés par le pipeline (data/archive)."""
    commune = cfg["zone"]["commune"]
    raw = sorted(chemin(cfg["data"]["raw_dir"]).glob(f"dvf_*_{commune}.csv"))
    archive = sorted(chemin(cfg["data"]["archive_dir"]).glob("*.csv"))
    return raw + archive


def lire_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=DTYPES_TEXTE, low_memory=False)


def load_raw(cfg: dict, extra_files: list[Path] | None = None) -> pd.DataFrame:
    fichiers = fichiers_bruts(cfg) + list(extra_files or [])
    if not fichiers:
        raise FileNotFoundError("Aucun fichier DVF dans data/raw/ : lancer `python -m src.download`.")
    log.info("Lecture de %d fichier(s) : %s", len(fichiers), ", ".join(f.name for f in fichiers))
    # Pas de drop_duplicates() ligne à ligne : deux lignes identiques peuvent être deux biens distincts
    # (ex. deux dépendances sans numéro de lot). Un lot entrant qui recouvre des données déjà connues
    # est dédoublonné au niveau de la mutation : on n'ajoute que les id_mutation encore inconnus.
    morceaux, connues = [], set()
    for f in fichiers:
        lot = lire_csv(f)
        nouveau = ~lot["id_mutation"].isin(connues)
        if not nouveau.all():
            log.info("%s : %d ligne(s) de mutations déjà connues ignorée(s)", f.name, int((~nouveau).sum()))
        lot = lot[nouveau]
        connues.update(lot["id_mutation"].unique())
        morceaux.append(lot)
    df = pd.concat(morceaux, ignore_index=True)
    return typer(df)


def typer(df: pd.DataFrame) -> pd.DataFrame:
    """Types attendus par le prétraitement (un CSV sans valeur manquante serait lu en entiers)."""
    df = df.copy()
    df["date_mutation"] = pd.to_datetime(df["date_mutation"])
    for col in ("valeur_fonciere", "surface_reelle_bati", "nombre_pieces_principales", "latitude", "longitude"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


class Journal:
    """Garde le nombre de lignes après chaque étape (pour le rapport et le tableau de bord)."""

    def __init__(self) -> None:
        self.etapes: list[dict] = []

    def note(self, etape: str, df: pd.DataFrame) -> None:
        precedent = self.etapes[-1]["lignes"] if self.etapes else len(df)
        self.etapes.append({"etape": etape, "lignes": int(len(df)), "retirees": int(precedent - len(df))})
        log.info("%-60s %7d lignes (−%d)", etape, len(df), precedent - len(df))


def composition_mutations(ventes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Nombre de logements, d'appartements, de locaux commerciaux et de dépendances par mutation."""
    f = cfg["filters"]
    t = ventes["type_local"]
    cle = ventes["id_mutation"]
    return pd.DataFrame({
        "nb_logements": t.isin(f["logements"]).groupby(cle).sum(),
        "nb_cible": t.isin(f["type_local"]).groupby(cle).sum(),
        "nb_locaux_com": (t == f["local_commercial"]).groupby(cle).sum(),
        "nb_dependances": (t == f["dependance"]).groupby(cle).sum(),
    })


def split_chronologique(df: pd.DataFrame, test_months: int) -> tuple[pd.Series, pd.Timestamp]:
    """Les `test_months` derniers mois civils (selon la date max) forment le test."""
    dernier_mois = df["date_mutation"].max().to_period("M")
    debut_test = (dernier_mois - (test_months - 1)).to_timestamp()
    jeu = pd.Series("train", index=df.index).where(df["date_mutation"] < debut_test, "test")
    return jeu, debut_test


def preprocess(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Retourne (jeu nettoyé avec features, tables de référence, résumé du nettoyage)."""
    f, c = cfg["filters"], cfg["cleaning"]
    df = typer(df)
    j = Journal()
    j.note("0. Données brutes", df)

    ventes = df[df["nature_mutation"] == f["nature_mutation"]]
    j.note(f"1. nature_mutation == {f['nature_mutation']}", ventes)

    compo = composition_mutations(ventes, cfg)
    mono = compo[(compo["nb_logements"] == 1) & (compo["nb_cible"] == 1)]
    d = ventes[ventes["id_mutation"].isin(mono.index) & ventes["type_local"].isin(f["type_local"])].copy()
    j.note("2. Mutations à un seul logement, qui est un appartement", d)

    if f.get("exclude_local_commercial", False):
        avec_com = compo.index[compo["nb_locaux_com"] > 0]
        d = d[~d["id_mutation"].isin(avec_com)]
        j.note("3. Sans local commercial dans la mutation", d)

    d = d[d["valeur_fonciere"].gt(0) & d["surface_reelle_bati"].gt(0)]
    j.note("4. Prix et surface renseignés et > 0", d)

    d = d[d["valeur_fonciere"].ge(c["min_price"])
          & d["surface_reelle_bati"].between(c["min_surface"], c["max_surface"])]
    prix_min = f"{c['min_price']:,}".replace(",", "\u202f")   # 10 000 (espace fine insécable)
    j.note(f"5. Prix ≥ {prix_min} €, surface entre {c['min_surface']} et {c['max_surface']} m²", d)

    d = d.dropna(subset=["latitude", "longitude", "code_postal", "id_parcelle", "nombre_pieces_principales"])
    j.note("6. Coordonnées, code postal, parcelle et pièces renseignés", d)

    # Colonnes dérivées
    d["nb_dependances"] = d["id_mutation"].map(compo["nb_dependances"]).astype(int)
    d["section"] = section_cadastrale(d["id_parcelle"]).astype(str)
    d["annee"] = d["date_mutation"].dt.year
    d["mois"] = d["date_mutation"].dt.month
    d["prix_m2"] = d["valeur_fonciere"] / d["surface_reelle_bati"]

    # Itération 2 : règle de cohérence surface / pièces et ventes en série (signalées, pas supprimées)
    pieces = d["nombre_pieces_principales"]
    m2_par_piece = d["surface_reelle_bati"] / pieces.clip(lower=1)
    d["coherent"] = pieces.ge(1) & m2_par_piece.between(c["min_m2_par_piece"], c["max_m2_par_piece"])
    taille_serie = d.groupby(["date_mutation", d["adresse_nom_voie"].fillna("")])["id_mutation"].transform("size")
    d["vente_serie"] = taille_serie.ge(c["serie_min_ventes"]) & d["adresse_nom_voie"].notna()

    # Split chronologique AVANT de calculer quoi que ce soit à partir de la cible
    d["jeu"], debut_test = split_chronologique(d, cfg["split"]["test_months"])

    train_pm2 = d.loc[d["jeu"] == "train", "prix_m2"]
    bas, haut = train_pm2.quantile([c["price_m2_low_pct"], c["price_m2_high_pct"]])
    coeur_bas, coeur_haut = train_pm2.quantile([c["core_low_pct"], c["core_high_pct"]])
    d = d[d["prix_m2"].between(bas, haut)]
    j.note(f"7. Prix au m² entre P{c['price_m2_low_pct'] * 100:g} et P{c['price_m2_high_pct'] * 100:g} "
           f"du train ({bas:.0f} – {haut:.0f} €/m²)", d)
    d["coeur_marche"] = d["prix_m2"].between(coeur_bas, coeur_haut)

    tables = fit_reference_tables(d, cfg)
    d = add_model_features(d, tables)
    d = d[COLONNES_SORTIE].sort_values("date_mutation").reset_index(drop=True)
    d["nombre_pieces_principales"] = d["nombre_pieces_principales"].astype(int)
    for col in ("coherent", "coeur_marche", "vente_serie"):
        d[col] = d[col].astype(bool)

    par_jeu = lambda col, valeur=True: {jeu: int((g[col] == valeur).sum()) for jeu, g in d.groupby("jeu")}  # noqa: E731
    resume = {
        "etapes": j.etapes,
        "nb_lignes": int(len(d)),
        "nb_train": int((d["jeu"] == "train").sum()),
        "nb_test": int((d["jeu"] == "test").sum()),
        "periode": [str(d["date_mutation"].min().date()), str(d["date_mutation"].max().date())],
        "debut_test": str(debut_test.date()),
        "bornes_prix_m2": [round(float(bas), 1), round(float(haut), 1)],
        # Itération 2 : ventes signalées (gardées dans les données)
        "bornes_coeur_marche": [round(float(coeur_bas), 1), round(float(coeur_haut), 1)],
        "regle_coherence_m2_par_piece": [c["min_m2_par_piece"], c["max_m2_par_piece"]],
        "nb_coeur_marche": par_jeu("coeur_marche"),
        "nb_incoherentes": par_jeu("coherent", False),
        "nb_ventes_serie": par_jeu("vente_serie"),
        "prix_m2_global_train": round(tables["prix_m2_global"], 1),
        "nb_sections": int(d["section"].nunique()),
        "nb_sections_fiables": int(sum(n >= tables["ref_min_sales"] for n in tables["nb_ventes_section"].values())),
    }
    return d, tables, resume


def run(cfg: dict, version: str | None = None, extra_files: list[Path] | None = None) -> dict:
    df = load_raw(cfg, extra_files)
    base, _, resume = preprocess(df, cfg)
    out = chemin(cfg["data"]["processed_dir"]) / "base.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    base.to_parquet(out, index=False)
    log.info("Écrit %s (%d lignes : %d train, %d test)", affiche(out),
             resume["nb_lignes"], resume["nb_train"], resume["nb_test"])

    # Résumé du dernier prétraitement (versionné avec base.parquet, repris dans models/v<N>/metrics.json)
    texte = json.dumps(resume, ensure_ascii=False, indent=2)
    (out.parent / "preprocess.json").write_text(texte, encoding="utf-8")
    if version:
        (chemin(cfg["paths"]["reports_dir"]) / f"preprocess_{version}.json").write_text(texte, encoding="utf-8")
    return resume


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", help="version du modèle visée (nom du rapport), ex. v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(load_config(), args.version)


if __name__ == "__main__":
    main()
