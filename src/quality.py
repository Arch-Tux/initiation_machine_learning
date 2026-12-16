"""Contrôles qualité (porte de qualité du pipeline).

Deux niveaux :
- données brutes (fichiers de data/raw, data/archive et lots entrants de data/incoming) :
  schéma, commune, dates, taux de manquants et part d'outliers sur les appartements ;
- jeu nettoyé (data/processed/base.parquet) : schéma et types, manquants, taille du train et du test,
  prix au m² dans les bornes, appartements à 0 pièce.

Le rapport est écrit dans reports/quality_<version>.json. Le script sort avec le code 1 si une règle
bloquante n'est pas respectée (schéma faux, manquants au-delà du seuil, jeu trop petit) : c'est la porte
de qualité du CI.

Lancement : python -m src.quality [--version v1] [--incoming data/incoming/lot.csv ...]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
from pandas.api import types as ptypes

from src.config import affiche, chemin, load_config
from src.preprocess import fichiers_bruts, lire_csv

log = logging.getLogger(__name__)

# Schéma attendu du jeu nettoyé : colonne -> test de type
SCHEMA_TRAITE = {
    "id_mutation": ptypes.is_object_dtype,
    "date_mutation": ptypes.is_datetime64_any_dtype,
    "valeur_fonciere": ptypes.is_float_dtype,
    "surface_reelle_bati": ptypes.is_float_dtype,
    "nombre_pieces_principales": ptypes.is_integer_dtype,
    "nb_dependances": ptypes.is_integer_dtype,
    "code_postal": ptypes.is_object_dtype,
    "section": ptypes.is_object_dtype,
    "latitude": ptypes.is_float_dtype,
    "longitude": ptypes.is_float_dtype,
    "annee": ptypes.is_integer_dtype,
    "mois": ptypes.is_integer_dtype,
    "prix_m2": ptypes.is_float_dtype,
    "prix_m2_ref_section": ptypes.is_float_dtype,
    # Itération 2 : prix des ventes voisines et ventes signalées par le prétraitement
    "pm2_voisins": ptypes.is_float_dtype,
    "dist_voisins": ptypes.is_float_dtype,
    "coherent": ptypes.is_bool_dtype,
    "coeur_marche": ptypes.is_bool_dtype,
    "vente_serie": ptypes.is_bool_dtype,
    "jeu": ptypes.is_object_dtype,
}


def _controle(nom: str, ok: bool, valeur, seuil=None, bloquant: bool = True) -> dict:
    statut = "ok" if ok else ("erreur" if bloquant else "alerte")
    return {"controle": nom, "statut": statut, "valeur": valeur, "seuil": seuil, "bloquant": bloquant}


def check_raw(df: pd.DataFrame, cfg: dict, nom: str = "données brutes") -> dict:
    """Contrôle un fichier (ou un ensemble de fichiers) DVF brut."""
    q, f, c = cfg["quality"], cfg["filters"], cfg["cleaning"]
    controles = []

    manquantes = [col for col in q["required_raw_columns"] if col not in df.columns]
    controles.append(_controle("colonnes obligatoires présentes", not manquantes, manquantes or "toutes"))
    if manquantes:  # inutile d'aller plus loin
        return {"source": nom, "nb_lignes": int(len(df)), "controles": controles}

    communes = sorted(df["code_commune"].astype(str).unique().tolist())
    controles.append(_controle("commune attendue uniquement", communes == [cfg["zone"]["commune"]], communes,
                               cfg["zone"]["commune"]))

    dates = pd.to_datetime(df["date_mutation"], errors="coerce")
    controles.append(_controle("dates valides", bool(dates.notna().all()), int(dates.isna().sum()), 0))

    apparts = df[(df["nature_mutation"] == f["nature_mutation"]) & df["type_local"].isin(f["type_local"])]
    controles.append(_controle("au moins une vente d'appartement", len(apparts) > 0, int(len(apparts)), 1))
    if len(apparts):
        for col in ("valeur_fonciere", "surface_reelle_bati"):
            pct = round(100 * float(apparts[col].isna().mean()), 2)
            controles.append(_controle(f"% manquants {col} (appartements)", pct <= q["max_missing_pct_raw"], pct,
                                       q["max_missing_pct_raw"]))
        pct_geo = round(100 * float(apparts[["latitude", "longitude"]].isna().any(axis=1).mean()), 2)
        controles.append(_controle("% coordonnées manquantes (appartements)", pct_geo <= q["max_missing_pct_raw"],
                                   pct_geo, q["max_missing_pct_raw"]))
        # Outliers : informatifs (le prétraitement les retire), pas bloquants
        prix_bas = round(100 * float((apparts["valeur_fonciere"] < c["min_price"]).mean()), 2)
        controles.append(_controle(f"% prix < {c['min_price']} € (retirés au prétraitement)", True, prix_bas,
                                   bloquant=False))
        hors_surface = ~apparts["surface_reelle_bati"].between(c["min_surface"], c["max_surface"])
        controles.append(_controle("% surfaces hors bornes (retirées au prétraitement)", True,
                                   round(100 * float(hors_surface.mean()), 2), bloquant=False))

    return {
        "source": nom,
        "nb_lignes": int(len(df)),
        "nb_ventes_appartements": int(len(apparts)),
        "periode": [str(dates.min().date()), str(dates.max().date())] if dates.notna().any() else None,
        "controles": controles,
    }


def check_processed(df: pd.DataFrame, cfg: dict) -> dict:
    """Contrôle le jeu nettoyé produit par src/preprocess.py."""
    q = cfg["quality"]
    controles = []

    absentes = [col for col in SCHEMA_TRAITE if col not in df.columns]
    mauvais_type = [col for col, test in SCHEMA_TRAITE.items() if col in df.columns and not test(df[col])]
    controles.append(_controle("schéma (colonnes)", not absentes, absentes or "toutes"))
    controles.append(_controle("schéma (types)", not mauvais_type, mauvais_type or "ok"))
    if absentes:
        return {"source": "data/processed/base.parquet", "nb_lignes": int(len(df)), "controles": controles}

    manquants = (df[list(SCHEMA_TRAITE)].isna().mean() * 100).round(2)
    pire = manquants.idxmax()
    controles.append(_controle(f"% manquants max (colonne {pire})", manquants.max() <= q["max_missing_pct"],
                               float(manquants.max()), q["max_missing_pct"]))

    n_train, n_test = int((df["jeu"] == "train").sum()), int((df["jeu"] == "test").sum())
    controles.append(_controle("taille du train", n_train >= q["min_rows_train"], n_train, q["min_rows_train"]))
    controles.append(_controle("taille du test", n_test >= q["min_rows_test"], n_test, q["min_rows_test"]))

    chevauchement = (df["jeu"] == "train").any() and (df["jeu"] == "test").any() and \
        df.loc[df["jeu"] == "train", "date_mutation"].max() >= df.loc[df["jeu"] == "test", "date_mutation"].min()
    controles.append(_controle("split chronologique (train avant test)", not chevauchement, bool(not chevauchement)))

    c = cfg["cleaning"]
    hors_bornes = ~df["valeur_fonciere"].ge(c["min_price"]) | \
        ~df["surface_reelle_bati"].between(c["min_surface"], c["max_surface"])
    controles.append(_controle("prix et surfaces dans les bornes", not hors_bornes.any(), int(hors_bornes.sum()), 0))

    zero_pieces = round(100 * float((df["nombre_pieces_principales"] == 0).mean()), 2)
    controles.append(_controle("% appartements à 0 pièce principale", zero_pieces <= 1.0, zero_pieces, 1.0,
                               bloquant=False))

    # Itération 2 : ventes isolées par la règle de cohérence (pas retirées), cœur de marché, ventes en série
    incoherentes = round(100 * float((~df["coherent"]).mean()), 2)
    controles.append(_controle("% ventes incohérentes surface / pièces (isolées de l'entraînement)",
                               incoherentes <= 5.0, incoherentes, 5.0, bloquant=False))
    coeur_test = df.loc[df["jeu"] == "test", "coeur_marche"]
    if len(coeur_test):
        pct_coeur = round(100 * float(coeur_test.mean()), 2)
        controles.append(_controle("% du test dans le cœur de marché (P5 – P95 du train)", pct_coeur >= 80.0,
                                   pct_coeur, 80.0, bloquant=False))
    controles.append(_controle("% ventes en série (≥ 3 le même jour dans la même voie)", True,
                               round(100 * float(df["vente_serie"].mean()), 2), bloquant=False))

    # Dérive : écart entre le prix au m² médian du test et celui du train (informatif)
    med = df.groupby("jeu")["prix_m2"].median()
    if {"train", "test"} <= set(med.index):
        derive = round(100 * float(med["test"] / med["train"] - 1), 2)
        controles.append(_controle("% écart prix au m² médian test / train", abs(derive) <= 10, derive, 10,
                                   bloquant=False))

    # Série IPC (projection dans le temps) : présente, et publiée au moins jusqu'au dernier mois des données
    p = cfg.get("projection", {})
    if p.get("methode") == "ipc":
        f = chemin(p["ipc_file"])
        controles.append(_controle("série IPC INSEE présente (projection)", f.exists(), affiche(f)))
        if f.exists():
            dernier = str(pd.read_csv(f, dtype={"mois": str})["mois"].max())
            mois_donnees = df["date_mutation"].max().strftime("%Y-%m")
            controles.append(_controle("IPC publié jusqu'au dernier mois des données", dernier >= mois_donnees,
                                       dernier, mois_donnees, bloquant=False))

    return {
        "source": "data/processed/base.parquet",
        "nb_lignes": int(len(df)),
        "nb_train": n_train,
        "nb_test": n_test,
        "manquants_pct": manquants[manquants > 0].to_dict(),
        "controles": controles,
    }


def statut_global(*rapports: dict) -> str:
    statuts = [c["statut"] for r in rapports for c in r["controles"]]
    if "erreur" in statuts:
        return "erreur"
    return "alerte" if "alerte" in statuts else "ok"


def run_raw(cfg: dict, incoming: list[Path] | None = None) -> dict:
    """Contrôle chaque lot entrant séparément, puis l'ensemble des données brutes."""
    rapports = [check_raw(lire_csv(f), cfg, f"lot entrant {f.name}") for f in incoming or []]
    tous = [lire_csv(f) for f in fichiers_bruts(cfg) + list(incoming or [])]
    rapports.append(check_raw(pd.concat(tous, ignore_index=True), cfg, "ensemble des données brutes"))
    return {"statut": statut_global(*rapports), "rapports": rapports}


def run_processed(cfg: dict) -> dict:
    df = pd.read_parquet(chemin(cfg["data"]["processed_dir"]) / "base.parquet")
    rapport = check_processed(df, cfg)
    return {"statut": statut_global(rapport), "rapports": [rapport]}


def ecrire_rapport(cfg: dict, version: str, contenu: dict) -> Path:
    out = chemin(cfg["paths"]["reports_dir"]) / f"quality_{version}.json"
    out.write_text(json.dumps(contenu, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return out


def afficher(resultat: dict) -> None:
    for r in resultat["rapports"]:
        log.info("— %s (%d lignes)", r["source"], r["nb_lignes"])
        for c in r["controles"]:
            marque = {"ok": "OK ", "alerte": "!! ", "erreur": "KO "}[c["statut"]]
            seuil = f" (seuil {c['seuil']})" if c["seuil"] is not None else ""
            log.info("   %s %s : %s%s", marque, c["controle"], c["valeur"], seuil)


def main() -> None:
    parser = argparse.ArgumentParser(description="Contrôles qualité (porte de qualité du pipeline)")
    parser.add_argument("--version", default="courant", help="suffixe du rapport, ex. v1")
    parser.add_argument("--incoming", nargs="*", type=Path, default=[], help="lots entrants à contrôler")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()

    brut = run_raw(cfg, args.incoming)
    afficher(brut)
    contenu = {"brut": brut}
    base = chemin(cfg["data"]["processed_dir"]) / "base.parquet"
    if base.exists():
        traite = run_processed(cfg)
        afficher(traite)
        contenu["traite"] = traite
    contenu["statut"] = statut_global(*[r for v in contenu.values() for r in v["rapports"]])
    out = ecrire_rapport(cfg, args.version, contenu)
    log.info("Statut : %s → %s", contenu["statut"].upper(), affiche(out))
    if contenu["statut"] == "erreur":
        sys.exit(1)


if __name__ == "__main__":
    main()
