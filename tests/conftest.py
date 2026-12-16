"""Fixtures communes : configuration et petit jeu DVF synthétique."""
import copy

import pandas as pd
import pytest

from src.config import load_config


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    # Sur un petit jeu synthétique, les percentiles 1 % / 99 % retireraient les lignes testées
    c["cleaning"]["price_m2_low_pct"] = 0.0
    c["cleaning"]["price_m2_high_pct"] = 1.0
    c["features"]["ref_min_sales"] = 2
    c["quality"]["min_rows_train"] = 1
    c["quality"]["min_rows_test"] = 1
    c["deployment"]["min_ventes_comparaison"] = 1
    # Itération 2 : une seule combinaison par grille et peu d'arbres (tests rapides)
    for spec in c["model"]["modeles"].values():
        if spec.get("grille"):
            spec["grille"] = {k: v[:1] for k, v in spec["grille"].items()}
        if "n_estimators" in (spec.get("fixe") or {}):
            spec["fixe"]["n_estimators"] = 5
    return c


def ligne(id_mutation, date, type_local, valeur=100_000, surface=50.0, pieces=2, nature="Vente",
          parcelle="87085000AB0001", cp="87000", lat=45.83, lon=1.26, voie="RUE TEST"):
    return {
        "id_mutation": id_mutation, "date_mutation": date, "nature_mutation": nature,
        "valeur_fonciere": valeur, "code_postal": cp, "code_commune": "87085", "id_parcelle": parcelle,
        "type_local": type_local, "surface_reelle_bati": surface if type_local in ("Appartement", "Maison") else None,
        "nombre_pieces_principales": pieces if type_local in ("Appartement", "Maison") else 0,
        "adresse_nom_voie": voie, "longitude": lon, "latitude": lat,
    }


@pytest.fixture
def brut():
    """Mutations couvrant chaque règle du nettoyage, de 2025-01 à 2026-06."""
    lignes = []
    # Ventes simples d'un appartement (+ dépendances), réparties dans le temps, deux sections
    for i, date in enumerate(pd.date_range("2025-01-01", periods=18, freq="MS") + pd.Timedelta(days=14)):
        section = "AB" if i % 2 else "CD"
        lignes.append(ligne(f"M{i}", date, "Appartement", valeur=100_000 + 1000 * (i % 6),
                            parcelle=f"87085000{section}0001"))
        if i % 3 == 0:
            lignes.append(ligne(f"M{i}", date, "Dépendance", valeur=100_000 + 1000 * (i % 6)))
    # Vente en bloc de deux appartements → retirée
    lignes += [ligne("BLOC", "2025-03-01", "Appartement", 300_000), ligne("BLOC", "2025-03-01", "Appartement", 300_000)]
    # Appartement + maison → retirée
    lignes += [ligne("MIX", "2025-03-02", "Appartement"), ligne("MIX", "2025-03-02", "Maison")]
    # Appartement + local commercial → retirée
    lignes += [ligne("COM", "2025-03-03", "Appartement", 900_000),
               ligne("COM", "2025-03-03", "Local industriel. commercial ou assimilé", 900_000)]
    # Échange → retirée ; prix trop bas → retirée ; coordonnées manquantes → retirée
    lignes.append(ligne("ECH", "2025-03-04", "Appartement", nature="Echange"))
    lignes.append(ligne("BAS", "2025-03-05", "Appartement", valeur=500))
    lignes.append(ligne("GEO", "2025-03-06", "Appartement", lat=None, lon=None))
    df = pd.DataFrame(lignes)
    df["date_mutation"] = pd.to_datetime(df["date_mutation"])
    return df
