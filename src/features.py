"""Features partagées entre l'entraînement (src/preprocess.py) et la prédiction (src/predict.py).

Les "objets de prétraitement" sont les tables de référence calculées sur le jeu d'entraînement :
- prix au m² médian par section cadastrale (avec repli sur la médiane globale) ;
- localisation des voies (pour que l'utilisateur de l'app choisisse une rue au lieu de coordonnées) ;
- points de vente (lat/lon → section cadastrale la plus proche).
Ils sont sauvegardés avec le modèle (models/v<N>/preprocessing.joblib).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def section_cadastrale(id_parcelle: pd.Series) -> pd.Series:
    """Section cadastrale = 5 car. de la commune + 3 de préfixe + 2 de section (ex. 87085000AB)."""
    return id_parcelle.astype("string").str[:10]


def feature_columns(cfg: dict) -> tuple[list[str], list[str]]:
    return list(cfg["features"]["numeric"]), list(cfg["features"]["categorical"])


def fit_reference_tables(df: pd.DataFrame, cfg: dict) -> dict:
    """Calcule les tables de référence.

    Le prix au m² de référence n'utilise QUE les lignes du jeu d'entraînement (sinon fuite de données).
    Les tables de localisation (voies, points) n'utilisent pas la cible : on prend toutes les lignes.
    """
    train = df[df["jeu"] == "train"]
    par_section = train.groupby("section")["prix_m2"].agg(["count", "median"])
    min_ventes = int(cfg["features"]["ref_min_sales"])

    voies = (
        df.dropna(subset=["adresse_nom_voie"])
        .groupby("adresse_nom_voie")
        .agg(
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            section=("section", lambda s: s.mode().iat[0]),
            code_postal=("code_postal", lambda s: s.mode().iat[0]),
            nb_ventes=("id_mutation", "size"),
        )
        .reset_index()
        .sort_values("adresse_nom_voie")
    )

    return {
        "prix_m2_global": float(train["prix_m2"].median()),
        "prix_m2_section": par_section["median"].round(1).to_dict(),
        "nb_ventes_section": par_section["count"].astype(int).to_dict(),
        "ref_min_sales": min_ventes,
        "voies": voies.reset_index(drop=True),
        "points": df[["latitude", "longitude", "section", "code_postal"]].reset_index(drop=True),
        "date_max_train": str(train["date_mutation"].max().date()),
        "date_max": str(df["date_mutation"].max().date()),
    }


def prix_m2_reference(sections: pd.Series, tables: dict) -> pd.Series:
    """Prix au m² de référence de chaque section (médiane globale si section inconnue ou trop petite)."""
    fiables = {
        s: v for s, v in tables["prix_m2_section"].items()
        if tables["nb_ventes_section"].get(s, 0) >= tables["ref_min_sales"]
    }
    return sections.map(fiables).astype(float).fillna(tables["prix_m2_global"])


def add_model_features(df: pd.DataFrame, tables: dict) -> pd.DataFrame:
    """Ajoute les features qui dépendent des tables de référence."""
    out = df.copy()
    out["prix_m2_ref_section"] = prix_m2_reference(out["section"], tables)
    return out


def section_la_plus_proche(lat: float, lon: float, tables: dict) -> tuple[str, str]:
    """Section cadastrale et code postal de la vente connue la plus proche d'un point (lat, lon)."""
    pts = tables["points"].dropna(subset=["latitude", "longitude"])
    # Distance approchée en km (suffisante à l'échelle d'une commune)
    dlat = (pts["latitude"].to_numpy() - lat) * 111.0
    dlon = (pts["longitude"].to_numpy() - lon) * 111.0 * np.cos(np.radians(lat))
    i = int(np.argmin(dlat**2 + dlon**2))
    return str(pts["section"].iat[i]), str(pts["code_postal"].iat[i])
