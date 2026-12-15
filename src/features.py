"""Features partagées entre l'entraînement (src/preprocess.py) et la prédiction (src/predict.py).

Les "objets de prétraitement" sont les tables de référence calculées sur le jeu d'entraînement :
- prix au m² médian par section cadastrale (avec repli sur la médiane globale) ;
- localisation des voies (pour que l'utilisateur de l'app choisisse une rue au lieu de coordonnées) ;
- points de vente (lat/lon → section cadastrale la plus proche).
Ils sont sauvegardés avec le modèle (models/v<N>/preprocessing.joblib), avec les paramètres de projection
dans le temps (IPC INSEE, voir `projeter`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import chemin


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


# --- Projection dans le temps ------------------------------------------------------------------------

def charger_ipc(cfg: dict) -> pd.Series:
    """IPC mensuel de l'INSEE (index : mois au format AAAA-MM), lu dans `projection.ipc_file`."""
    f = chemin(cfg["projection"]["ipc_file"])
    if not f.exists():
        raise FileNotFoundError(f"{f.name} absent : lancer `python -m src.download --ipc`.")
    df = pd.read_csv(f, dtype={"mois": str})
    return pd.Series(df["ipc"].to_numpy(dtype=float), index=df["mois"]).sort_index()


def parametres_projection(cfg: dict) -> dict:
    """Paramètres de projection, sauvegardés avec le modèle (l'IPC connu au moment de l'entraînement)."""
    p = cfg.get("projection", {})
    methode = p.get("methode", "aucune")
    ipc = charger_ipc(cfg) if methode == "ipc" else None
    return {
        "methode": methode,
        "ipc_extrapolation_mois": int(p.get("ipc_extrapolation_mois", 12)),
        "ipc_idbank": p.get("ipc_idbank"),
        "ipc": None if ipc is None else {k: float(v) for k, v in ipc.items()},
        "ipc_dernier_mois": None if ipc is None else str(ipc.index[-1]),
    }


def ipc_des_mois(mois: list[pd.Period], proj: dict) -> np.ndarray:
    """IPC de chaque mois. Au-delà du dernier mois publié, l'IPC est prolongé au rythme moyen des
    `ipc_extrapolation_mois` derniers mois ; avant le premier mois, on garde la première valeur."""
    serie = pd.Series(proj["ipc"])
    serie.index = pd.PeriodIndex(serie.index, freq="M")
    serie = serie.sort_index()
    n = min(proj["ipc_extrapolation_mois"], len(serie) - 1)
    taux = (serie.iloc[-1] / serie.iloc[-1 - n]) ** (1 / n) if n > 0 else 1.0
    premier, dernier = serie.index[0], serie.index[-1]
    valeurs = []
    for m in mois:
        if m > dernier:
            valeurs.append(serie.iloc[-1] * taux ** (m - dernier).n)
        else:
            valeurs.append(serie.get(m, serie.iloc[0] if m < premier else np.nan))
    return np.asarray(valeurs, dtype=float)


def projeter(X: pd.DataFrame, dates, date_max, proj: dict | None) -> tuple[pd.DataFrame, np.ndarray]:
    """Projection au-delà de la dernière vente vue à l'entraînement (`date_max`).

    Un modèle à arbres ne sait pas extrapoler : pour une date postérieure à ses données, il répond comme pour
    les dernières ventes vues, quelle que soit la date. On rend ce comportement explicite et on le corrige :
    - pour ces ventes, l'année et le mois sont figés au dernier mois connu (celui de `date_max`) ;
    - le prix est multiplié par l'inflation entre ce mois et le mois de la vente (méthode "ipc"),
      ou laissé tel quel (méthode "aucune").
    Les ventes jusqu'à `date_max` ne changent pas. Renvoie (X projeté, coefficient à appliquer au prix en euros).
    """
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    date_max = pd.Timestamp(date_max)
    futur = (dates > date_max).to_numpy()
    X = X.copy()
    coef = np.ones(len(X))
    if not futur.any():
        return X, coef
    for col, valeur in (("annee", date_max.year), ("mois", date_max.month)):
        if col in X.columns:
            X.iloc[futur, X.columns.get_loc(col)] = valeur
    if proj and proj.get("methode") == "ipc" and proj.get("ipc"):
        base = ipc_des_mois([date_max.to_period("M")], proj)[0]
        coef[futur] = ipc_des_mois(list(dates[futur].dt.to_period("M")), proj) / base
    return X, coef
