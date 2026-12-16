"""Features partagées entre l'entraînement (src/preprocess.py) et la prédiction (src/predict.py).

Les "objets de prétraitement" sont les tables de référence calculées sur le jeu d'entraînement :
- prix au m² médian par section cadastrale (avec repli sur la médiane globale) ;
- ventes de référence pour le prix des ventes voisines (itération 2) ;
- localisation des voies (pour que l'utilisateur de l'app choisisse une rue au lieu de coordonnées) ;
- points de vente (lat/lon → section cadastrale la plus proche).
Ils sont sauvegardés avec le modèle (models/v<N>/preprocessing.joblib), avec les paramètres de projection
dans le temps (IPC INSEE, voir `projeter`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.config import chemin

KM_PAR_DEGRE = 111.0


def section_cadastrale(id_parcelle: pd.Series) -> pd.Series:
    """Section cadastrale = 5 car. de la commune + 3 de préfixe + 2 de section (ex. 87085000AB)."""
    return id_parcelle.astype("string").str[:10]


def feature_columns(cfg: dict) -> tuple[list[str], list[str]]:
    """Variables de l'itération 1 : (numériques, catégorielles)."""
    return list(cfg["features"]["numeric"]), list(cfg["features"]["categorical"])


def variables_modele(cfg: dict, voisins: bool) -> tuple[list[str], list[str]]:
    """Variables d'un modèle : celles de l'itération 1, plus les variables de voisinage si `voisins`."""
    num, cat = feature_columns(cfg)
    return num + (list(cfg["features"].get("neighbors", [])) if voisins else []), cat


def lignes_coherentes(df: pd.DataFrame) -> pd.Series:
    """Ventes retenues pour apprendre (colonne `coherent` du prétraitement ; toutes si elle est absente)."""
    if "coherent" not in df.columns:
        return pd.Series(True, index=df.index)
    return df["coherent"].astype(bool)


def fit_reference_tables(df: pd.DataFrame, cfg: dict) -> dict:
    """Calcule les tables de référence.

    Le prix au m² de référence et les ventes voisines n'utilisent QUE les lignes du jeu d'entraînement (sinon fuite
    de données), et parmi elles les ventes cohérentes (itération 2 : les ventes isolées ne servent pas de référence).
    Les tables de localisation (voies, points) n'utilisent pas la cible : on prend toutes les lignes.
    """
    train = df[df["jeu"] == "train"]
    ref = train[lignes_coherentes(train)]
    par_section = ref.groupby("section")["prix_m2"].agg(["count", "median"])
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

    lat0 = float(ref["latitude"].median())
    return {
        "prix_m2_global": float(ref["prix_m2"].median()),
        "prix_m2_section": par_section["median"].round(1).to_dict(),
        "nb_ventes_section": par_section["count"].astype(int).to_dict(),
        "ref_min_sales": min_ventes,
        "voies": voies.reset_index(drop=True),
        "points": df[["latitude", "longitude", "section", "code_postal"]].reset_index(drop=True),
        "date_max_train": str(train["date_mutation"].max().date()),
        "date_max": str(df["date_mutation"].max().date()),
        # Ventes de référence du prix des voisins : coordonnées en km, prix au m², identifiant (pour s'exclure soi-même)
        "voisins": {
            "k": int(cfg["features"].get("neighbors_k", 10)),
            "lat0": lat0,
            "xy": en_km(ref["latitude"], ref["longitude"], lat0),
            "prix_m2": ref["prix_m2"].to_numpy(dtype=float),
            "ids": ref["id_mutation"].astype(str).to_numpy() if "id_mutation" in ref else np.array([], dtype=str),
        },
    }


def en_km(lat, lon, lat0: float) -> np.ndarray:
    """Coordonnées planes approchées en km (suffisant à l'échelle d'une commune)."""
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    return np.c_[lat * KM_PAR_DEGRE, lon * KM_PAR_DEGRE * np.cos(np.radians(lat0))]


def prix_voisins(df: pd.DataFrame, tables: dict) -> tuple[np.ndarray, np.ndarray]:
    """Prix au m² médian des k ventes de référence les plus proches, et leur distance moyenne (km).

    Une vente qui fait elle-même partie des ventes de référence (même `id_mutation`) est exclue de ses propres
    voisins : sinon le modèle apprendrait sur une variable qui contient sa cible (fuite)."""
    v = tables["voisins"]
    n = len(v["prix_m2"])
    if n < 2:
        return np.full(len(df), tables["prix_m2_global"]), np.zeros(len(df))
    dist, idx = NearestNeighbors(n_neighbors=min(v["k"] + 1, n)).fit(v["xy"]).kneighbors(
        en_km(df["latitude"], df["longitude"], v["lat0"]))
    # On retire une colonne par ligne : la vente elle-même si elle est parmi ses voisins, sinon la plus lointaine
    if "id_mutation" in df.columns and len(v["ids"]):
        soi = df["id_mutation"].astype(str).map(pd.Series(np.arange(n), index=v["ids"])).to_numpy(dtype=float)
    else:
        soi = np.full(len(df), np.nan)
    garder = idx != soi[:, None]
    garder[garder.all(axis=1), -1] = False
    k = idx.shape[1] - 1
    idx, dist = idx[garder].reshape(-1, k), dist[garder].reshape(-1, k)
    return np.median(v["prix_m2"][idx], axis=1), dist.mean(axis=1)


def prix_m2_reference(sections: pd.Series, tables: dict) -> pd.Series:
    """Prix au m² de référence de chaque section (médiane globale si section inconnue ou trop petite)."""
    fiables = {
        s: v for s, v in tables["prix_m2_section"].items()
        if tables["nb_ventes_section"].get(s, 0) >= tables["ref_min_sales"]
    }
    return sections.map(fiables).astype(float).fillna(tables["prix_m2_global"])


def add_model_features(df: pd.DataFrame, tables: dict) -> pd.DataFrame:
    """Ajoute les features qui dépendent des tables de référence (prix de la section ; prix des ventes voisines
    si les tables en contiennent : versions de l'itération 2)."""
    out = df.copy()
    out["prix_m2_ref_section"] = prix_m2_reference(out["section"], tables)
    if "voisins" in tables and len(out) and {"latitude", "longitude"} <= set(out.columns):
        out["pm2_voisins"], out["dist_voisins"] = prix_voisins(out, tables)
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
