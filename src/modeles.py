"""Modèles de l'itération 2 : construction, cible, prédiction en euros, moyenne de modèles, chargement d'une version.

Chaque modèle est un objet `Modele` : le pipeline scikit-learn, les variables qu'il utilise et sa cible.
- cible "prix" : log du prix de vente (régression linéaire, baseline de l'itération 1) ;
- cible "prix_m2" : log du prix au m², l'estimation étant ensuite multipliée par la surface (modèles à arbres :
  le prix au m² varie beaucoup moins que le prix, les arbres le découpent mieux).
La moyenne de modèles (`Moyenne`) ne garde que le nom de ses membres : elle est reliée aux modèles de la même
version au chargement, ce qui évite d'enregistrer une seconde copie du Random Forest.

Les versions de l'itération 1 (v1, v2 : pipelines scikit-learn nus, cible log du prix) restent lisibles
(`ModeleAncien`), pour la porte de déploiement et pour revenir à une ancienne version.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.features import projeter, variables_modele

NOMS = {
    "moyenne": "Moyenne RF + XGBoost + LightGBM",
    "linear_regression": "Régression linéaire (baseline)",
    "decision_tree": "Arbre de décision",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}
BASELINE = "linear_regression"
MOYENNE = "moyenne"

AIDE_OPENMP = ("XGBoost / LightGBM ne se chargent pas (bibliothèque OpenMP introuvable). Sur macOS : "
               "`brew install libomp`, ou lancer Python avec "
               "DYLD_FALLBACK_LIBRARY_PATH=.venv/lib/python3.10/site-packages/sklearn/.dylibs")


def _estimateur_boosting(nom: str):
    try:
        if nom == "xgboost":
            from xgboost import XGBRegressor
            return XGBRegressor
        from lightgbm import LGBMRegressor
        return LGBMRegressor
    except Exception as e:  # XGBoostError (ValueError) ou OSError selon la bibliothèque
        raise RuntimeError(AIDE_OPENMP if sys.platform == "darwin" else f"{nom} : {e}") from e


class Modele:
    """Modèle prêt à servir : pipeline scikit-learn + variables + cible."""

    def __init__(self, nom: str, pipeline: Pipeline, variables: list[str], cible: str, log: bool,
                 params: dict | None = None, filtre: str | None = None) -> None:
        self.nom, self.pipeline, self.variables = nom, pipeline, list(variables)
        self.cible, self.log, self.params, self.filtre = cible, log, dict(params or {}), filtre

    def fit(self, df: pd.DataFrame) -> "Modele":
        y = df["prix_m2" if self.cible == "prix_m2" else "valeur_fonciere"].to_numpy(dtype=float)
        self.pipeline.fit(df[self.variables], np.log(y) if self.log else y)
        return self

    def predire_euros(self, df: pd.DataFrame) -> np.ndarray:
        """Prix en euros au niveau des données d'entraînement (sans actualisation, voir `predire`)."""
        p = self.pipeline.predict(df[self.variables])
        p = np.exp(p) if self.log else p
        return p * df["surface_reelle_bati"].to_numpy(dtype=float) if self.cible == "prix_m2" else p


class Moyenne:
    """Moyenne des prédictions en euros de plusieurs modèles de la même version."""

    def __init__(self, nom: str, membres: list[str]) -> None:
        self.nom, self.membres, self._modeles = nom, list(membres), None

    def lier(self, modeles: dict) -> "Moyenne":
        self._modeles = {m: modeles[m] for m in self.membres}
        return self

    @property
    def variables(self) -> list[str]:
        return list(dict.fromkeys(v for m in self._modeles.values() for v in m.variables))

    def predire_euros(self, df: pd.DataFrame) -> np.ndarray:
        return np.mean([self._modeles[m].predire_euros(df) for m in self.membres], axis=0)

    def __getstate__(self) -> dict:   # les membres sont enregistrés dans leurs propres fichiers
        return {"nom": self.nom, "membres": self.membres, "_modeles": None}


class ModeleAncien:
    """Modèle des versions de l'itération 1 (v1, v2) : pipeline scikit-learn, cible log du prix."""

    def __init__(self, nom: str, pipeline: Pipeline, variables: list[str], log: bool) -> None:
        self.nom, self.pipeline, self.variables, self.log = nom, pipeline, list(variables), log

    def predire_euros(self, df: pd.DataFrame) -> np.ndarray:
        p = self.pipeline.predict(df[self.variables])
        return np.exp(p) if self.log else p


def combinaisons(spec: dict) -> list[dict]:
    """Toutes les combinaisons de la grille d'hyperparamètres d'un modèle (une seule si pas de grille)."""
    grille = spec.get("grille") or {}
    return [dict(zip(grille, valeurs)) for valeurs in itertools.product(*grille.values())]


def construire(nom: str, params: dict, cfg: dict, filtre: str | None = None) -> Modele:
    """Modèle `nom` de config.yaml (model.modeles) avec les hyperparamètres `params` (+ ceux fixés)."""
    spec = cfg["model"]["modeles"][nom]
    num, cat = variables_modele(cfg, spec.get("voisins", False))
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    rs = cfg["model"]["random_state"]
    p = {**(spec.get("fixe") or {}), **params}
    if nom == "linear_regression":
        en_log = [c for c in spec.get("log_features", []) if c in num]
        lineaires = [c for c in num if c not in en_log]
        log_puis_echelle = Pipeline([("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
                                     ("echelle", StandardScaler())])
        prep = ColumnTransformer([("log", log_puis_echelle, en_log), ("num", StandardScaler(), lineaires),
                                  ("cat", onehot, cat)])
        estimateur = LinearRegression(**p)
    else:
        prep = ColumnTransformer([("num", "passthrough", num), ("cat", onehot, cat)])
        if nom == "decision_tree":
            estimateur = DecisionTreeRegressor(random_state=rs, **p)
        elif nom == "random_forest":
            estimateur = RandomForestRegressor(random_state=rs, **p)
        elif nom in ("xgboost", "lightgbm"):
            estimateur = _estimateur_boosting(nom)(random_state=rs, **p)
        else:
            raise ValueError(f"Modèle inconnu dans config.yaml : {nom}")
    return Modele(nom, Pipeline([("prep", prep), ("model", estimateur)]), num + cat, spec["cible"],
                  cfg["model"]["log_target"], params, filtre)


def lignes_entrainement(df: pd.DataFrame, filtre: str | None) -> pd.DataFrame:
    """Ventes cohérentes, réduites au cœur de marché si le filtre est P5-P95."""
    garder = df["coherent"].astype(bool) if "coherent" in df else pd.Series(True, index=df.index)
    if filtre == "P5-P95":
        garder &= df["coeur_marche"].astype(bool)
    return df[garder]


def predire(modele, df: pd.DataFrame, date_max, proj: dict | None) -> np.ndarray:
    """Prix en euros, projeté (temps figé + inflation) pour les ventes postérieures à `date_max`."""
    X, coef = projeter(df, df["date_mutation"], date_max, proj)
    return modele.predire_euros(X) * coef


def charger_modeles(dossier: Path, prep: dict) -> dict:
    """Modèles `model_*.joblib` d'un dossier (version ou staging), moyenne reliée à ses membres."""
    modeles = {}
    for f in sorted(Path(dossier).glob("model_*.joblib")):
        nom = f.stem.removeprefix("model_")
        try:
            obj = joblib.load(f)
        except (ImportError, OSError, ValueError) as e:
            aide = f" {AIDE_OPENMP}" if sys.platform == "darwin" and "omp" in str(e).lower() else ""
            raise RuntimeError(f"{f.name} illisible : {e}{aide}") from e
        if isinstance(obj, Pipeline):   # version de l'itération 1
            variables = prep["features"]["numeriques"] + prep["features"]["categorielles"]
            obj = ModeleAncien(nom, obj, variables, prep["log_target"])
        modeles[nom] = obj
    for m in modeles.values():
        if isinstance(m, Moyenne):
            m.lier(modeles)
    return modeles


def charger_version(dossier: Path) -> tuple[dict, dict]:
    """(modèles, objets de prétraitement) d'une version models/v<N>/."""
    prep = joblib.load(Path(dossier) / "preprocessing.joblib")
    return charger_modeles(dossier, prep), prep
