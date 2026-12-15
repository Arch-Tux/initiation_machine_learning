"""Entraînement : baseline LinearRegression et RandomForest sur data/processed/base.parquet.

- Cible apprise en log (config `model.log_target`), métriques calculées en euros.
- Validation croisée temporelle (TimeSeriesSplit) sur le jeu d'entraînement : chaque pli valide sur une
  période postérieure à celle qui a servi à l'entraînement, comme le vrai test.
- Les modèles entraînés sur tout le train et les objets de prétraitement sont écrits dans models/staging/
  (src/evaluate.py les évalue, src/package.py les versionne).

Lancement : python -m src.train
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import chemin, load_config
from src.features import feature_columns, fit_reference_tables

log = logging.getLogger(__name__)

NOMS = {"linear_regression": "Régression linéaire (baseline)", "random_forest": "Random Forest"}


def build_models(cfg: dict) -> dict[str, Pipeline]:
    num, cat = feature_columns(cfg)
    m = cfg["model"]
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    en_log = [c for c in m["linear_regression"]["log_features"] if c in num]
    lineaires = [c for c in num if c not in en_log]
    log_puis_echelle = Pipeline([("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
                                 ("echelle", StandardScaler())])
    return {
        "linear_regression": Pipeline([
            ("prep", ColumnTransformer([("log", log_puis_echelle, en_log), ("num", StandardScaler(), lineaires),
                                        ("cat", onehot, cat)])),
            ("model", LinearRegression()),
        ]),
        "random_forest": Pipeline([
            ("prep", ColumnTransformer([("num", "passthrough", num), ("cat", clone(onehot), cat)])),
            ("model", RandomForestRegressor(random_state=m["random_state"], **m["random_forest"])),
        ]),
    }


def load_base(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(chemin(cfg["data"]["processed_dir"]) / "base.parquet")


def cible(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    y = df["valeur_fonciere"].to_numpy(dtype=float)
    return np.log(y) if cfg["model"]["log_target"] else y


def en_euros(y_modele: np.ndarray, cfg: dict) -> np.ndarray:
    return np.exp(y_modele) if cfg["model"]["log_target"] else y_modele


def metriques(reel: np.ndarray, pred: np.ndarray) -> dict:
    """Métriques en euros. MAPE / MdAPE et parts à ±10 % / ±20 % sont plus parlantes pour un prix."""
    reel, pred = np.asarray(reel, dtype=float), np.asarray(pred, dtype=float)
    ecart_rel = np.abs(pred - reel) / reel
    return {
        "rmse": float(np.sqrt(mean_squared_error(reel, pred))),
        "mae": float(mean_absolute_error(reel, pred)),
        "r2": float(r2_score(reel, pred)),
        "mape": float(100 * ecart_rel.mean()),
        "mdape": float(100 * np.median(ecart_rel)),
        "pct_a_10pct": float(100 * (ecart_rel <= 0.10).mean()),
        "pct_a_20pct": float(100 * (ecart_rel <= 0.20).mean()),
        "biais_median_pct": float(100 * np.median(pred / reel - 1)),
    }


def validation_croisee(modele: Pipeline, train: pd.DataFrame, cfg: dict) -> list[dict]:
    """TimeSeriesSplit sur le train trié par date : fenêtres d'entraînement croissantes."""
    num, cat = feature_columns(cfg)
    X, y = train[num + cat], cible(train, cfg)
    plis = []
    for i, (idx_a, idx_v) in enumerate(TimeSeriesSplit(n_splits=cfg["model"]["cv_folds"]).split(X), start=1):
        m = clone(modele).fit(X.iloc[idx_a], y[idx_a])
        pred = en_euros(m.predict(X.iloc[idx_v]), cfg)
        dates_v = train["date_mutation"].iloc[idx_v]
        plis.append({
            "pli": i,
            "nb_train": int(len(idx_a)),
            "nb_validation": int(len(idx_v)),
            "debut_validation": str(dates_v.min().date()),
            "fin_validation": str(dates_v.max().date()),
            **metriques(en_euros(y[idx_v], cfg), pred),
        })
    return plis


def run(cfg: dict) -> dict:
    base = load_base(cfg)
    train = base[base["jeu"] == "train"].sort_values("date_mutation").reset_index(drop=True)
    num, cat = feature_columns(cfg)
    X, y = train[num + cat], cible(train, cfg)

    staging = chemin(cfg["paths"]["staging_dir"])
    staging.mkdir(parents=True, exist_ok=True)
    for ancien in staging.glob("*"):
        ancien.unlink()

    infos = {
        "date_entrainement": datetime.now().isoformat(timespec="seconds"),
        "nb_train": int(len(train)),
        "periode_train": [str(train["date_mutation"].min().date()), str(train["date_mutation"].max().date())],
        "features": {"numeriques": num, "categorielles": cat},
        "log_target": cfg["model"]["log_target"],
        "hyperparametres": {"random_forest": cfg["model"]["random_forest"],
                            "linear_regression": cfg["model"]["linear_regression"]},
        "modeles": {},
    }
    for nom, modele in build_models(cfg).items():
        log.info("— %s", NOMS[nom])
        t0 = time.perf_counter()
        cv = validation_croisee(modele, train, cfg)
        duree_cv = time.perf_counter() - t0
        t0 = time.perf_counter()
        modele.fit(X, y)
        duree_fit = time.perf_counter() - t0
        pred_train = en_euros(modele.predict(X), cfg)

        fichier = staging / f"model_{nom}.joblib"
        joblib.dump(modele, fichier, compress=3)
        cv_moy = {k: float(np.mean([p[k] for p in cv])) for k in ("rmse", "mae", "r2", "mape")}
        cv_std = {k: float(np.std([p[k] for p in cv])) for k in ("rmse", "mae", "r2", "mape")}
        infos["modeles"][nom] = {
            "nom": NOMS[nom],
            "duree_entrainement_s": round(duree_fit, 3),
            "duree_validation_croisee_s": round(duree_cv, 3),
            "taille_fichier_mo": round(fichier.stat().st_size / 1e6, 2),
            "metriques_train": metriques(en_euros(y, cfg), pred_train),
            "validation_croisee": {"plis": cv, "moyenne": cv_moy, "ecart_type": cv_std},
        }
        log.info("   CV RMSE %.0f € (± %.0f) | R² %.3f | entraînement %.1f s | %.1f Mo",
                 cv_moy["rmse"], cv_std["rmse"], cv_moy["r2"], duree_fit, fichier.stat().st_size / 1e6)

    # Objets de prétraitement (mêmes tables que src/preprocess.py, recalculées sur le même jeu)
    tables = fit_reference_tables(base, cfg)
    joblib.dump({"tables": tables, "features": {"numeriques": num, "categorielles": cat},
                 "log_target": cfg["model"]["log_target"]}, staging / "preprocessing.joblib", compress=3)
    (staging / "train.json").write_text(json.dumps(infos, ensure_ascii=False, indent=2), encoding="utf-8")
    return infos


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(load_config())


if __name__ == "__main__":
    main()
