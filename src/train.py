"""Entraînement (itération 2) sur data/processed/base.parquet : régression linéaire (baseline de l'itération 1),
arbre de décision, Random Forest, XGBoost, LightGBM et moyenne RF + XGBoost + LightGBM.

Découpage chronologique en trois :
- entraînement : le train sans ses `split.validation_months` derniers mois (janvier 2021 → juin 2025) ;
- validation : ces derniers mois (juillet → décembre 2025). On y règle les hyperparamètres (grilles de config.yaml),
  on y choisit le filtre d'entraînement de chaque modèle (P1-P99 ou cœur de marché P5-P95) et le modèle servi ;
- test : le 1er semestre 2026, utilisé une seule fois par src/evaluate.py.
Critère : erreur médiane absolue en % sur le cœur de marché de la validation (indicateur principal de l'itération 2).
Les ventes de validation et de test sont projetées comme en production (temps figé au dernier mois vu + inflation).

Préparation des données (itération 2) :
- les ventes incohérentes (surface / pièces) ne servent ni à apprendre, ni de référence ;
- les tables de référence (prix au m² par section, ventes voisines) sont recalculées sur la seule partie qui sert à
  entraîner : la validation, les plis de validation croisée et le test n'y entrent jamais (pas de fuite) ;
- cible : log du prix (régression linéaire) ou log du prix au m², multiplié ensuite par la surface (arbres).

Puis :
- validation croisée temporelle (TimeSeriesSplit, `model.cv_folds` plis) sur le train avec les réglages retenus ;
- modèles d'évaluation entraînés sur tout le train → models/staging/evaluation/ (évalués par src/evaluate.py, non
  versionnés) ;
- modèles servis réentraînés sur toutes les ventes (`model.refit_all`) → models/staging/ (versionnés par
  src/package.py).

Lancement : python -m src.train
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

from src.config import chemin, load_config
from src.features import add_model_features, fit_reference_tables, parametres_projection, variables_modele
from src.modeles import (MOYENNE, NOMS, Moyenne, combinaisons, construire, lignes_entrainement, predire)

log = logging.getLogger(__name__)


def load_base(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(chemin(cfg["data"]["processed_dir"]) / "base.parquet")


def mdape(reel, pred) -> float:
    """Erreur absolue médiane en % du prix réel (indicateur principal de l'itération 2)."""
    reel, pred = np.asarray(reel, dtype=float), np.asarray(pred, dtype=float)
    return float(100 * np.median(np.abs(pred - reel) / reel)) if len(reel) else float("nan")


def metriques(reel: np.ndarray, pred: np.ndarray) -> dict:
    """Métriques en euros. MAPE / MdAPE et parts à ±10 % / ±20 % sont plus parlantes pour un prix."""
    reel, pred = np.asarray(reel, dtype=float), np.asarray(pred, dtype=float)
    ecart_rel = np.abs(pred - reel) / reel
    return {
        "rmse": float(np.sqrt(mean_squared_error(reel, pred))),
        "mae": float(mean_absolute_error(reel, pred)),
        "r2": float(r2_score(reel, pred)) if len(reel) > 1 else float("nan"),
        "mape": float(100 * ecart_rel.mean()),
        "mdape": float(100 * np.median(ecart_rel)),
        "pct_a_10pct": float(100 * (ecart_rel <= 0.10).mean()),
        "pct_a_20pct": float(100 * (ecart_rel <= 0.20).mean()),
        "biais_median_pct": float(100 * np.median(pred / reel - 1)),
    }


def metriques_coeur(df: pd.DataFrame, pred: np.ndarray) -> dict:
    """Métriques sur toutes les ventes, plus l'erreur médiane et la part à ±20 % sur le cœur de marché."""
    reel = df["valeur_fonciere"].to_numpy(dtype=float)
    coeur = df["coeur_marche"].to_numpy(dtype=bool)
    m = metriques(reel, pred)
    if coeur.any():
        mc = metriques(reel[coeur], pred[coeur])
        m.update(mdape_coeur=mc["mdape"], pct_a_20pct_coeur=mc["pct_a_20pct"], nb_coeur=int(coeur.sum()))
    return m


def preparer(reference: pd.DataFrame, autres: list[pd.DataFrame], cfg: dict):
    """Tables de référence calculées sur `reference` seule, features ajoutées à `reference` et aux `autres`."""
    tables = fit_reference_tables(reference.assign(jeu="train"), cfg)
    return tables, add_model_features(reference, tables), [add_model_features(d, tables) for d in autres]


def membres_moyenne(cfg: dict) -> list[str]:
    return [m for m in cfg["model"].get("moyenne", {}).get("membres", []) if m in cfg["model"]["modeles"]]


def decoupage_validation(train: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Les `validation_months` derniers mois civils du train forment la validation."""
    dernier_mois = train["date_mutation"].max().to_period("M")
    debut = (dernier_mois - (cfg["split"]["validation_months"] - 1)).to_timestamp()
    return (train[train["date_mutation"] < debut].reset_index(drop=True),
            train[train["date_mutation"] >= debut].reset_index(drop=True))


def regler(nom: str, fit: pd.DataFrame, val: pd.DataFrame, cfg: dict, proj: dict) -> tuple[dict, list[dict]]:
    """Essaie toutes les combinaisons (filtre × grille) et garde la meilleure erreur médiane du cœur de validation."""
    spec = cfg["model"]["modeles"][nom]
    date_max = fit["date_mutation"].max()
    essais = []
    for filtre in spec.get("filtres") or ["P1-P99"]:
        lignes = lignes_entrainement(fit, filtre)
        for params in combinaisons(spec):
            pred = predire(construire(nom, params, cfg, filtre).fit(lignes), val, date_max, proj)
            m = metriques_coeur(val, pred)
            essais.append({"params": params, "filtre": filtre, "mdape_coeur": m.get("mdape_coeur", m["mdape"]),
                           "mdape": m["mdape"], "rmse": m["rmse"], "_pred": pred})
    return min(essais, key=lambda e: e["mdape_coeur"]), essais


def validation_croisee(choix: dict, train: pd.DataFrame, cfg: dict, proj: dict) -> tuple[dict, dict]:
    """TimeSeriesSplit sur le train trié par date, avec les réglages retenus : chaque pli recalcule ses tables de
    référence sur sa propre partie d'entraînement et valide sur la période suivante (projetée)."""
    membres = membres_moyenne(cfg)
    plis = {nom: [] for nom in [*choix, *([MOYENNE] if membres else [])]}
    durees = {nom: 0.0 for nom in plis}
    for i, (idx_a, idx_v) in enumerate(TimeSeriesSplit(n_splits=cfg["model"]["cv_folds"]).split(train), start=1):
        a, v = train.iloc[idx_a].reset_index(drop=True), train.iloc[idx_v].reset_index(drop=True)
        _, a, (v,) = preparer(a, [v], cfg)
        preds = {}
        for nom, c in choix.items():
            t0 = time.perf_counter()
            m = construire(nom, c["params"], cfg, c["filtre"]).fit(lignes_entrainement(a, c["filtre"]))
            preds[nom] = predire(m, v, a["date_mutation"].max(), proj)
            durees[nom] += time.perf_counter() - t0
        if membres:
            preds[MOYENNE] = np.mean([preds[m] for m in membres], axis=0)
        for nom, p in preds.items():
            plis[nom].append({
                "pli": i, "nb_train": int(len(a)), "nb_validation": int(len(v)),
                "debut_validation": str(v["date_mutation"].min().date()),
                "fin_validation": str(v["date_mutation"].max().date()), **metriques_coeur(v, p),
            })
    return plis, durees


def resume_plis(plis: list[dict]) -> dict:
    cles = [k for k in ("rmse", "mae", "r2", "mape", "mdape", "mdape_coeur") if k in plis[0]]
    return {"plis": plis,
            "moyenne": {k: float(np.nanmean([p[k] for p in plis])) for k in cles},
            "ecart_type": {k: float(np.nanstd([p[k] for p in plis])) for k in cles}}


def run(cfg: dict) -> dict:
    base = load_base(cfg)
    train = base[base["jeu"] == "train"].sort_values("date_mutation").reset_index(drop=True)
    proj = parametres_projection(cfg)
    membres = membres_moyenne(cfg)

    # 1. Réglage sur la validation (2e semestre 2025)
    fit, val = decoupage_validation(train, cfg)
    _, fit, (val,) = preparer(fit, [val], cfg)
    log.info("Réglage : entraînement %d ventes (%s → %s), validation %d ventes dont %d au cœur de marché (%s → %s)",
             len(fit), fit["date_mutation"].min().date(), fit["date_mutation"].max().date(), len(val),
             int(val["coeur_marche"].sum()), val["date_mutation"].min().date(), val["date_mutation"].max().date())
    choix, reglage, preds_val = {}, {}, {}
    for nom in cfg["model"]["modeles"]:
        t0 = time.perf_counter()
        meilleur, essais = regler(nom, fit, val, cfg, proj)
        choix[nom] = {"params": meilleur["params"], "filtre": meilleur["filtre"]}
        preds_val[nom] = meilleur["_pred"]
        reglage[nom] = {"duree_s": round(time.perf_counter() - t0, 1),
                        "essais": [{k: v for k, v in e.items() if k != "_pred"} for e in essais]}
        log.info("   %-32s %s, %s : erreur médiane cœur %.2f %% / toutes %.2f %% (%d essai(s), %.0f s)",
                 NOMS.get(nom, nom), meilleur["params"] or "sans réglage", meilleur["filtre"],
                 meilleur["mdape_coeur"], meilleur["mdape"], len(essais), reglage[nom]["duree_s"])
    if membres:
        preds_val[MOYENNE] = np.mean([preds_val[m] for m in membres], axis=0)
    validation = {nom: metriques_coeur(val, p) for nom, p in preds_val.items()}
    if membres:
        log.info("   %-32s erreur médiane cœur %.2f %% / toutes %.2f %%", NOMS[MOYENNE],
                 validation[MOYENNE]["mdape_coeur"], validation[MOYENNE]["mdape"])

    # 2. Validation croisée temporelle avec les réglages retenus
    log.info("Validation croisée temporelle (%d plis)…", cfg["model"]["cv_folds"])
    plis, durees_cv = validation_croisee(choix, train, cfg, proj)

    # 3. Modèles d'évaluation (train seul) et modèles servis (toutes les ventes)
    refit = bool(cfg["model"].get("refit_all", False))
    tables_eval, train_f, _ = preparer(train, [], cfg)
    tout = base.sort_values("date_mutation").reset_index(drop=True)
    tables, tout_f, _ = preparer(tout, [], cfg) if refit else (tables_eval, train_f, None)

    staging = chemin(cfg["paths"]["staging_dir"])
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "evaluation").mkdir(parents=True)

    num, cat = variables_modele(cfg, voisins=True)
    infos = {
        "date_entrainement": datetime.now().isoformat(timespec="seconds"),
        "iteration": 2,
        "nb_train": int(len(train)),
        "periode_train": [str(train["date_mutation"].min().date()), str(train["date_mutation"].max().date())],
        "features": {"numeriques": num, "categorielles": cat},
        "log_target": cfg["model"]["log_target"],
        "hyperparametres": {nom: {"filtre": c["filtre"], **(cfg["model"]["modeles"][nom].get("fixe") or {}),
                                  **c["params"]} for nom, c in choix.items()},
        "validation": {
            "periode_entrainement": [str(fit["date_mutation"].min().date()), str(fit["date_mutation"].max().date())],
            "nb_entrainement": int(len(fit)),
            "periode": [str(val["date_mutation"].min().date()), str(val["date_mutation"].max().date())],
            "nb": int(len(val)), "nb_coeur": int(val["coeur_marche"].sum()),
            "critere": "erreur médiane sur le cœur de marché",
            "resultats": validation, "reglage": reglage,
        },
        "modele_final": {
            "refit": refit,
            "nb_lignes": int(len(tout_f)),
            "periode": [str(tout_f["date_mutation"].min().date()), str(tout_f["date_mutation"].max().date())],
        },
        "projection": {k: v for k, v in proj.items() if k != "ipc"},
        "modeles": {},
    }
    for nom, c in choix.items():
        lignes = lignes_entrainement(train_f, c["filtre"])
        t0 = time.perf_counter()
        modele = construire(nom, c["params"], cfg, c["filtre"]).fit(lignes)
        duree_fit = time.perf_counter() - t0
        joblib.dump(modele, staging / "evaluation" / f"model_{nom}.joblib", compress=3)
        t0 = time.perf_counter()
        final = construire(nom, c["params"], cfg, c["filtre"]).fit(lignes_entrainement(tout_f, c["filtre"])) \
            if refit else modele
        duree_final = time.perf_counter() - t0
        fichier = staging / f"model_{nom}.joblib"
        joblib.dump(final, fichier, compress=3)
        infos["modeles"][nom] = {
            "nom": NOMS.get(nom, nom), "cible": modele.cible, "variables": modele.variables,
            "filtre": c["filtre"], "params": c["params"], "nb_lignes_entrainement": int(len(lignes)),
            "duree_entrainement_s": round(duree_fit, 3),
            "duree_validation_croisee_s": round(durees_cv[nom], 3),
            "duree_reglage_s": reglage[nom]["duree_s"],
            "duree_entrainement_final_s": round(duree_final, 3),
            "taille_fichier_mo": round(fichier.stat().st_size / 1e6, 2),
            "metriques_train": metriques(lignes["valeur_fonciere"].to_numpy(), modele.predire_euros(lignes)),
            "validation_croisee": resume_plis(plis[nom]),
        }
        cv = infos["modeles"][nom]["validation_croisee"]["moyenne"]
        log.info("   %-32s CV : erreur médiane %.2f %% (cœur %.2f %%), RMSE %.0f € | %.1f Mo",
                 NOMS.get(nom, nom), cv["mdape"], cv.get("mdape_coeur", float("nan")), cv["rmse"],
                 infos["modeles"][nom]["taille_fichier_mo"])

    if membres:
        moyenne = Moyenne(NOMS[MOYENNE], membres)
        for dossier in (staging / "evaluation", staging):
            joblib.dump(moyenne, dossier / f"model_{MOYENNE}.joblib")
        eval_membres = {m: joblib.load(staging / "evaluation" / f"model_{m}.joblib") for m in membres}
        lignes = train_f[train_f["coherent"]]
        infos["modeles"][MOYENNE] = {
            "nom": NOMS[MOYENNE], "cible": "moyenne des membres", "membres": membres,
            "variables": list(dict.fromkeys(v for m in eval_membres.values() for v in m.variables)),
            "filtre": None, "params": {},
            "duree_entrainement_s": round(sum(infos["modeles"][m]["duree_entrainement_s"] for m in membres), 3),
            "duree_validation_croisee_s": round(sum(durees_cv[m] for m in membres), 3),
            "duree_reglage_s": round(sum(reglage[m]["duree_s"] for m in membres), 1),
            "duree_entrainement_final_s": round(sum(infos["modeles"][m]["duree_entrainement_final_s"]
                                                    for m in membres), 3),
            "taille_fichier_mo": round(sum(infos["modeles"][m]["taille_fichier_mo"] for m in membres), 2),
            "metriques_train": metriques(lignes["valeur_fonciere"].to_numpy(),
                                         Moyenne(NOMS[MOYENNE], membres).lier(eval_membres).predire_euros(lignes)),
            "validation_croisee": resume_plis(plis[MOYENNE]),
        }

    if refit:
        log.info("Modèles servis réentraînés sur toutes les ventes : %d (%s → %s)", len(tout_f),
                 *infos["modele_final"]["periode"])

    # Objets de prétraitement : tables du modèle servi ("tables") et du modèle d'évaluation (calculées sur le train),
    # paramètres de projection (IPC connu à l'entraînement)
    joblib.dump({"tables": tables, "tables_evaluation": tables_eval, "iteration": 2,
                 "features": {"numeriques": num, "categorielles": cat},
                 "log_target": cfg["model"]["log_target"], "projection": proj},
                staging / "preprocessing.joblib", compress=3)
    (staging / "train.json").write_text(json.dumps(infos, ensure_ascii=False, indent=2), encoding="utf-8")
    return infos


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(load_config())


if __name__ == "__main__":
    main()
