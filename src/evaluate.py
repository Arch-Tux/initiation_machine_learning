"""Évaluation des modèles de models/staging/ sur le jeu de test (1er semestre 2026 pour la v1).

Produit models/staging/metrics.json (lu par le tableau de bord Streamlit) :
- métriques de test (RMSE, MAE, R², MAPE…) des deux modèles, avec intervalles de confiance bootstrap ;
- choix du modèle servi : meilleur RMSE en validation croisée temporelle (config `model.selection`) ;
- importance des variables (impureté du Random Forest + permutation sur le test pour les deux modèles) ;
- fourchette d'estimation (quantiles du ratio prix réel / prix prédit sur le test) ;
- porte de déploiement : le nouveau modèle n'est servi que si son RMSE n'est pas pire de plus de
  `deployment.tolerance` que celui du modèle en prod, les deux évalués sur le MÊME jeu de test
  (le modèle en prod est réévalué avec ses propres objets de prétraitement).
Et models/staging/predictions_test.parquet (prix réels et prédits, pour les graphiques d'erreurs).

Lancement : python -m src.evaluate
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.config import chemin, load_config
from src.features import add_model_features, feature_columns
from src.package import load_registry, version_dir
from src.train import NOMS, cible, en_euros, load_base, metriques

log = logging.getLogger(__name__)


def importances_impurete(modele, num: list[str], cat: list[str]) -> dict:
    """Importances du Random Forest, en regroupant les colonnes one-hot par variable d'origine."""
    noms = modele.named_steps["prep"].get_feature_names_out()
    valeurs = modele.named_steps["model"].feature_importances_
    total = {f: 0.0 for f in num + cat}
    for nom, v in zip(noms, valeurs):
        brut = nom.split("__", 1)[1]
        cle = next((c for c in cat if brut.startswith(f"{c}_")), brut)
        total[cle] += float(v)
    return dict(sorted(total.items(), key=lambda kv: -kv[1]))


def importances_permutation(modele, X: pd.DataFrame, y: np.ndarray, cfg: dict) -> dict:
    """Hausse du RMSE (en log) quand on mélange une variable : mesure ce que le modèle perd sans elle."""
    r = permutation_importance(modele, X, y, scoring="neg_root_mean_squared_error",
                               n_repeats=cfg["model"]["permutation_repeats"],
                               random_state=cfg["model"]["random_state"], n_jobs=-1)
    res = {c: {"moyenne": float(m), "ecart_type": float(s)}
           for c, m, s in zip(X.columns, r.importances_mean, r.importances_std)}
    return dict(sorted(res.items(), key=lambda kv: -kv[1]["moyenne"]))


def bootstrap(reel: np.ndarray, preds: dict[str, np.ndarray], servi: str, cfg: dict) -> dict:
    """Intervalles de confiance à 95 % du RMSE et du MAE sur le test (606 ventes : métriques bruitées)."""
    rng = np.random.default_rng(cfg["model"]["random_state"])
    n, tirages = len(reel), cfg["model"]["bootstrap"]
    autres = [m for m in preds if m != servi]
    stats = {m: {"rmse": [], "mae": []} for m in preds}
    ecarts = {m: [] for m in autres}
    for _ in range(tirages):
        i = rng.integers(0, n, n)
        rmse = {}
        for m, p in preds.items():
            e = p[i] - reel[i]
            rmse[m] = float(np.sqrt(np.mean(e**2)))
            stats[m]["rmse"].append(rmse[m])
            stats[m]["mae"].append(float(np.mean(np.abs(e))))
        for m in autres:
            ecarts[m].append(rmse[servi] - rmse[m])
    ic = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {
        "tirages": tirages,
        "ic95": {m: {k: ic(v) for k, v in s.items()} for m, s in stats.items()},
        "ecart_rmse_servi_moins_autre": {m: {"ic95": ic(v), "significatif": bool(ic(v)[0] > 0 or ic(v)[1] < 0)}
                                         for m, v in ecarts.items()},
    }


def decision_deploiement(rmse_nouveau: float, prod: dict | None, tol: float) -> dict:
    """Déployer si RMSE nouveau ≤ RMSE prod × (1 + tolérance), les deux mesurés sur le même test."""
    if prod is None:
        return {"deployer": True, "raison": "Premier modèle : déployé d'office.", "tolerance": tol,
                "rmse_nouveau": rmse_nouveau, "rmse_prod": None, "version_prod": None}
    seuil = prod["rmse"] * (1 + tol)
    ok = rmse_nouveau <= seuil
    action = "déployé" if ok else f"NON déployé, la prod reste en {prod['version']}"
    raison = (f"RMSE {rmse_nouveau:,.0f} € {'≤' if ok else '>'} {seuil:,.0f} € "
              f"(RMSE de {prod['version']} sur le même test + {tol:.0%}) : {action}.").replace(",", " ")
    return {
        "deployer": bool(ok), "raison": raison, "tolerance": tol, "rmse_nouveau": rmse_nouveau,
        "rmse_prod": prod["rmse"], "version_prod": prod["version"],
        "metriques_prod_sur_ce_test": {k: v for k, v in prod.items() if k not in ("pred", "version", "modele")},
    }


def evaluer_prod(test: pd.DataFrame, cfg: dict) -> dict | None:
    """RMSE du modèle actuellement en prod sur le jeu de test courant (None s'il n'y en a pas)."""
    registry = load_registry(cfg)
    courant = registry.get("current")
    if not courant:
        return None
    entree = next(v for v in registry["versions"] if v["version"] == courant)
    dossier = version_dir(cfg, courant)
    modele = joblib.load(dossier / f"model_{entree['modele_servi']}.joblib")
    prep = joblib.load(dossier / "preprocessing.joblib")
    X = add_model_features(test, prep["tables"])
    X = X[prep["features"]["numeriques"] + prep["features"]["categorielles"]]
    pred = np.exp(modele.predict(X)) if prep["log_target"] else modele.predict(X)
    return {"version": courant, "modele": entree["modele_servi"], "pred": pred,
            **metriques(test["valeur_fonciere"].to_numpy(), pred)}


def run(cfg: dict) -> dict:
    staging = chemin(cfg["paths"]["staging_dir"])
    infos = json.loads((staging / "train.json").read_text(encoding="utf-8"))
    base = load_base(cfg)
    test = base[base["jeu"] == "test"].reset_index(drop=True)
    num, cat = feature_columns(cfg)
    X_test, y_test_modele = test[num + cat], cible(test, cfg)
    reel = test["valeur_fonciere"].to_numpy()

    modeles = {nom: joblib.load(staging / f"model_{nom}.joblib") for nom in NOMS}
    preds = {nom: en_euros(m.predict(X_test), cfg) for nom, m in modeles.items()}
    resultats = {nom: metriques(reel, p) for nom, p in preds.items()}
    for nom, r in resultats.items():
        log.info("%-32s RMSE %7.0f € | MAE %7.0f € | R² %.3f | MAPE %.1f %%",
                 NOMS[nom], r["rmse"], r["mae"], r["r2"], r["mape"])
    if cfg["model"]["selection"] == "cv":
        cv = {n: infos["modeles"][n]["validation_croisee"]["moyenne"]["rmse"] for n in modeles}
        servi = min(cv, key=cv.get)
        critere = "meilleur RMSE moyen en validation croisée temporelle (train)"
    else:
        servi = min(resultats, key=lambda n: resultats[n]["rmse"])
        critere = "meilleur RMSE sur le test"
    log.info("Modèle servi : %s (%s)", NOMS[servi], critere)
    ic = bootstrap(reel, preds, servi, cfg)
    for nom, e in ic["ecart_rmse_servi_moins_autre"].items():
        log.info("Écart de RMSE %s − %s : IC95 [%.0f ; %.0f] € → %s", NOMS[servi], NOMS[nom], *e["ic95"],
                 "significatif" if e["significatif"] else "non significatif")

    log.info("Importance des variables (permutation, %d répétitions)…", cfg["model"]["permutation_repeats"])
    importances = {
        "impurete_random_forest": importances_impurete(modeles["random_forest"], num, cat),
        "permutation": {nom: importances_permutation(m, X_test, y_test_modele, cfg) for nom, m in modeles.items()},
    }

    q_bas, q_haut = cfg["model"]["interval_quantiles"]
    ratio = reel / preds[servi]
    intervalle = {"quantiles": [q_bas, q_haut],
                  "ratio_bas": float(np.quantile(ratio, q_bas)), "ratio_haut": float(np.quantile(ratio, q_haut))}

    # Porte de déploiement
    prod = evaluer_prod(test, cfg)
    deploiement = decision_deploiement(resultats[servi]["rmse"], prod, cfg["deployment"]["tolerance"])
    log.info("Porte de déploiement : %s", deploiement["raison"])

    predictions = test[["id_mutation", "date_mutation", "surface_reelle_bati", "nombre_pieces_principales",
                        "nb_dependances", "code_postal", "section", "latitude", "longitude", "valeur_fonciere",
                        "prix_m2_ref_section"]].copy()
    for nom, p in preds.items():
        predictions[f"pred_{nom}"] = p
    if prod is not None:
        predictions["pred_prod"] = prod["pred"]
    predictions.to_parquet(staging / "predictions_test.parquet", index=False)

    nettoyage_file = chemin(cfg["data"]["processed_dir"]) / "preprocess.json"
    nettoyage = json.loads(nettoyage_file.read_text(encoding="utf-8")) if nettoyage_file.exists() else {}
    metrics = {
        "date_evaluation": datetime.now().isoformat(timespec="seconds"),
        "modele_servi": servi,
        "critere_selection": critere,
        "donnees": {
            "nb_train": infos["nb_train"],
            "nb_test": int(len(test)),
            "periode": [str(base["date_mutation"].min().date()), str(base["date_mutation"].max().date())],
            "periode_train": infos["periode_train"],
            "periode_test": [str(test["date_mutation"].min().date()), str(test["date_mutation"].max().date())],
            "nettoyage": nettoyage,
        },
        "entrainement": infos,
        "test": resultats,
        "bootstrap": ic,
        "importances": importances,
        "intervalle": intervalle,
        "deploiement": deploiement,
    }
    (staging / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(load_config())


if __name__ == "__main__":
    main()
