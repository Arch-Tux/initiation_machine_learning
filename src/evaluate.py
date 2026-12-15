"""Évaluation des modèles d'évaluation (models/staging/evaluation/, entraînés sans le test) sur le jeu de test
(1er semestre 2026).

Les ventes de test sont postérieures aux données d'entraînement : elles sont projetées comme en production
(temps figé au dernier mois vu + inflation, voir src/features.projeter). Les métriques sans projection sont
gardées pour comparaison.

Produit models/staging/metrics.json (lu par le tableau de bord Streamlit) :
- métriques de test (RMSE, MAE, R², MAPE…) des deux modèles, avec intervalles de confiance bootstrap ;
- choix du modèle servi : meilleur RMSE en validation croisée temporelle (config `model.selection`) ;
- importance des variables (impureté du Random Forest + permutation sur le test pour les deux modèles) ;
- fourchette d'estimation (quantiles du ratio prix réel / prix prédit sur le test) ;
- porte de déploiement : le nouveau modèle n'est servi que si son RMSE n'est pas pire de plus de
  `deployment.tolerance` que celui du modèle en prod, les deux évalués sur les MÊMES ventes. Le modèle en
  prod a été réentraîné sur toutes ses données : il est réévalué (avec ses propres objets de prétraitement)
  sur les ventes du test qu'il n'a pas vues ; s'il y en a trop peu, on compare au RMSE de test enregistré
  lors de son évaluation.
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
from src.features import add_model_features, feature_columns, parametres_projection, projeter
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


def decision_deploiement(rmse_nouveau: float, prod: dict | None, tol: float,
                         perimetre: str = "sur le même test") -> dict:
    """Déployer si RMSE nouveau ≤ RMSE prod × (1 + tolérance), les deux mesurés sur les mêmes ventes."""
    if prod is None:
        return {"deployer": True, "raison": "Premier modèle : déployé d'office.", "tolerance": tol,
                "rmse_nouveau": rmse_nouveau, "rmse_prod": None, "version_prod": None}
    seuil = prod["rmse"] * (1 + tol)
    ok = rmse_nouveau <= seuil
    action = "déployé" if ok else f"NON déployé, la prod reste en {prod['version']}"
    euros = lambda x: f"{x:,.0f} €".replace(",", " ")  # noqa: E731
    raison = (f"RMSE {euros(rmse_nouveau)} {'≤' if ok else '>'} {euros(seuil)} "
              f"(RMSE de {prod['version']} {perimetre} + {tol:.0%}) : {action}.")
    return {
        "deployer": bool(ok), "raison": raison, "tolerance": tol, "rmse_nouveau": rmse_nouveau,
        "rmse_prod": prod["rmse"], "version_prod": prod["version"], "perimetre": perimetre,
        "metriques_prod_sur_ce_test": {k: v for k, v in prod.items()
                                       if k not in ("pred", "version", "modele", "masque")},
    }


def evaluer_prod(test: pd.DataFrame, cfg: dict) -> dict | None:
    """Modèle actuellement en prod (None s'il n'y en a pas), réévalué sur les ventes du test qu'il n'a pas vues
    (postérieures à ses données d'entraînement), projeté comme il l'est dans l'app.

    Renvoie aussi le RMSE de test enregistré lors de sa propre évaluation (repli de la porte de déploiement)."""
    registry = load_registry(cfg)
    courant = registry.get("current")
    if not courant:
        return None
    entree = next(v for v in registry["versions"] if v["version"] == courant)
    dossier = version_dir(cfg, courant)
    modele = joblib.load(dossier / f"model_{entree['modele_servi']}.joblib")
    prep = joblib.load(dossier / "preprocessing.joblib")
    enregistre = json.loads((dossier / "metrics.json").read_text(encoding="utf-8"))
    date_max = pd.Timestamp(prep["tables"]["date_max_train"])
    masque = (test["date_mutation"] > date_max).to_numpy()
    sortie = {"version": courant, "modele": entree["modele_servi"], "masque": masque,
              "nb_ventes": int(masque.sum()), "date_max_donnees": str(date_max.date()),
              "rmse_enregistre": float(enregistre["test"][entree["modele_servi"]]["rmse"])}
    if not masque.any():
        return sortie
    nouvelles = test[masque]
    X = add_model_features(nouvelles, prep["tables"])
    X = X[prep["features"]["numeriques"] + prep["features"]["categorielles"]]
    X, coef = projeter(X, nouvelles["date_mutation"], date_max, prep.get("projection") or parametres_projection(cfg))
    pred = (np.exp(modele.predict(X)) if prep["log_target"] else modele.predict(X)) * coef
    return {**sortie, "pred": pred, **metriques(nouvelles["valeur_fonciere"].to_numpy(), pred)}


def porte_deploiement(reel: np.ndarray, pred_servi: np.ndarray, prod: dict | None, cfg: dict) -> dict:
    """Compare le nouveau modèle au modèle en prod sur les mêmes ventes (voir evaluer_prod)."""
    tol = cfg["deployment"]["tolerance"]
    if prod is None:
        return decision_deploiement(metriques(reel, pred_servi)["rmse"], None, tol)
    n, v = prod["nb_ventes"], prod["version"]
    minimum = cfg["deployment"].get("min_ventes_comparaison", 1)
    if n >= minimum:
        m = prod["masque"]
        decision = decision_deploiement(metriques(reel[m], pred_servi[m])["rmse"], prod, tol,
                                        f"sur les {n} ventes du test postérieures à ses données")
    else:
        decision = decision_deploiement(metriques(reel, pred_servi)["rmse"],
                                        {"version": v, "rmse": prod["rmse_enregistre"]}, tol,
                                        "enregistré à son évaluation")
        decision["raison"] += (f" Repli sur ce RMSE : {n} vente(s) du test seulement après les données de {v} "
                               f"(minimum {minimum}).")
    decision["nb_ventes_comparees"] = int(n)
    return decision


def run(cfg: dict) -> dict:
    staging = chemin(cfg["paths"]["staging_dir"])
    infos = json.loads((staging / "train.json").read_text(encoding="utf-8"))
    prep = joblib.load(staging / "preprocessing.joblib")
    base = load_base(cfg)
    test = base[base["jeu"] == "test"].reset_index(drop=True)
    num, cat = feature_columns(cfg)
    X_brut, y_test_modele = test[num + cat], cible(test, cfg)
    reel = test["valeur_fonciere"].to_numpy()

    # Projection du test comme en production : temps figé au dernier mois du train + inflation
    X_test, coef = projeter(X_brut, test["date_mutation"], prep["tables_evaluation"]["date_max_train"],
                            prep["projection"])
    log.info("Projection du test (%s) : coefficient d'inflation de %.4f à %.4f", prep["projection"]["methode"],
             coef.min(), coef.max())
    modeles = {nom: joblib.load(staging / "evaluation" / f"model_{nom}.joblib") for nom in NOMS}
    preds = {nom: en_euros(m.predict(X_test), cfg) * coef for nom, m in modeles.items()}
    resultats = {nom: metriques(reel, p) for nom, p in preds.items()}
    sans_projection = {nom: metriques(reel, en_euros(m.predict(X_brut), cfg)) for nom, m in modeles.items()}
    for nom, r in resultats.items():
        log.info("%-32s RMSE %7.0f € | MAE %7.0f € | R² %.3f | MAPE %.1f %% (sans projection : RMSE %7.0f €)",
                 NOMS[nom], r["rmse"], r["mae"], r["r2"], r["mape"], sans_projection[nom]["rmse"])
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
    # Cible ramenée au niveau de prix du dernier mois du train (le modèle prédit avant actualisation)
    y_perm = y_test_modele - np.log(coef) if cfg["model"]["log_target"] else y_test_modele / coef
    importances = {
        "impurete_random_forest": importances_impurete(modeles["random_forest"], num, cat),
        "permutation": {nom: importances_permutation(m, X_test, y_perm, cfg) for nom, m in modeles.items()},
    }

    q_bas, q_haut = cfg["model"]["interval_quantiles"]
    ratio = reel / preds[servi]
    intervalle = {"quantiles": [q_bas, q_haut],
                  "ratio_bas": float(np.quantile(ratio, q_bas)), "ratio_haut": float(np.quantile(ratio, q_haut))}

    # Porte de déploiement
    prod = evaluer_prod(test, cfg)
    deploiement = porte_deploiement(reel, preds[servi], prod, cfg)
    log.info("Porte de déploiement : %s", deploiement["raison"])

    predictions = test[["id_mutation", "date_mutation", "surface_reelle_bati", "nombre_pieces_principales",
                        "nb_dependances", "code_postal", "section", "latitude", "longitude", "valeur_fonciere",
                        "prix_m2_ref_section"]].copy()
    for nom, p in preds.items():
        predictions[f"pred_{nom}"] = p
    predictions["coef_inflation"] = coef
    if prod is not None and "pred" in prod:
        predictions["pred_prod"] = np.nan
        predictions.loc[prod["masque"], "pred_prod"] = prod["pred"]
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
            # Modèle servi : réentraîné sur toutes les ventes après l'évaluation (model.refit_all)
            "modele_servi": infos.get("modele_final"),
            "nettoyage": nettoyage,
        },
        "entrainement": infos,
        "test": resultats,
        "test_sans_projection": sans_projection,
        "projection": {**infos["projection"],
                       "date_max_donnees_evaluation": prep["tables_evaluation"]["date_max_train"],
                       "date_max_donnees": prep["tables"]["date_max_train"],
                       "date_max_estimation": cfg["projection"]["date_max"],
                       "coef_inflation_test": [float(coef.min()), float(coef.max())]},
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
