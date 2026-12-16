"""Évaluation des modèles d'évaluation (models/staging/evaluation/, entraînés sans le test) sur le jeu de test
(1er semestre 2026).

Les ventes de test sont postérieures aux données d'entraînement : elles sont projetées comme en production
(temps figé au dernier mois vu + inflation, voir src/features.projeter). Les métriques sans projection sont
gardées pour comparaison.

Produit models/staging/metrics.json (lu par le tableau de bord Streamlit) :
- métriques de test (RMSE, MAE, R², MAPE, erreur médiane…) de chaque modèle, sur toutes les ventes du test et sur
  le cœur de marché (P5-P95, indicateur principal de l'itération 2), erreurs par segment, intervalles de confiance
  bootstrap (dont l'écart d'erreur médiane avec la baseline) ;
- choix du modèle servi (config `model.selection`) : meilleure erreur médiane sur le cœur de marché de la
  validation (itération 2), le test ne sert pas à choisir ;
- importance des variables (impureté du Random Forest + permutation sur le test, modèle servi et baseline) ;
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

from src.config import chemin, load_config
from src.features import add_model_features, parametres_projection, projeter
from src.modeles import BASELINE, MOYENNE, NOMS, charger_modeles, charger_version
from src.package import load_registry, version_dir
from src.train import load_base, mdape, metriques

log = logging.getLogger(__name__)


def importances_impurete(modele) -> dict:
    """Importances du Random Forest, en regroupant les colonnes one-hot par variable d'origine."""
    pipeline = modele.pipeline
    noms = pipeline.named_steps["prep"].get_feature_names_out()
    valeurs = pipeline.named_steps["model"].feature_importances_
    cat = next((list(cols) for nom, _, cols in pipeline.named_steps["prep"].transformers_ if nom == "cat"), [])
    total = {f: 0.0 for f in modele.variables}
    for nom, v in zip(noms, valeurs):
        brut = nom.split("__", 1)[1]
        cle = next((c for c in cat if brut.startswith(f"{c}_")), brut)
        total[cle] += float(v)
    return dict(sorted(total.items(), key=lambda kv: -kv[1]))


def importances_permutation(modele, X: pd.DataFrame, y_log: np.ndarray, cfg: dict) -> dict:
    """Hausse du RMSE (en log) quand on mélange une variable : mesure ce que le modèle perd sans elle."""
    rng = np.random.default_rng(cfg["model"]["random_state"])
    rmse = lambda d: float(np.sqrt(np.mean((np.log(modele.predire_euros(d)) - y_log) ** 2)))  # noqa: E731
    reference = rmse(X)
    res = {}
    for var in modele.variables:
        hausses = []
        for _ in range(cfg["model"]["permutation_repeats"]):
            Xp = X.copy()
            Xp[var] = rng.permutation(Xp[var].to_numpy())
            hausses.append(rmse(Xp) - reference)
        res[var] = {"moyenne": float(np.mean(hausses)), "ecart_type": float(np.std(hausses))}
    return dict(sorted(res.items(), key=lambda kv: -kv[1]["moyenne"]))


def bootstrap(reel: np.ndarray, preds: dict[str, np.ndarray], servi: str, coeur: np.ndarray, cfg: dict) -> dict:
    """Intervalles de confiance à 95 % (bootstrap apparié : les mêmes ventes tirées pour tous les modèles) du RMSE,
    du MAE et de l'erreur médiane, et de l'écart entre le modèle servi et chaque autre modèle."""
    rng = np.random.default_rng(cfg["model"]["random_state"])
    tirages = cfg["model"]["bootstrap"]
    ic = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731

    def tirer(masque: np.ndarray) -> dict:
        r = reel[masque]
        idx = rng.integers(0, len(r), size=(tirages, len(r)))
        stats = {}
        for m, p in preds.items():
            e = p[masque] - r
            stats[m] = {"rmse": np.sqrt(np.mean(e[idx] ** 2, axis=1)), "mae": np.mean(np.abs(e[idx]), axis=1),
                        "mdape": 100 * np.median(np.abs(e[idx]) / r[idx], axis=1)}
        return stats

    tout, sur_coeur = tirer(np.ones(len(reel), dtype=bool)), tirer(coeur) if coeur.any() else None
    autres = [m for m in preds if m != servi]
    ecart = lambda stats, cle, m: {"ic95": ic(stats[servi][cle] - stats[m][cle]),  # noqa: E731
                                   "significatif": bool(ic(stats[servi][cle] - stats[m][cle])[0] > 0
                                                        or ic(stats[servi][cle] - stats[m][cle])[1] < 0)}
    res = {
        "tirages": tirages,
        "ic95": {m: {k: ic(v) for k, v in s.items()} for m, s in tout.items()},
        "ecart_rmse_servi_moins_autre": {m: ecart(tout, "rmse", m) for m in autres},
        "ecart_mdape_servi_moins_autre": {m: ecart(tout, "mdape", m) for m in autres},
    }
    if sur_coeur:
        res["ic95_coeur"] = {m: {"mdape": ic(s["mdape"])} for m, s in sur_coeur.items()}
        res["ecart_mdape_coeur_servi_moins_autre"] = {m: ecart(sur_coeur, "mdape", m) for m in autres}
    return res


def segments(test: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict:
    """Erreur médiane de chaque modèle par segment du test (taille, ventes signalées par le prétraitement)."""
    surface = test["surface_reelle_bati"]
    masques = {
        "Surface ≤ 20 m²": surface <= 20,
        "Surface 20 – 90 m²": (surface > 20) & (surface <= 90),
        "Surface > 90 m²": surface > 90,
        "Cœur de marché (P5 – P95)": test["coeur_marche"],
        "Hors cœur de marché": ~test["coeur_marche"],
        "Ventes en série": test["vente_serie"],
        "Ventes incohérentes (surface / pièces)": ~test["coherent"],
    }
    reel = test["valeur_fonciere"].to_numpy()
    res = {}
    for nom, masque in masques.items():
        masque = masque.to_numpy(dtype=bool)
        if masque.any():
            res[nom] = {"n": int(masque.sum()), "mdape": {m: mdape(reel[masque], p[masque]) for m, p in preds.items()}}
    return res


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
    modeles, prep = charger_version(dossier)
    modele = modeles[entree["modele_servi"]]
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
    X, coef = projeter(X, nouvelles["date_mutation"], date_max, prep.get("projection") or parametres_projection(cfg))
    pred = modele.predire_euros(X) * coef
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


def choisir_servi(infos: dict, resultats: dict, cfg: dict) -> tuple[str, str]:
    selection = cfg["model"]["selection"]
    if selection == "validation":
        val = infos["validation"]["resultats"]
        return (min(val, key=lambda n: val[n].get("mdape_coeur", val[n]["mdape"])),
                "la meilleure erreur médiane sur le cœur de marché de la validation (2e semestre 2025)")
    if selection == "cv":
        cv = {n: infos["modeles"][n]["validation_croisee"]["moyenne"]["rmse"] for n in resultats}
        return min(cv, key=cv.get), "le meilleur RMSE moyen en validation croisée temporelle (train)"
    return min(resultats, key=lambda n: resultats[n]["rmse"]), "le meilleur RMSE sur le test"


def run(cfg: dict) -> dict:
    staging = chemin(cfg["paths"]["staging_dir"])
    infos = json.loads((staging / "train.json").read_text(encoding="utf-8"))
    prep = joblib.load(staging / "preprocessing.joblib")
    base = load_base(cfg)
    tables_eval = prep["tables_evaluation"]
    test = add_model_features(base[base["jeu"] == "test"].reset_index(drop=True), tables_eval)
    reel = test["valeur_fonciere"].to_numpy()
    coeur = test["coeur_marche"].to_numpy(dtype=bool)

    # Projection du test comme en production : temps figé au dernier mois du train + inflation
    X_test, coef = projeter(test, test["date_mutation"], tables_eval["date_max_train"], prep["projection"])
    log.info("Projection du test (%s) : coefficient d'inflation de %.4f à %.4f", prep["projection"]["methode"],
             coef.min(), coef.max())
    modeles = charger_modeles(staging / "evaluation", prep)
    ordre = [n for n in (BASELINE, "decision_tree", "random_forest", "xgboost", "lightgbm", MOYENNE) if n in modeles]
    modeles = {n: modeles[n] for n in ordre + [n for n in modeles if n not in ordre]}
    preds = {nom: m.predire_euros(X_test) * coef for nom, m in modeles.items()}
    resultats = {nom: metriques(reel, p) for nom, p in preds.items()}
    resultats_coeur = {nom: metriques(reel[coeur], p[coeur]) for nom, p in preds.items()} if coeur.any() else {}
    sans_projection = {nom: metriques(reel, m.predire_euros(test)) for nom, m in modeles.items()}
    for nom, r in resultats.items():
        log.info("%-32s erreur médiane %5.2f %% (cœur %5.2f %%) | RMSE %7.0f € | MAE %7.0f € | R² %.3f",
                 NOMS.get(nom, nom), r["mdape"], resultats_coeur.get(nom, {}).get("mdape", float("nan")),
                 r["rmse"], r["mae"], r["r2"])
    servi, critere = choisir_servi(infos, resultats, cfg)
    log.info("Modèle servi : %s (%s)", NOMS.get(servi, servi), critere)
    ic = bootstrap(reel, preds, servi, coeur, cfg)
    if servi != BASELINE and BASELINE in preds:
        for cle, libelle in (("ecart_mdape_coeur_servi_moins_autre", "cœur"), ("ecart_mdape_servi_moins_autre",
                                                                                 "toutes")):
            if cle in ic:
                e = ic[cle][BASELINE]
                log.info("Écart d'erreur médiane %s − baseline (%s) : IC95 [%.2f ; %.2f] pt → %s", NOMS[servi],
                         libelle, *e["ic95"], "significatif" if e["significatif"] else "non significatif")

    log.info("Importance des variables (permutation, %d répétitions)…", cfg["model"]["permutation_repeats"])
    # Cible ramenée au niveau de prix du dernier mois du train (le modèle prédit avant actualisation)
    y_log = np.log(reel) - np.log(coef)
    pour_permutation = [n for n in (servi, BASELINE) if n in modeles]
    importances = {
        "impurete_random_forest": importances_impurete(modeles["random_forest"]) if "random_forest" in modeles
        else {},
        "permutation": {nom: importances_permutation(modeles[nom], X_test, y_log, cfg)
                        for nom in dict.fromkeys(pour_permutation)},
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
                        "nb_dependances", "code_postal", "section", "adresse_nom_voie", "latitude", "longitude",
                        "valeur_fonciere", "prix_m2_ref_section", "pm2_voisins", "coeur_marche", "coherent",
                        "vente_serie"]].copy()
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
        "iteration": 2,
        "modele_servi": servi,
        "modele_reference": BASELINE,
        "critere_selection": critere,
        "donnees": {
            "nb_train": infos["nb_train"],
            "nb_test": int(len(test)),
            "nb_test_coeur": int(coeur.sum()),
            "periode": [str(base["date_mutation"].min().date()), str(base["date_mutation"].max().date())],
            "periode_train": infos["periode_train"],
            "periode_test": [str(test["date_mutation"].min().date()), str(test["date_mutation"].max().date())],
            # Modèle servi : réentraîné sur toutes les ventes après l'évaluation (model.refit_all)
            "modele_servi": infos.get("modele_final"),
            "nettoyage": nettoyage,
        },
        "entrainement": infos,
        "test": resultats,
        "test_coeur": resultats_coeur,
        "test_sans_projection": sans_projection,
        "segments": segments(test, preds),
        "projection": {**infos["projection"],
                       "date_max_donnees_evaluation": tables_eval["date_max_train"],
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
