import json

import joblib
import numpy as np
import pytest

import pandas as pd

from src.config import chemin, load_config
from src.evaluate import decision_deploiement, porte_deploiement
from src.features import feature_columns
from src.package import load_registry, next_version
from src.preprocess import preprocess
from src.train import build_models, cible, en_euros, metriques


def test_metriques_prediction_parfaite():
    y = np.array([50_000.0, 100_000.0, 200_000.0])
    m = metriques(y, y)
    assert m["rmse"] == 0 and m["mae"] == 0 and m["r2"] == 1 and m["pct_a_10pct"] == 100


def test_metriques_erreur_connue():
    m = metriques(np.array([100.0, 100.0]), np.array([110.0, 90.0]))
    assert m["rmse"] == pytest.approx(10) and m["mape"] == pytest.approx(10)


def test_porte_de_deploiement():
    assert decision_deploiement(30_000, None, 0.05)["deployer"]
    prod = {"version": "v1", "rmse": 30_000}
    assert decision_deploiement(31_000, prod, 0.05)["deployer"]       # +3,3 % : toléré
    assert not decision_deploiement(32_000, prod, 0.05)["deployer"]   # +6,7 % : refusé
    assert "v1" in decision_deploiement(32_000, prod, 0.05)["raison"]


def test_porte_compare_sur_les_ventes_que_la_prod_n_a_pas_vues(cfg):
    reel = np.array([100_000.0, 100_000.0, 100_000.0, 100_000.0])
    nouveau = np.array([200_000.0, 200_000.0, 100_000.0, 100_000.0])   # très faux sur les ventes déjà vues
    masque = np.array([False, False, True, True])                       # la prod n'a pas vu les 2 dernières
    prod = {"version": "v1", "rmse": 1_000.0, "masque": masque, "nb_ventes": 2, "rmse_enregistre": 30_000.0}
    d = porte_deploiement(reel, nouveau, prod, cfg)
    assert d["deployer"] and d["rmse_nouveau"] == 0 and d["nb_ventes_comparees"] == 2
    # trop peu de ventes nouvelles : repli sur le RMSE de test enregistré de la prod
    cfg["deployment"]["min_ventes_comparaison"] = 3
    d = porte_deploiement(reel, nouveau, prod, cfg)
    assert not d["deployer"] and d["rmse_prod"] == 30_000 and "enregistré" in d["raison"]


def test_les_deux_modeles_apprennent(brut, cfg):
    cfg["model"]["random_forest"]["n_estimators"] = 5
    base, _, _ = preprocess(brut, cfg)
    num, cat = feature_columns(cfg)
    for modele in build_models(cfg).values():
        modele.fit(base[num + cat], cible(base, cfg))
        pred = en_euros(modele.predict(base[num + cat]), cfg)
        assert np.all(pred > 0) and np.all(np.isfinite(pred))


def test_version_courante_versionnee():
    cfg = load_config()
    registry = load_registry(cfg)
    courant = registry["current"]
    assert courant and any(v["version"] == courant for v in registry["versions"])
    dossier = chemin(cfg["paths"]["models_dir"]) / courant
    for f in dossier.iterdir():
        assert f.stat().st_size < 100e6, f"{f.name} dépasse la limite GitHub"
    metrics = json.loads((dossier / "metrics.json").read_text(encoding="utf-8"))
    assert {"test", "entrainement", "donnees", "importances", "deploiement", "intervalle"} <= metrics.keys()
    prep = joblib.load(dossier / "preprocessing.joblib")
    assert {"tables", "features", "log_target", "projection"} <= prep.keys()
    # modèle servi réentraîné sur toutes les ventes : il connaît la dernière vente du jeu nettoyé
    base = pd.read_parquet(chemin(cfg["data"]["processed_dir"]) / "base.parquet")
    assert prep["tables"]["date_max_train"] == str(base["date_mutation"].max().date())
    assert not (dossier / "evaluation").exists()   # modèles d'évaluation non versionnés


def test_version_suivante(tmp_path, cfg):
    cfg["paths"]["registry"] = str(tmp_path / "registry.json")
    cfg["paths"]["models_dir"] = str(tmp_path)
    assert next_version(cfg) == "v1"
    (tmp_path / "v1").mkdir()
    (tmp_path / "registry.json").write_text(json.dumps({"current": "v1", "versions": [{"version": "v1"}]}))
    assert next_version(cfg) == "v2"
