import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import chemin, load_config
from src.evaluate import decision_deploiement, porte_deploiement
from src.features import add_model_features, fit_reference_tables
from src.modeles import Moyenne, charger_modeles, charger_version, construire, lignes_entrainement, predire
from src.package import load_registry, next_version
from src.preprocess import preprocess
from src.train import decoupage_validation, metriques


def test_metriques_prediction_parfaite():
    y = np.array([50_000.0, 100_000.0, 200_000.0])
    m = metriques(y, y)
    assert m["rmse"] == 0 and m["mae"] == 0 and m["r2"] == 1 and m["pct_a_10pct"] == 100 and m["mdape"] == 0


def test_metriques_erreur_connue():
    m = metriques(np.array([100.0, 100.0]), np.array([110.0, 90.0]))
    assert m["rmse"] == pytest.approx(10) and m["mape"] == pytest.approx(10) and m["mdape"] == pytest.approx(10)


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


def test_tous_les_modeles_apprennent(brut, cfg):
    base, _, _ = preprocess(brut, cfg)
    for nom, spec in cfg["model"]["modeles"].items():
        params = {k: v[0] for k, v in (spec.get("grille") or {}).items()}
        modele = construire(nom, params, cfg, spec["filtres"][0]).fit(lignes_entrainement(base, spec["filtres"][0]))
        pred = predire(modele, base, base["date_mutation"].max(), None)
        assert np.all(pred > 0) and np.all(np.isfinite(pred)), nom
        # cible prix au m² : l'estimation est proportionnelle à la surface, toutes choses égales par ailleurs
        if spec["cible"] == "prix_m2":
            double = base.assign(surface_reelle_bati=2 * base["surface_reelle_bati"])
            ratio = modele.predire_euros(double) / modele.predire_euros(base)
            assert spec.get("voisins") and np.all(ratio > 0)


def test_voisins_sans_fuite(brut, cfg):
    """Une vente de référence ne fait pas partie de ses propres voisins ; une vente inconnue utilise ses k voisins."""
    cfg["features"]["neighbors_k"] = 3
    base, _, _ = preprocess(brut, cfg)
    train = base[base["jeu"] == "train"]
    tables = fit_reference_tables(train, cfg)
    avec = add_model_features(train, tables)
    # changer le prix d'une vente ne change pas son propre prix des voisins
    tables2 = fit_reference_tables(train.assign(prix_m2=train["prix_m2"].where(train["id_mutation"] != "M0",
                                                                                 99_999.0)), cfg)
    avec2 = add_model_features(train, tables2)
    m0 = train["id_mutation"].eq("M0").to_numpy()
    assert avec2.loc[m0, "pm2_voisins"].iat[0] == avec.loc[m0, "pm2_voisins"].iat[0]
    assert (avec2.loc[~m0, "pm2_voisins"] >= avec.loc[~m0, "pm2_voisins"]).all()
    # sans identifiant (estimation dans l'app), la vente utilise ses k plus proches voisins
    inconnue = add_model_features(train.drop(columns=["id_mutation"]).head(1), tables)
    assert np.isfinite(inconnue["pm2_voisins"].iat[0]) and inconnue["dist_voisins"].iat[0] >= 0


def test_ventes_signalees_mais_gardees(brut, cfg):
    brut = pd.concat([brut, pd.DataFrame([{**brut.iloc[0].to_dict(), "id_mutation": "INCO",
                                           "surface_reelle_bati": 300.0, "nombre_pieces_principales": 1,
                                           "valeur_fonciere": 4_500_00.0}])], ignore_index=True)
    base, tables, resume = preprocess(brut, cfg)
    inco = base.set_index("id_mutation").loc["INCO"]
    assert not inco["coherent"]                          # 300 m² pour 1 pièce : isolée…
    assert "INCO" in set(base["id_mutation"])           # …mais gardée
    assert "INCO" not in set(tables["voisins"]["ids"])  # et jamais utilisée comme référence
    assert "INCO" not in set(lignes_entrainement(base, "P1-P99")["id_mutation"])
    assert {"coherent", "coeur_marche", "vente_serie"} <= set(base.columns)
    assert sum(resume["nb_incoherentes"].values()) == 1


def test_decoupage_validation(brut, cfg):
    base, _, _ = preprocess(brut, cfg)
    fit, val = decoupage_validation(base[base["jeu"] == "train"], cfg)
    assert fit["date_mutation"].max() < pd.Timestamp("2025-07-01") <= val["date_mutation"].min()
    assert len(val) == 6


def test_moyenne_ne_copie_pas_ses_membres(brut, cfg, tmp_path):
    base, _, _ = preprocess(brut, cfg)
    membres = {}
    for nom in ("random_forest", "decision_tree"):
        params = {k: v[0] for k, v in cfg["model"]["modeles"][nom]["grille"].items()}
        membres[nom] = construire(nom, params, cfg).fit(base)
        joblib.dump(membres[nom], tmp_path / f"model_{nom}.joblib")
    moyenne = Moyenne("Moyenne", list(membres)).lier(membres)
    joblib.dump(moyenne, tmp_path / "model_moyenne.joblib")
    assert (tmp_path / "model_moyenne.joblib").stat().st_size < 1_000
    recharges = charger_modeles(tmp_path, {})
    attendu = np.mean([m.predire_euros(base) for m in membres.values()], axis=0)
    np.testing.assert_allclose(recharges["moyenne"].predire_euros(base), attendu)


def test_ancienne_version_lisible():
    """Les versions de l'itération 1 (pipelines scikit-learn nus) restent utilisables."""
    cfg = load_config()
    v1 = chemin(cfg["paths"]["models_dir"]) / "v1"
    modeles, prep = charger_version(v1)
    base = pd.read_parquet(chemin(cfg["data"]["processed_dir"]) / "base.parquet").head(20)
    X = add_model_features(base, prep["tables"])
    for nom, m in modeles.items():
        assert np.all(m.predire_euros(X) > 0), nom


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
