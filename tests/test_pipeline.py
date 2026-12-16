"""Test d'intégration du pipeline sur un petit jeu synthétique, dans des dossiers temporaires."""
import json

import pandas as pd
import pytest

from src import pipeline
from src.package import load_registry
from tests.conftest import ligne


@pytest.fixture
def env(tmp_path, cfg, brut):
    for cle in ("raw_dir", "processed_dir", "incoming_dir", "archive_dir"):
        cfg["data"][cle] = str(tmp_path / "data" / cle)
        (tmp_path / "data" / cle).mkdir(parents=True)
    (tmp_path / "models").mkdir()
    (tmp_path / "reports").mkdir()
    cfg["paths"].update({
        "models_dir": str(tmp_path / "models"), "staging_dir": str(tmp_path / "models" / "staging"),
        "registry": str(tmp_path / "models" / "registry.json"), "reports_dir": str(tmp_path / "reports"),
        "pipeline_history": str(tmp_path / "reports" / "runs.json"), "pipeline_log": str(tmp_path / "run.log"),
    })
    cfg["model"].update(cv_folds=2, bootstrap=20, permutation_repeats=1)
    brut.to_csv(tmp_path / "data" / "raw_dir" / f"dvf_2025_{cfg['zone']['commune']}.csv", index=False)
    return tmp_path, cfg


def lot_valide():
    dates = pd.date_range("2026-07-01", periods=6, freq="MS") + pd.Timedelta(days=9)
    return pd.DataFrame([ligne(f"N{i}", d.date(), "Appartement", valeur=101_000 + 500 * i,
                               parcelle="87085000AB0002") for i, d in enumerate(dates)])


def test_premier_run_puis_rien_a_faire(env):
    tmp, cfg = env
    r1 = pipeline.run(cfg)
    assert r1["statut"] == "déployé" and r1["version"] == "v1"
    assert load_registry(cfg)["current"] == "v1"
    assert (tmp / "models" / "v1" / "metrics.json").exists()
    # itération 2 : tous les modèles candidats et la moyenne sont versionnés, réglés sur la validation
    noms = {f.stem.removeprefix("model_") for f in (tmp / "models" / "v1").glob("model_*.joblib")}
    assert noms == {*cfg["model"]["modeles"], "moyenne"}
    metrics = json.loads((tmp / "models" / "v1" / "metrics.json").read_text())
    assert metrics["modele_servi"] in noms and set(metrics["test"]) == noms
    assert "resultats" in metrics["entrainement"]["validation"]
    assert pipeline.run(cfg)["statut"] == "rien à faire"
    assert len(json.loads((tmp / "reports" / "runs.json").read_text())) == 1


def test_nouveau_lot_nouvelle_version_et_archivage(env):
    tmp, cfg = env
    pipeline.run(cfg)
    lot_valide().to_csv(tmp / "data" / "incoming_dir" / "lot.csv", index=False)
    r2 = pipeline.run(cfg, declencheur="ci")
    assert r2["statut"] in ("déployé", "non déployé") and r2["version"] == "v2"
    # porte de déploiement : v1 (réentraînée jusqu'au 15/06/2026) comparée sur les ventes du lot, jamais vues
    assert "postérieures à ses données" in r2["decision"]
    metrics = json.loads((tmp / "models" / "v2" / "metrics.json").read_text())
    assert metrics["donnees"]["modele_servi"]["periode"][1] == "2026-12-10"   # le lot est dans le modèle servi
    assert [v["version"] for v in load_registry(cfg)["versions"]] == ["v1", "v2"]
    assert not list((tmp / "data" / "incoming_dir").glob("*.csv"))
    assert len(list((tmp / "data" / "archive_dir").glob("*_lot.csv"))) == 1
    # le lot archivé fait désormais partie des données d'entraînement
    base = pd.read_parquet(tmp / "data" / "processed_dir" / "base.parquet")
    assert base["id_mutation"].str.startswith("N").any()


def test_lot_invalide_bloque_par_la_porte_de_qualite(env):
    tmp, cfg = env
    pipeline.run(cfg)
    lot_valide().drop(columns=["valeur_fonciere"]).to_csv(tmp / "data" / "incoming_dir" / "casse.csv", index=False)
    r = pipeline.run(cfg)
    assert r["statut"] == "échec" and "qualité" in r["erreur"]
    assert (tmp / "data" / "incoming_dir" / "casse.csv").exists()   # le lot reste en attente
    assert load_registry(cfg)["current"] == "v1"
    assert not (tmp / "reports" / ".pipeline.lock").exists()
