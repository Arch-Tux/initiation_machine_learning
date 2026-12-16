"""Packaging : models/staging/ → models/v<N>/ et mise à jour de models/registry.json.

Le registre garde la liste des versions et "current", la version servie par l'app. La version n'est
servie que si l'évaluation l'a autorisée (porte de déploiement, voir src/evaluate.py).
Les modèles d'évaluation (models/staging/evaluation/, entraînés sans le test) ne sont pas versionnés :
seuls les modèles servis, réentraînés sur toutes les ventes, le sont.

Lancement : python -m src.package [--declencheur manuel]
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

from src.config import affiche, chemin, load_config

log = logging.getLogger(__name__)


def registry_path(cfg: dict) -> Path:
    return chemin(cfg["paths"]["registry"])


def load_registry(cfg: dict) -> dict:
    p = registry_path(cfg)
    if not p.exists():
        return {"current": None, "versions": []}
    return json.loads(p.read_text(encoding="utf-8"))


def save_registry(cfg: dict, registry: dict) -> None:
    registry_path(cfg).write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")


def next_version(cfg: dict) -> str:
    numeros = [int(v["version"][1:]) for v in load_registry(cfg)["versions"]]
    dossiers = [int(p.name[1:]) for p in chemin(cfg["paths"]["models_dir"]).glob("v*") if p.name[1:].isdigit()]
    return f"v{max(numeros + dossiers, default=0) + 1}"


def version_dir(cfg: dict, version: str) -> Path:
    return chemin(cfg["paths"]["models_dir"]) / version


def run(cfg: dict, version: str | None = None, declencheur: str = "manuel") -> dict:
    staging = chemin(cfg["paths"]["staging_dir"])
    metrics_file = staging / "metrics.json"
    if not metrics_file.exists():
        raise FileNotFoundError("models/staging/metrics.json absent : lancer src.train puis src.evaluate.")
    version = version or next_version(cfg)
    dest = version_dir(cfg, version)
    if dest.exists():
        raise FileExistsError(f"{dest} existe déjà : une version n'est jamais écrasée.")

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    decision = metrics["deploiement"]
    metrics["version"] = version
    metrics["declencheur"] = declencheur
    metrics_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(staging / "evaluation", ignore_errors=True)
    shutil.move(str(staging), str(dest))

    servi = metrics["modele_servi"]
    entree = {
        "version": version,
        "date": datetime.now().isoformat(timespec="seconds"),
        "declencheur": declencheur,
        "modele_servi": servi,
        "metriques_test": {**{k: metrics["test"][servi][k] for k in ("rmse", "mae", "r2", "mape", "mdape")},
                           **({"mdape_coeur": metrics["test_coeur"][servi]["mdape"]}
                              if metrics.get("test_coeur") else {})},
        "nb_train": metrics["donnees"]["nb_train"],
        "nb_test": metrics["donnees"]["nb_test"],
        "periode": metrics["donnees"]["periode"],
        "modele_servi_entraine_sur": metrics["donnees"].get("modele_servi"),
        "deploye": decision["deployer"],
        "decision": decision["raison"],
    }
    registry = load_registry(cfg)
    registry["versions"].append(entree)
    if decision["deployer"]:
        registry["current"] = version
    save_registry(cfg, registry)

    tailles = {f.name: round(f.stat().st_size / 1e6, 2) for f in dest.iterdir()}
    trop_gros = [n for n, mo in tailles.items() if mo >= 100]
    if trop_gros:
        raise RuntimeError(f"Fichiers ≥ 100 Mo (limite GitHub) : {trop_gros}")
    log.info("Version %s écrite dans %s (%s)", version, affiche(dest),
             ", ".join(f"{n} {mo} Mo" for n, mo in sorted(tailles.items())))
    log.info("%s → version servie : %s", decision["raison"], registry["current"])
    return entree


def main() -> None:
    parser = argparse.ArgumentParser(description="Versionne le modèle évalué (models/staging → models/v<N>)")
    parser.add_argument("--version", help="nom de version imposé (par défaut : suivante)")
    parser.add_argument("--declencheur", default="manuel", help="origine du run (manuel, pipeline, CI…)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(load_config(), args.version, args.declencheur)


if __name__ == "__main__":
    main()
