"""Pipeline automatisé : nouvelles données → qualité → prétraitement → réentraînement → évaluation
→ modèle versionné → redéploiement (mise à jour de "current" dans models/registry.json).

Étapes :
1. ingestion      : lots CSV déposés dans data/incoming/ (même schéma que les fichiers DVF bruts)
2. qualité brute  : schéma, commune, manquants des lots et de l'ensemble (porte de qualité)
3. prétraitement  : data/raw + data/archive + lots entrants → data/processed/base.parquet
4. qualité nettoyé: schéma, types, tailles train / test (porte de qualité)
5. entraînement   : baseline + 4 modèles à arbres et leur moyenne, réglés sur la validation, validation
                    croisée temporelle (itération 2)
6. évaluation     : métriques de test, comparaison avec le modèle en prod (porte de déploiement)
7. packaging      : models/v<N>/ + registry.json ("current" ne change que si la porte est franchie)
8. archivage      : les lots traités passent de data/incoming/ à data/archive/

Sans nouveau lot, le pipeline ne fait rien (sauf --force, ou s'il n'existe encore aucun modèle).
Chaque run est ajouté à reports/pipeline_runs.json ; le log du dernier run est dans reports/pipeline_last.log.

Lancement : python -m src.pipeline [--force] [--declencheur manuel|ci|app]
Code de sortie : 0 si le pipeline est allé au bout (modèle déployé ou non), 1 si une étape a échoué.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from src import evaluate, package, preprocess, quality, train
from src.config import chemin, load_config

log = logging.getLogger("pipeline")


class EchecEtape(Exception):
    """Une étape (ou une porte de qualité) a échoué : le pipeline s'arrête."""


def lots_entrants(cfg: dict) -> list[Path]:
    return sorted(chemin(cfg["data"]["incoming_dir"]).glob("*.csv"))


def archiver(cfg: dict, lots: list[Path]) -> list[str]:
    archive = chemin(cfg["data"]["archive_dir"])
    archive.mkdir(parents=True, exist_ok=True)
    horodatage = datetime.now().strftime("%Y%m%dT%H%M%S")
    noms = []
    for lot in lots:
        dest = archive / f"{horodatage}_{lot.name}"
        shutil.move(str(lot), str(dest))
        noms.append(dest.name)
    return noms


def charger_historique(cfg: dict) -> list[dict]:
    p = chemin(cfg["paths"]["pipeline_history"])
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def enregistrer_run(cfg: dict, run: dict) -> None:
    historique = charger_historique(cfg) + [run]
    chemin(cfg["paths"]["pipeline_history"]).write_text(
        json.dumps(historique, ensure_ascii=False, indent=2), encoding="utf-8")


class Verrou:
    """Empêche deux runs simultanés (ex. double clic sur le bouton de l'app)."""

    def __init__(self, cfg: dict) -> None:
        self.path = chemin(cfg["paths"]["reports_dir"]) / ".pipeline.lock"

    def __enter__(self):
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise EchecEtape(f"Un pipeline est déjà en cours ({self.path.name} présent).") from None
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


def run(cfg: dict, force: bool = False, declencheur: str = "manuel") -> dict:
    debut = time.perf_counter()
    lots = lots_entrants(cfg)
    registry = package.load_registry(cfg)
    version = package.next_version(cfg)
    resultat = {
        "run": datetime.now().isoformat(timespec="seconds"),
        "declencheur": declencheur,
        "lots": [lot.name for lot in lots],
        "version_avant": registry.get("current"),
        "version": None,
        "statut": "en cours",
        "etapes": [],
    }

    if not lots and not force and registry.get("current"):
        log.info("Aucun nouveau lot dans data/incoming/ : rien à faire (--force pour réentraîner quand même).")
        resultat.update(statut="rien à faire", duree_s=0.0)
        return resultat

    # Le log du dernier vrai run (pas des runs "rien à faire") va dans reports/pipeline_last.log
    fichier_log = logging.FileHandler(chemin(cfg["paths"]["pipeline_log"]), mode="w", encoding="utf-8")
    fichier_log.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    logging.getLogger().addHandler(fichier_log)

    log.info("Run %s (déclencheur : %s) → version %s, %d lot(s) entrant(s) : %s", resultat["run"], declencheur,
             version, len(lots), ", ".join(resultat["lots"]) or "aucun")

    def etape(nom: str, fonction):
        log.info("▶ %s", nom)
        t0 = time.perf_counter()
        try:
            sortie = fonction()
        except Exception as e:
            resultat["etapes"].append({"etape": nom, "statut": "erreur", "duree_s": round(time.perf_counter() - t0, 2),
                                       "message": str(e)})
            log.error("✖ %s : %s", nom, e)
            raise EchecEtape(f"{nom} : {e}") from e
        resultat["etapes"].append({"etape": nom, "statut": "ok", "duree_s": round(time.perf_counter() - t0, 2)})
        log.info("✔ %s (%.1f s)", nom, time.perf_counter() - t0)
        return sortie

    def porte(rapport: dict) -> dict:
        quality.afficher(rapport)
        if rapport["statut"] == "erreur":
            erreurs = [c["controle"] for r in rapport["rapports"] for c in r["controles"] if c["statut"] == "erreur"]
            raise ValueError(f"porte de qualité non franchie ({', '.join(erreurs)})")
        return rapport

    try:
        with Verrou(cfg):
            brut = etape("1-2. Ingestion et qualité des données brutes", lambda: porte(quality.run_raw(cfg, lots)))
            etape("3. Prétraitement", lambda: preprocess.run(cfg, version, extra_files=lots))
            traite = etape("4. Qualité du jeu nettoyé", lambda: porte(quality.run_processed(cfg)))
            quality.ecrire_rapport(cfg, version, {"brut": brut, "traite": traite,
                                                  "statut": quality.statut_global(*brut["rapports"],
                                                                                  *traite["rapports"])})
            etape("5. Entraînement", lambda: train.run(cfg))
            metrics = etape("6. Évaluation et porte de déploiement", lambda: evaluate.run(cfg))
            entree = etape("7. Packaging et redéploiement", lambda: package.run(cfg, version, declencheur))
            resultat["archives"] = etape("8. Archivage des lots traités", lambda: archiver(cfg, lots))
        resultat.update(version=version, deploye=entree["deploye"], decision=entree["decision"],
                        modele_servi=metrics["modele_servi"], metriques_test=entree["metriques_test"],
                        statut="déployé" if entree["deploye"] else "non déployé")
    except EchecEtape as e:
        resultat.update(statut="échec", erreur=str(e))
    finally:
        resultat["duree_s"] = round(time.perf_counter() - debut, 2)
        resultat["version_apres"] = package.load_registry(cfg).get("current")
        enregistrer_run(cfg, resultat)
        log.info("Fin du run : %s en %.1f s — version servie : %s", resultat["statut"].upper(),
                 resultat["duree_s"], resultat["version_apres"])
        logging.getLogger().removeHandler(fichier_log)
        fichier_log.close()
    return resultat


def configurer_logs() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    racine = logging.getLogger()
    racine.setLevel(logging.INFO)
    racine.addHandler(handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline automatisé : nouvelles données → nouvelle version servie")
    parser.add_argument("--force", action="store_true", help="réentraîner même sans nouveau lot")
    parser.add_argument("--declencheur", default="manuel", help="origine du run : manuel, ci, app…")
    args = parser.parse_args()
    cfg = load_config()
    configurer_logs()
    resultat = run(cfg, args.force, args.declencheur)
    sys.exit(1 if resultat["statut"] == "échec" else 0)


if __name__ == "__main__":
    main()
