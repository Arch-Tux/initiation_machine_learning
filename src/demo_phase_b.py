"""Démonstration reproductible de la Phase B, dans un dossier à part (le dépôt n'est pas modifié).

Scénario « nouvelles données → nouvelle version servie » avec de vraies données :
1. copie du projet dans un dossier de démo, SANS le fichier brut le plus récent (1er semestre 2026) ;
2. premier run du pipeline → v1, évaluée en s'entraînant sur 2021-01 → 2025-06 et en testant sur le
   2e semestre 2025, puis réentraînée sur toutes ses ventes (jusqu'au 31/12/2025) pour être servie ;
3. le fichier 2026 est déposé dans data/incoming/ comme un nouveau lot ;
4. second run du pipeline, sans intervention → qualité, réentraînement, comparaison avec v1 sur les ventes
   de 2026 (que v1 n'a jamais vues), v2 servie si la porte de déploiement est franchie, lot archivé.

Lancement : python -m src.demo_phase_b [--dossier /tmp/demo_phase_b]
Puis, pour voir le résultat dans l'app : streamlit run <dossier>/streamlit_app.py
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.config import ROOT, load_config

A_COPIER = ["src", "app", "streamlit_app.py", ".streamlit", "config.yaml", "requirements.txt", "data/reference"]


def preparer(dossier: Path, cfg: dict) -> Path:
    if dossier.exists():
        shutil.rmtree(dossier)
    for nom in A_COPIER:
        source = ROOT / nom
        if source.is_dir():
            shutil.copytree(source, dossier / nom, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            (dossier / nom).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dossier / nom)
    for d in ("raw_dir", "processed_dir", "incoming_dir", "archive_dir"):
        (dossier / cfg["data"][d]).mkdir(parents=True, exist_ok=True)
    (dossier / cfg["paths"]["models_dir"]).mkdir(parents=True, exist_ok=True)
    (dossier / cfg["paths"]["reports_dir"]).mkdir(parents=True, exist_ok=True)

    bruts = sorted((ROOT / cfg["data"]["raw_dir"]).glob(f"dvf_*_{cfg['zone']['commune']}.csv"))
    *anciens, dernier = bruts
    for f in anciens:
        shutil.copy2(f, dossier / cfg["data"]["raw_dir"] / f.name)
    return dernier


def pipeline(dossier: Path, declencheur: str) -> None:
    print(f"\n$ python -m src.pipeline --declencheur {declencheur}   (dans {dossier})", flush=True)
    subprocess.run([sys.executable, "-m", "src.pipeline", "--declencheur", declencheur], cwd=dossier, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dossier", type=Path, default=Path(tempfile.gettempdir()) / "demo_phase_b")
    args = parser.parse_args()
    cfg = load_config()
    dossier = args.dossier.resolve()

    dernier = preparer(dossier, cfg)
    print(f"Dossier de démo : {dossier}\nLot retenu pour la Phase B : {dernier.name}")
    pipeline(dossier, "demo-v1")

    lot = dossier / cfg["data"]["incoming_dir"] / f"lot_{dernier.name}"
    shutil.copy2(dernier, lot)
    print(f"\nNouveau lot déposé : {lot.relative_to(dossier)}")
    pipeline(dossier, "demo-nouveau-lot")

    registry = json.loads((dossier / cfg["paths"]["registry"]).read_text(encoding="utf-8"))
    print("\nRegistre des versions :")
    for v in registry["versions"]:
        m = v["metriques_test"]
        print(f"  {v['version']} : données jusqu'au {v['periode'][1]}, RMSE test {m['rmse']:,.0f} €, "
              f"R² {m['r2']:.3f} — {v['decision']}".replace(",", " "))
    print(f"Version servie : {registry['current']}")
    print(f"\nPour voir le résultat dans l'app : streamlit run {dossier / 'streamlit_app.py'}")


if __name__ == "__main__":
    main()
