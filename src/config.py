"""Chargement de la configuration centrale (config.yaml)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def chemin(relatif: str) -> Path:
    """Chemin absolu d'un chemin de config.yaml (relatif à la racine du projet)."""
    return ROOT / relatif


def affiche(path: Path) -> str:
    """Chemin à afficher dans les logs : relatif à la racine du projet si possible."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)
