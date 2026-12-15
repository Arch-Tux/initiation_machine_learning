"""Chargement (en cache) des artefacts produits par le pipeline.

Les caches sont indexés par la date de modification des fichiers : après un run du pipeline,
l'app relit automatiquement le registre et sert la nouvelle version sans redémarrage.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import chemin, load_config
from src.predict import Estimateur

CFG = load_config()


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data(show_spinner=False)
def _json(path: str, mtime: float):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data(show_spinner=False)
def _parquet(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def _lire_json(p: Path):
    return _json(str(p), _mtime(p))


def registry() -> dict:
    return _lire_json(chemin(CFG["paths"]["registry"])) or {"current": None, "versions": []}


def dossier(version: str) -> Path:
    return chemin(CFG["paths"]["models_dir"]) / version


def metrics(version: str) -> dict:
    return _lire_json(dossier(version) / "metrics.json")


def predictions(version: str) -> pd.DataFrame:
    p = dossier(version) / "predictions_test.parquet"
    return _parquet(str(p), _mtime(p))


def qualite(version: str) -> dict | None:
    return _lire_json(chemin(CFG["paths"]["reports_dir"]) / f"quality_{version}.json")


def historique() -> list[dict]:
    return _lire_json(chemin(CFG["paths"]["pipeline_history"])) or []


def dernier_log() -> str:
    p = chemin(CFG["paths"]["pipeline_log"])
    return p.read_text(encoding="utf-8") if p.exists() else ""


def base() -> pd.DataFrame:
    p = chemin(CFG["data"]["processed_dir"]) / "base.parquet"
    return _parquet(str(p), _mtime(p))


@st.cache_resource(show_spinner="Chargement du modèle…")
def estimateur(version: str) -> Estimateur:
    return Estimateur(version, CFG)
