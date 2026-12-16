"""Figures du rapport ML de l'itération 2 (docs/rapport_ml_iteration2.docx), à partir d'une version du modèle.

Produit dans reports/figures/ :
- it2_validation_test.png : erreur médiane sur le cœur de marché, validation puis test, pour chaque modèle ;
- it2_segments_surface.png : erreur médiane par taille de logement (test), modèle servi et baseline ;
- it2_importances.png : importance des variables par permutation (test), modèle servi ;
- it2_validation_croisee.png : erreur médiane (cœur) par pli de la validation croisée, modèle servi et baseline.
Couleurs : celles de l'app (app/graphiques.py), validées face à l'orange de la baseline.

Lancement : python -m src.figures_iteration2 [--version v3]
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import chemin, load_config  # noqa: E402
from src.modeles import BASELINE, NOMS  # noqa: E402
from src.package import load_registry  # noqa: E402

COULEURS = {"random_forest": "#257de0", "linear_regression": "#f47230", "moyenne": "#00b894",
            "xgboost": "#6a4ce2", "lightgbm": "#b8336a", "decision_tree": "#006c10"}
BLEU_CLAIR, BLEU_FONCE = "#84b9f3", "#1b64be"
TXT, TXT2, GRILLE, NEUTRE = "#191919", "#666666", "#e7e7e7", "#9c9c9c"
VARIABLES = {
    "surface_reelle_bati": "Surface", "nombre_pieces_principales": "Pièces", "nb_dependances": "Dépendances",
    "latitude": "Latitude", "longitude": "Longitude", "annee": "Année", "mois": "Mois",
    "prix_m2_ref_section": "Prix au m² de la section", "code_postal": "Code postal",
    "pm2_voisins": "Prix au m² des 10 voisins", "dist_voisins": "Distance aux voisins",
}
COURT = {"linear_regression": "Régression linéaire", "moyenne": "Moyenne RF + XGB + LGBM"}


def style() -> None:
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": TXT2,
        "xtick.color": TXT2, "ytick.color": TXT2, "axes.titlecolor": TXT, "axes.titlesize": 9,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "figure.dpi": 200, "savefig.dpi": 220, "legend.frameon": False,
    })


VIRGULE = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))   # graduations à la française


def pct(x: float, d: int = 1) -> str:
    return f"{x:.{d}f} %".replace(".", ",")


def nom(n: str) -> str:
    return COURT.get(n, NOMS.get(n, n))


def validation_test(m: dict, objectif: float, sortie) -> None:
    val = m["entrainement"]["validation"]["resultats"]
    tc = m["test_coeur"]
    modeles = sorted(tc, key=lambda n: -tc[n]["mdape"])
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    for i, n in enumerate(modeles):
        v, t = val[n]["mdape_coeur"], tc[n]["mdape"]
        ax.plot([v, t], [i, i], color="#c2c2c2", lw=2, zorder=1)
        ax.scatter([v], [i], s=46, color=BLEU_CLAIR, edgecolor="white", lw=1.5, zorder=2,
                   label="Validation (2e semestre 2025)" if i == 0 else None)
        ax.scatter([t], [i], s=46, color=BLEU_FONCE, edgecolor="white", lw=1.5, zorder=3,
                   label="Test (1er semestre 2026)" if i == 0 else None)
        ax.text(t + 0.08, i, pct(t), va="center", ha="left", fontsize=7.5, color=TXT)
    ax.axvline(objectif, color=TXT2, ls=(0, (4, 3)), lw=1)
    ax.text(objectif, len(modeles) - 0.35, f" objectif : moins de {pct(objectif, 0)}", fontsize=7, color=TXT2,
            ha="left", va="bottom")
    ax.set_yticks(range(len(modeles)))
    ax.set_yticklabels([nom(n) + (" (servi)" if n == m["modele_servi"] else "") for n in modeles])
    for lab, n in zip(ax.get_yticklabels(), modeles):
        lab.set_fontweight("bold" if n == m["modele_servi"] else "normal")
        lab.set_color(TXT)
    ax.set_xlabel("Erreur médiane sur le cœur de marché (%)")
    ax.xaxis.set_major_formatter(VIRGULE)
    ax.xaxis.grid(True, color=GRILLE, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(min(v["mdape_coeur"] for v in val.values()) - 0.6, max(t["mdape"] for t in tc.values()) + 0.9)
    ax.set_ylim(-0.6, len(modeles) - 0.1)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(sortie)
    plt.close(fig)


def segments_surface(pred: pd.DataFrame, servi: str, sortie) -> dict:
    bornes = [0, 30, 50, 70, 90, np.inf]
    etiquettes = ["≤ 30 m²", "30 – 50 m²", "50 – 70 m²", "70 – 90 m²", "> 90 m²"]
    seg = pd.cut(pred["surface_reelle_bati"], bornes, labels=etiquettes, right=True)
    lignes = {}
    for n in (servi, BASELINE):
        e = (pred[f"pred_{n}"] / pred["valeur_fonciere"] - 1).abs() * 100
        lignes[n] = e.groupby(seg, observed=True).median()
    effectifs = seg.value_counts().reindex(etiquettes)
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    x = np.arange(len(etiquettes))
    largeur = 0.36
    for k, n in enumerate((servi, BASELINE)):
        valeurs = lignes[n].reindex(etiquettes).to_numpy()
        barres = ax.bar(x + (k - 0.5) * (largeur + 0.02), valeurs, largeur, color=COULEURS.get(n, NEUTRE),
                        label=nom(n) + (" (servi)" if n == servi else " (baseline)"))
        for b, v in zip(barres, valeurs):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, pct(v, 1), ha="center", va="bottom", fontsize=6.5,
                    color=TXT)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{e}\n{effectifs[e]} ventes" for e in etiquettes])
    ax.set_ylabel("Erreur médiane (%)")
    ax.yaxis.grid(True, color=GRILLE, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(sortie)
    plt.close(fig)
    return {n: {e: float(v) for e, v in lignes[n].items()} for n in lignes} | {"effectifs": effectifs.to_dict()}


def importances(m: dict, servi: str, sortie) -> None:
    perm = m["importances"]["permutation"][servi]
    noms = list(perm)[::-1]
    valeurs = [max(perm[v]["moyenne"], 0) for v in noms]
    erreurs = [perm[v]["ecart_type"] for v in noms]
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ax.barh(range(len(noms)), valeurs, xerr=erreurs, color=COULEURS.get(servi, NEUTRE), height=0.62,
            error_kw={"ecolor": TXT2, "elinewidth": 0.8, "capsize": 0})
    ax.set_yticks(range(len(noms)))
    ax.set_yticklabels([VARIABLES.get(v, v) for v in noms], fontsize=7)
    ax.set_xlabel("Hausse du RMSE (log) si la variable est mélangée", fontsize=6.5)
    ax.xaxis.set_major_formatter(VIRGULE)
    ax.xaxis.grid(True, color=GRILLE, lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(sortie)
    plt.close(fig)


def validation_croisee(m: dict, servi: str, sortie) -> None:
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for n in (servi, BASELINE):
        plis = m["entrainement"]["modeles"][n]["validation_croisee"]["plis"]
        x = [p["pli"] for p in plis]
        y = [p["mdape_coeur"] for p in plis]
        ax.plot(x, y, color=COULEURS.get(n, NEUTRE), lw=2, marker="o", ms=5, mec="white", mew=1.2,
                label=nom(n) + (" (servi)" if n == servi else ""))
    plis = m["entrainement"]["modeles"][servi]["validation_croisee"]["plis"]
    ax.set_xticks([p["pli"] for p in plis])
    ax.set_xticklabels([pd.Timestamp(p["debut_validation"]).strftime("%m/%y") for p in plis], fontsize=7)
    ax.set_xlabel("Début de la période de validation du pli", fontsize=7)
    ax.set_ylabel("Erreur médiane, cœur (%)", fontsize=7)
    ax.yaxis.grid(True, color=GRILLE, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(sortie)
    plt.close(fig)


def run(cfg: dict, version: str | None = None, objectif: float = 14.0) -> dict:
    version = version or load_registry(cfg)["current"]
    dossier = chemin(cfg["paths"]["models_dir"]) / version
    m = json.loads((dossier / "metrics.json").read_text(encoding="utf-8"))
    pred = pd.read_parquet(dossier / "predictions_test.parquet")
    servi = m["modele_servi"]
    out = chemin(cfg["paths"]["reports_dir"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    style()
    validation_test(m, objectif, out / "it2_validation_test.png")
    segs = segments_surface(pred, servi, out / "it2_segments_surface.png")
    importances(m, servi, out / "it2_importances.png")
    validation_croisee(m, servi, out / "it2_validation_croisee.png")
    print(f"Figures de {version} écrites dans {out}")
    return {"version": version, "segments_surface": segs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", help="version du modèle (par défaut : la version servie)")
    args = parser.parse_args()
    run(load_config(), args.version)


if __name__ == "__main__":
    main()
