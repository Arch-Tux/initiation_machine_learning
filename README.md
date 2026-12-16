# Estimation immobilière — Limoges (DVF)

Projet de machine learning de bout en bout : prédiction du prix de vente d'un
appartement à Limoges (Haute-Vienne, commune 87085) à partir des données DVF, avec un pipeline automatisé
**nouvelles données → réentraînement → redéploiement** déclenché par GitHub Actions, et une application
**Streamlit** qui montre les indicateurs de l'entraînement, estime un prix et pilote le pipeline.

- Énoncé : `Exercice_ML_Estimation_Immobiliere.pdf`
- **Rapport** : [`docs/RAPPORT.md`](docs/RAPPORT.md)
- Ce qu'il reste à faire : [`docs/RESTE_A_FAIRE.md`](docs/RESTE_A_FAIRE.md). Plan commun et règles Git : [`CLAUDE.md`](CLAUDE.md).

## Résultats (modèle servi : v3, itération 2, LightGBM)

Erreur médiane (indicateur principal) sur le test du 1er semestre 2026, jamais utilisé pour régler ni choisir :

| Modèle | Validation, cœur de marché | Test, cœur de marché (551) | Test, toutes les ventes (606) | RMSE test | R² test |
|---|---:|---:|---:|---:|---:|
| Régression linéaire (baseline) | 14,3 % | 15,3 % | 16,7 % | 28 274 € | 0,70 |
| Arbre de décision | 12,9 % | 14,1 % | 15,9 % | 28 705 € | 0,69 |
| Random Forest | 12,5 % | 13,8 % | 15,1 % | 27 369 € | 0,72 |
| XGBoost | 12,7 % | 14,7 % | 15,7 % | 27 071 € | 0,73 |
| **LightGBM (servi)** | **12,4 %** | **14,1 %** | **15,5 %** | **26 582 €** | **0,74** |
| Moyenne RF + XGBoost + LightGBM | 12,7 % | 14,3 % | 15,5 % | 26 767 € | 0,73 |

Cœur de marché : ventes dont le prix au m² est entre P5 et P95 du train (865 – 2 477 €/m²). Le modèle servi est
celui qui a la meilleure erreur médiane sur le cœur de marché de la **validation** (2e semestre 2025) ; son gain face
à la baseline est significatif sur le test (IC 95 % bootstrap). Point de départ : la régression linéaire de
l'itération 1 (v2) faisait 15,6 % sur le cœur de marché et 16,7 % sur toutes les ventes ; la baseline ci-dessus est la
même régression réentraînée sur les données préparées de l'itération 2. Le modèle servi est ensuite réentraîné sur toutes
les ventes (jusqu'au 30/06/2026) et estime jusqu'au 31/12/2026, avec une actualisation par l'IPC INSEE.
Détails : [rapport ML de l'itération 2](docs/rapport_ml_iteration2.docx), [rapport de l'itération 1](docs/RAPPORT.md),
[propositions pour l'itération 3](docs/propositions_iteration3.docx).

## Structure

```
config.yaml          configuration centrale (zone, filtres, seuils, features, modèles, chemins)
src/                 scripts : download, preprocess, features, quality, modeles, train, evaluate, package,
                     pipeline (orchestrateur), predict (estimation), demo_phase_b (démo Phase B),
                     figures_iteration2 (figures du rapport ML)
streamlit_app.py     point d'entrée de l'application
app/                 pages Streamlit (entraînement, estimation, pipeline), graphiques, chargement des données
notebooks/           analyse exploratoire (EDA)
docs/                rapports (itération 1 en Markdown, itération 2 en Word), stratégie, propositions, reste à faire
tests/               tests (pytest + streamlit.testing)
data/raw/            DVF brutes de Limoges (versionnées)
data/processed/      jeu nettoyé (base.parquet, versionné pour le CI)
data/reference/      IPC mensuel de l'INSEE (projection des estimations dans le temps, versionné)
data/incoming/       nouveaux lots de données → déclenchent le pipeline
data/archive/        lots déjà traités
models/              modèles versionnés (v1, v2, …) + registry.json (version servie)
reports/             rapports qualité, historique des runs, figures
.github/workflows/   workflow CI du pipeline automatisé
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10. `scipy` est épinglé en 1.14.1 (les wheels 1.15 ne se chargent pas sur macOS 27).
Sur macOS, XGBoost et LightGBM ont besoin d'OpenMP : `brew install libomp` (à défaut, lancer Python avec
`DYLD_FALLBACK_LIBRARY_PATH=.venv/lib/python3.10/site-packages/sklearn/.dylibs`). Inutile sous Linux et dans le CI.

## Données

```bash
# Les fichiers bruts de Limoges sont déjà versionnés dans data/raw/ (mêmes données pour tout le groupe).
# Pour les re-télécharger depuis data.gouv.fr :
python -m src.download          # DVF géolocalisées Limoges (87085) → data/raw/ + IPC INSEE → data/reference/
python -m src.download --force  # re-télécharger
python -m src.download --ipc    # mettre seulement l'IPC à jour (publié vers le 15 de chaque mois)
```

Source : [DVF géolocalisées](https://files.data.gouv.fr/geo-dvf/latest/csv/) (data.gouv.fr), janvier 2021 → juin 2026.

## Application Streamlit

```bash
streamlit run streamlit_app.py      # http://localhost:8501, depuis la racine du projet
```

| Page | Contenu |
|---|---|
| **Entraînement du modèle** | récapitulatif de l'entraînement, indicateurs de test vs baseline (toutes les ventes et cœur de marché), tableau des 6 modèles, validation croisée, prédit vs réel, erreurs par segment et carte, importance des variables, nettoyage et contrôles qualité, paramètres, réglage sur la validation |
| **Estimer un appartement** | surface, pièces, dépendances, rue ou GPS, date → prix, fourchette, prix au m² de la section et des 10 ventes voisines, second avis de la baseline (et des autres modèles), courbe prix / surface, ventes comparables |
| **Pipeline et versions** | registre des versions, dépôt d'un lot, bouton « Relancer le pipeline », historique des runs |

L'app sert la version `current` de `models/registry.json` et suit une nouvelle version sans redémarrage.
Estimation en ligne de commande : `python -m src.predict --surface 60 --pieces 3 --voie "BD GAMBETTA"`.

![Récapitulatif de l'entraînement](reports/figures/app_entrainement_recap.png)

## Pipeline (Phase B)

```bash
python -m src.pipeline              # traite les lots de data/incoming/ (rien à faire s'il n'y en a pas)
python -m src.pipeline --force      # réentraîner même sans nouveau lot
python -m src.demo_phase_b          # démo avec de vraies données, dans un dossier temporaire
```

Étapes : qualité des données brutes → prétraitement → qualité du jeu nettoyé → entraînement → évaluation et
**porte de déploiement** (RMSE pas pire de plus de 5 % que le modèle en prod, sur les ventes du test qu'il n'a
pas vues) → réentraînement du modèle servi sur toutes les ventes → `models/v<N>/` et `registry.json` → archivage
du lot.

Estimations datées possibles jusqu'au **31/12/2026** : au-delà de la dernière vente connue (30/06/2026), le prix est
actualisé avec l'inflation (IPC INSEE, `data/reference/ipc_insee.csv`, mise à jour : `python -m src.download --ipc`).
Détails : [rapport § 5.6](docs/RAPPORT.md#56-estimer-dans-le-temps-jusquau-31122026).

Sur GitHub, `.github/workflows/pipeline.yml` lance ce pipeline à chaque push dans `data/incoming/` sur `main`
(ou à la main depuis l'onglet *Actions*), puis commite la nouvelle version. Il faut autoriser l'écriture des
workflows : *Settings → Actions → General → Workflow permissions → Read and write permissions*.

Étape par étape :

```bash
python -m src.preprocess --version v1   # nettoyage + split + features → data/processed/base.parquet
python -m src.quality --version v1      # porte de qualité → reports/quality_v1.json (code de sortie 1 si KO)
python -m src.train                     # réglage sur la validation, CV temporelle, 5 modèles + moyenne → models/staging/
python -m src.evaluate                  # métriques de test, importances, porte de déploiement
python -m src.package                   # models/staging → models/v<N>/ + models/registry.json
python -m src.figures_iteration2        # figures du rapport ML → reports/figures/it2_*.png
```

## Tests

```bash
python -m pytest -q
```
