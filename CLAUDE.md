# CLAUDE.md : plan commun du projet

Ce fichier est lu automatiquement par Claude Code au début de chaque session.
Il contient **le plan que tout le groupe suit**. Il sert aussi de référence pour les membres
du groupe qui n'utilisent pas Claude.
**Si un choix change, on met à jour ce fichier dans la même branche que le changement.**

## Le projet

TP « Estimation immobilière » (énoncé : `Exercice_ML_Estimation_Immobiliere.pdf`).
**Ce qu'il reste à faire, en détail : [`docs/RESTE_A_FAIRE.md`](docs/RESTE_A_FAIRE.md).**

- **Phase A** : prédire le prix de vente d'un appartement à Limoges à partir des données DVF,
  puis servir le modèle dans une app Flask.
- **Phase B** : un nouveau lot de données déposé dans `data/incoming/` déclenche automatiquement
  (GitHub Actions) les étapes qualité → prétraitement → réentraînement → évaluation → modèle
  versionné → redéploiement, sans aucune étape manuelle.
  ⚠️ **Sujet modifié (15/12/2026)** : il n'y a **pas de lot v2** fourni. Le pipeline (partie 7) et le CI
  (partie 8) sont faits quand même (exigence clé de l'énoncé) : tout lot déposé dans `data/incoming/` est traité.

## Décisions déjà prises (ne pas les remettre en cause sans en parler au groupe)

| Sujet | Décision |
|---|---|
| Zone | **Limoges** uniquement (commune INSEE `87085`, département 87). Remplace Paris (choix du 15/12/2026). |
| Données | DVF géolocalisées de **janvier 2021 à juin 2026** : 2021 → 2025 depuis l'index par commune `geo-dvf/latest`, + **1er semestre 2026** extrait du fichier national de la livraison d'octobre 2026 (data.gouv.fr). Fichiers bruts versionnés dans `data/raw/`. + **IPC mensuel INSEE** (série 011814630, base 2025) versionné dans `data/reference/ipc_insee.csv`. |
| Environnement | Travail **en local** (venv Python 3.10). Pas de Colab. Les notebooks servent uniquement à l'EDA. `scipy` est épinglé en 1.14.1 (les wheels 1.15 ne se chargent pas sur macOS 27). XGBoost et LightGBM demandent OpenMP sur macOS : `brew install libomp` (sinon `export DYLD_FALLBACK_LIBRARY_PATH=$PWD/.venv/lib/python3.10/site-packages/sklearn/.dylibs`). |
| Code | Toute la logique est dans des scripts `src/*.py` lançables avec `python -m src.<module>` |
| Configuration | Tous les paramètres (seuils, chemins, hyperparamètres) sont dans `config.yaml`, jamais en dur dans le code |
| Biens | **Ventes d'appartements uniquement** (`nature_mutation == "Vente"`, `type_local == "Appartement"`) |
| Locaux commerciaux | Les ventes qui contiennent aussi un `Local industriel. commercial ou assimilé` sont **exclues** (valeur foncière gonflée par le commerce). Choix du 15/12/2026. |
| Préparation itération 2 | Les ventes sont **signalées, pas retirées** : `coherent` (≥ 1 pièce et 8 à 60 m² par pièce ; les incohérentes ne sont ni apprises ni prises comme référence), `coeur_marche` (prix au m² entre P5 et P95 du train), `vente_serie` (≥ 3 ventes le même jour dans la même voie). Le test garde ses 606 ventes. Choix du 16/12/2026. |
| Prix de référence | Prix au m² médian **par section cadastrale** (`id_parcelle[:10]`), calculé sur le train uniquement (recalculé sur toutes les ventes pour le modèle servi réentraîné), repli sur la médiane globale sous `ref_min_sales` (10) ventes. Choix du 15/12/2026. |
| Features | surface, pièces, **nombre de dépendances** (cave, parking : leur prix est inclus dans la vente), lat/lon, année, mois, code postal, prix de référence de la section ; depuis l'itération 2, **prix au m² médian des 10 ventes voisines** et leur distance moyenne (la vente elle-même exclue ; tables recalculées sur la seule partie d'entraînement de chaque découpage) pour les modèles à arbres (liste dans `config.yaml`) |
| Modèles | **Un seul type de bien** (Appartement). Itération 2 : baseline LinearRegression (surface et prix de référence en log, relation log-log de l'EDA), arbre de décision, RandomForest, XGBoost, LightGBM et la moyenne RF + XGBoost + LightGBM (`src/modeles.py`). Les arbres apprennent le prix au m² (en log), multiplié ensuite par la surface. Grilles d'hyperparamètres et filtre d'entraînement (P1–P99 ou P5–P95) dans `config.yaml`. Métriques : **erreur médiane** (principale, sur toutes les ventes et sur le cœur de marché), RMSE, MAE, R², MAPE, part à ±20 %, IC bootstrap |
| Modèle servi | Celui qui a la meilleure **erreur médiane sur le cœur de marché de la validation** (`model.selection: validation`, choix du 16/12/2026 ; avant : meilleur RMSE en validation croisée) ; le test ne sert qu'à l'évaluation finale et à la porte de déploiement. Une fois évalué, il est **réentraîné sur toutes les ventes** (train + test, `model.refit_all: true`) pour connaître le 1er semestre 2026 (choix du 15/12/2026). Les métriques restent celles du modèle entraîné sans le test. |
| Projection dans le temps | Estimations possibles **jusqu'au 31/12/2026** (`projection.date_max`). Au-delà de la dernière vente vue par le modèle : année et mois figés au dernier mois connu, prix **actualisé avec l'IPC INSEE** (prolongé au rythme des 12 derniers mois après le dernier mois publié). Appliqué en CV, sur le test, dans la porte de déploiement et dans l'app (`src/features.projeter`). Choix du 15/12/2026. |
| Cible | `valeur_fonciere`, apprise en log (`log_target: true`) |
| Split | **Chronologique** : les 6 derniers mois (1er semestre 2026) forment le jeu de test ; depuis l'itération 2, les 6 derniers mois du train (2e semestre 2025, `split.validation_months`) servent de **validation** pour régler les modèles et choisir le modèle servi |
| Déclencheur Phase B | **GitHub Actions** sur un push dans `data/incoming/**` (+ lancement manuel) |
| Règle de déploiement | Le nouveau modèle n'est déployé que si son RMSE n'est pas pire de plus de 5 % que celui du modèle en prod, comparés sur les ventes du test que le modèle en prod n'a pas vues (repli sur son RMSE de test enregistré s'il y en a moins de 100) |
| Application | **Streamlit** (choix du 15/12/2026, remplace Flask ; l'énoncé accepte « Flask ou équivalent ») : tableau de bord de l'entraînement, estimation, pipeline et versions. L'ancienne app Flask reste sur la branche `feature/flask-app`. |
| Langue | Code, commentaires, commits et rapport en **français** |

## Règles Git (importantes)

1. **Une branche par partie** : `feature/<partie>` créée depuis un `main` à jour.
   On ne commite jamais directement sur `main`.
2. On **pousse chaque branche** sur GitHub et **on ne la supprime jamais** (traçabilité).
3. Fusion dans `main` avec `git merge --no-ff feature/<partie>` (ou une PR), pour que chaque partie
   apparaisse comme un commit de fusion dans l'historique.
4. **Aucune mention de Claude** dans les commits ni dans les PR (pas de `Co-Authored-By: Claude`).
   C'est configuré pour tout le monde dans `.claude/settings.json`. Ne pas modifier cette config.
5. Les fichiers bruts de Limoges `data/raw/dvf_<année>_87085.csv` **sont versionnés** (≈ 6 Mo), pour que
   tout le groupe ait les mêmes données. Ne pas y versionner d'autres fichiers, ni `.venv/`.
6. Avant de commencer une partie : `git checkout main && git pull`, puis créer la branche.

## Plan et avancement

Mettre à jour la colonne **Statut** à la fin de chaque partie (dans la branche de la partie).

| # | Branche | Contenu | Statut |
|---|---|---|---|
| 1 | `feature/setup` | requirements.txt, config.yaml, .gitignore, arborescence, README | ✅ fusionnée |
| 2 | `feature/data-download` | `src/config.py`, `src/download.py` | ✅ fusionnée |
| 2b | `feature/team-guide` | ce fichier + `.claude/settings.json` | ✅ fusionnée |
| 2c | `feature/zone-limoges` | Changement de zone Paris → Limoges, appartements uniquement | ✅ fusionnée |
| 2d | `feature/raw-data` | Données brutes de Limoges versionnées dans `data/raw/` | ✅ fusionnée |
| 2e | `feature/data-2026` | Ajout du 1er semestre 2026, EDA mise à jour | ✅ fusionnée |
| 2f | `feature/reste-a-faire` | `docs/RESTE_A_FAIRE.md` (liste des tâches restantes) | ✅ terminée |
| 3 | `feature/eda` | `notebooks/01_eda.ipynb`, figures `reports/figures/eda_*.png` | ✅ fusionnée |
| 4 | `feature/preprocessing` | `src/quality.py`, `src/preprocess.py`, `src/features.py`, `data/processed/base.parquet` | ✅ terminée |
| 5 | `feat-finish-project` | `src/train.py`, `src/evaluate.py`, `src/package.py`, `models/v1/` | ✅ terminée |
| 6 | `feat-finish-project` | App **Streamlit** (`streamlit_app.py`, `app/`, `src/predict.py`) + tests (`tests/`) — remplace l'app Flask | ✅ terminée |
| 7 | `feat-finish-project` | `src/pipeline.py` (orchestrateur) | ✅ terminée |
| 8 | `feat-finish-project` | `.github/workflows/pipeline.yml` + démo `src/demo_phase_b.py` | ✅ terminée (s'exécute sur GitHub après fusion dans `main`) |
| ~~9~~ | ~~`feature/data-v2`~~ | ~~Lot v2~~ : **supprimée** (sujet modifié, pas de lot v2) | ❌ |
| 10 | `feat-finish-project` | Rapport final [`docs/RAPPORT.md`](docs/RAPPORT.md) + captures `reports/figures/app_*.png` | ✅ terminée (à relire par le groupe) |
| 11 | `feature/projection-2026` | Modèle servi réentraîné avec le 1er semestre 2026 (`models/v2`), estimations jusqu'au 31/12/2026 actualisées par l'IPC INSEE, porte de déploiement sur les ventes jamais vues, rapport § 5.6 | ✅ fusionnée (PR #8) |
| 12 | `feature/presentation` | Présentation [`docs/presentation_bilan_v2.pptx`](docs/presentation_bilan_v2.pptx) : bilan v2, comparatif de 13 modèles (Lasso, Ridge, gradient boosting…), diagnostic de l'erreur médiane et pistes pour la prochaine itération | ✅ terminée (à relire par le groupe) |
| 13 | `feature/iteration-2` | Itération 2 : préparation des données (cohérence, cœur de marché, ventes en série, prix des 10 voisines), validation, arbre / RF / XGBoost / LightGBM / moyenne réglés sur l'erreur médiane du cœur de marché, `models/v3` (LightGBM, 14,1 % sur le cœur, 15,5 % sur toutes les ventes), app et tests, [rapport ML](docs/rapport_ml_iteration2.docx) et [propositions pour l'itération 3](docs/propositions_iteration3.docx) (TDD) | ✅ terminée (à relire par le groupe) |


## Détail des parties restantes

### 3. EDA (`notebooks/01_eda.ipynb`)
- Charger les 5 fichiers `data/raw/dvf_<année>_87085.csv`.
- Décrire le jeu : nombre de lignes et de colonnes, types, taux de valeurs manquantes par colonne.
- Distributions du prix et des surfaces des appartements, prix au m² par zone (code postal, section
  cadastrale), carte lat/lon.
- Repérer le problème des **mutations multi-lignes** : une vente = plusieurs lignes qui partagent le
  même `id_mutation` (appartement + cave + parking), et `valeur_fonciere` est répétée sur chacune.
- Finir par une synthèse qualité qui justifie les règles de nettoyage de la partie 4.

### 4. Prétraitement (`src/quality.py`, `src/preprocess.py`)
- Filtres : `nature_mutation == "Vente"`, `type_local == "Appartement"`.
- Mutations : grouper par `id_mutation` et **ne garder que les ventes d'un seul logement**.
- Retirer les prix ou surfaces manquants ou nuls, appliquer les bornes de `config.yaml`, puis retirer
  les outliers de prix au m² (percentiles 1 % – 99 %).
- Features : surface, nombre de pièces, code postal, lat/lon, année et mois,
  **prix au m² de référence par code postal calculé sur le jeu d'entraînement uniquement**
  (sinon il y a une fuite de données).
- `quality.py` : vérifie le schéma, les manquants et les outliers, écrit `reports/quality_<version>.json`,
  et **sort avec une erreur** si le schéma n'est pas bon (c'est la porte de qualité du CI).
- Sortie : `data/processed/base.parquet` (**versionné**, pour que le CI puisse réentraîner sans
  re-télécharger).
- L'actualisation INSEE est optionnelle et repoussée (à mentionner dans le rapport). → Remplacée en partie 11 par
  la projection par l'IPC au-delà de la dernière vente connue.

### 5. Modélisation (`src/train.py`, `src/evaluate.py`, `src/package.py`)
- LinearRegression (baseline) et RandomForest (paramètres dans `config.yaml`), sur les appartements.
- Sauvegarde avec `joblib` (compressé), en gardant chaque fichier bien sous 100 Mo (limite de GitHub).
- `models/v<N>/` contient les modèles, les objets de prétraitement et `metrics.json`.
- `models/registry.json` contient la liste des versions et `"current"` (la version servie par l'app).
- Limoges a beaucoup moins de ventes que Paris : documenter la taille du jeu et son effet sur les métriques.

### 6. App Streamlit (`streamlit_app.py`, `app/`)
- Page « Entraînement du modèle » : récapitulatif, indicateurs de test vs baseline, validation croisée, prédit vs réel,
  erreurs par segment et carte, importance des variables, nettoyage et contrôles qualité, paramètres.
- Page « Estimer un appartement » : formulaire (surface, pièces, dépendances, rue ou GPS, date) → prix, fourchette,
  second avis de la baseline, courbe prix / surface, ventes comparables.
- Page « Pipeline et versions » : registre, dépôt d'un lot, bouton « Relancer le pipeline », historique des runs.
- L'app charge la version `current` de `models/registry.json` (`src/predict.py`) ; elle suit les nouvelles versions sans redémarrage.
- Lancement : `streamlit run streamlit_app.py` (depuis la racine du projet).

### 7–8. Pipeline automatisé
- `python -m src.pipeline` enchaîne ingestion → qualité → prétraitement → entraînement → évaluation
  → packaging → archivage du lot. Historique dans `reports/pipeline_runs.json`.
- Workflow GitHub Actions (`.github/workflows/pipeline.yml`), déclenché par un push sur `main` dans
  `data/incoming/**` ou à la main (« Run workflow », option « réentraîner même sans nouveau lot ») :
  1. récupérer le dépôt, installer Python et les dépendances ;
  2. lancer le pipeline ;
  3. appliquer la porte de qualité et la porte de déploiement ;
  4. créer `models/v<N+1>`, déplacer le lot traité vers `data/archive/` ;
  5. faire un commit automatique (bot) ;
  6. publier les rapports comme artefacts du workflow.
- **Pas de lot v2** (sujet modifié) : les données les plus récentes (1er semestre 2026) font partie du jeu
  de départ. `python -m src.demo_phase_b` rejoue la Phase B avec de vraies données dans un dossier à part :
  v1 sans 2026, puis le fichier 2026 arrive comme un nouveau lot → v2 servie automatiquement.

## Commandes utiles

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.download              # données brutes Limoges → data/raw/ (déjà dans le dépôt : inutile après un git pull)
python -m src.download --ipc        # met à jour l'IPC INSEE (data/reference/ipc_insee.csv), puis pipeline --force
python -m src.preprocess --version v1   # nettoyage + split + features → data/processed/base.parquet, reports/preprocess_v1.json
python -m src.quality --version v1      # porte de qualité → reports/quality_v1.json (code de sortie 1 si KO)
python -m src.train                     # 6 modèles réglés sur la validation, CV temporelle → models/staging/ (≈ 4 min)
python -m src.evaluate                  # métriques de test, importances, porte de déploiement → models/staging/metrics.json
python -m src.package                   # models/staging → models/v<N>/ + models/registry.json
python -m src.figures_iteration2        # figures du rapport ML de l'itération 2 → reports/figures/it2_*.png
python -m src.pipeline                  # pipeline complet si un lot est dans data/incoming/ (--force : réentraîner quand même)
python -m src.demo_phase_b              # démo Phase B dans un dossier temporaire (le dépôt n'est pas modifié)
python -m pytest -q                     # tests
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb   # ré-exécuter l'EDA (régénère reports/figures/)
streamlit run streamlit_app.py      # lancer l'app (http://localhost:8501)
python -m src.predict --surface 60 --pieces 3 --voie "BD GAMBETTA" --date 2026-11-15   # estimation en ligne de commande (jusqu'au 31/12/2026)
```
(compléter cette liste au fur et à mesure : preprocess, pipeline, app, tests…)

## Consignes pour Claude

- Lire ce fichier et l'état de `git log` / `git branch -a` avant de proposer quoi que ce soit.
- Respecter le plan et les décisions ci-dessus. Si quelque chose semble devoir changer, le proposer
  à l'utilisateur au lieu de l'appliquer directement.
- Travailler uniquement sur la branche de la partie en cours, pousser la branche, puis s'arrêter pour
  que l'utilisateur relise et fusionne.
- Ne jamais ajouter d'attribution à Claude dans un commit ou une PR.
- Mettre à jour le tableau « Plan et avancement » et les « Commandes utiles » à la fin de chaque partie.
