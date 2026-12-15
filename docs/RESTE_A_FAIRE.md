# Reste à faire — Estimation immobilière Limoges

> État au **15/12/2026**. Ce document liste ce qu'il reste à faire, dans l'ordre, pour tout le groupe.
> Le plan de référence et les règles Git sont dans [`CLAUDE.md`](../CLAUDE.md).
> Cochez les cases (`[x]`) et remplissez la colonne *Responsable* au fur et à mesure, dans la branche de la partie.

## 1. Où on en est

| # | Partie | Statut |
|---|---|---|
| 1 | Setup (structure, `config.yaml`, `requirements.txt`) | ✅ fait |
| 2 → 2e | Données : Limoges (commune 87085), appartements, janvier 2021 → juin 2026, fichiers versionnés dans `data/raw/` | ✅ fait |
| 3 | EDA (`notebooks/01_eda.ipynb` + figures `reports/figures/eda_*.png`) | ✅ fait |
| 4 | Prétraitement + qualité : 7 367 ventes (6 761 train, 606 test) | ✅ fait |
| 5 | Modélisation : `models/v1/` (Random Forest servi, RMSE test ≈ 30 000 €, MAPE ≈ 21 %) | ✅ fait |
| 6 | App **Streamlit** (remplace Flask) : tableau de bord d'entraînement, estimation, pipeline | ✅ fait |
| 7–8 | Pipeline automatique (`src/pipeline.py`) + CI GitHub Actions (`.github/workflows/pipeline.yml`) | ✅ fait |
| 10 | Rapport [`docs/RAPPORT.md`](RAPPORT.md) + captures de l'app | ✅ fait (à relire) |

Chiffres clés de l'EDA (utiles pour la suite) :
- ≈ **7 470 ventes d'appartements** après nettoyage, dont ≈ **630** dans les 6 derniers mois (jeu de test ≈ 1er semestre 2026) ;
- prix médian ≈ **80 000 €**, ≈ **1 565 €/m²** ;
- la surface est la variable la plus explicative (corrélation log-log ≈ 0,80 après nettoyage).

## 2. Vue d'ensemble

| Ordre | # | Partie | Branche | Dépend de | Responsable |
|---|---|---|---|---|---|
| 0 | — | Décisions (section 3) | — | — | groupe |
| 1 | 4 | Prétraitement + qualité | `feature/preprocessing` | décisions | |
| 2 | 5 | Modélisation | `feature/modeling` | 4 | |
| 2 bis | 6a | App : adapter l'UI à Limoges / appartements | `feature/flask-app` | rien (peut commencer tout de suite) | |
| 3 | 6b | App : brancher le modèle + tests | `feature/flask-app` | 5 | |
| 4 | 7–8 | Pipeline automatique + CI | `feature/pipeline`, `feature/ci-workflow` | 5, **à confirmer** | |
| 5 | 10 | Rapport | `feature/report` | tout le reste | |

```
décisions ──► 4. prétraitement ──► 5. modèles ──► 6b. app branchée ──► (7–8 si gardées) ──► 10. rapport
                                                     ▲
                       6a. UI Limoges (en parallèle) ┘
```

## 3. Décisions à prendre avant de continuer

À trancher en groupe, puis à reporter dans le tableau « Décisions » de `CLAUDE.md`.

- [x] **Exclure les ventes qui contiennent un local commercial** → **oui** (15/12/2026) (`Local industriel. commercial ou assimilé`).
  La valeur foncière couvre alors l'appartement **et** le commerce : prix au m² absurde (jusqu'à 70 000 €/m²).
  44 de ces ventes passent tous les autres filtres. **Recommandé : oui.**
- [x] **Prix au m² de référence par section cadastrale** plutôt que par code postal → **section cadastrale** (15/12/2026).
  Limoges n'a que 3 codes postaux (dont 87280 presque vide). La section cadastrale (`id_parcelle[:10]`)
  donne des médianes de **860 à 2 280 €/m²** (sections avec au moins 30 ventes).
  **Recommandé : section cadastrale**, avec repli sur la médiane globale pour les sections trop petites.
- [x] **Parties 7–8 (pipeline automatique + CI GitHub Actions)** : le sujet a été modifié (pas de lot v2).
  Les garde-t-on ? → **oui** (15/12/2026) : c'est l'exigence clé de l'énoncé ; tout lot déposé dans `data/incoming/` est traité.
- [x] *(Optionnel)* **Actualiser les prix avec l'indice Notaires-INSEE** → **non**, mentionné comme limite dans le rapport (recommandé par l'énoncé, § 4.2).
  Sinon, le mentionner comme limite dans le rapport.
  → Complété le 15/12/2026 (partie 11) : **projection par l'IPC INSEE** au-delà de la dernière vente connue,
  estimations jusqu'au 31/12/2026, modèle servi réentraîné avec le 1er semestre 2026 (rapport § 5.6).

## 4. Détail des tâches

### Partie 4 — Prétraitement (`feature/preprocessing`)

Fichiers : `src/preprocess.py`, `src/quality.py`, `data/processed/base.parquet`, `reports/quality_v1.json`.
Toutes les valeurs (seuils, chemins) viennent de `config.yaml` via `src/config.py` (`load_config()`), jamais en dur.

`src/preprocess.py` (`python -m src.preprocess`) :
- [x] Charger tous les fichiers `data/raw/dvf_*_87085.csv` (codes lus en texte : `code_postal`, `id_parcelle`…).
- [x] Filtrer `nature_mutation == "Vente"`.
- [x] Mutations multi-lignes : grouper par `id_mutation`, garder les mutations qui contiennent **exactement un logement
      (Maison ou Appartement), et que ce soit un appartement** ; ne garder que la ligne de cet appartement.
- [x] (selon décision) retirer les mutations qui contiennent un local commercial.
- [x] Retirer prix ou surface manquants ou ≤ 0, appliquer les bornes de `config.yaml`
      (`min_price`, `min_surface`, `max_surface`), puis le prix au m² hors P1–P99.
- [x] Features : `surface_reelle_bati`, `nombre_pieces_principales`, `latitude`, `longitude`, `annee`, `mois`,
      `code_postal`, prix au m² de référence par zone (section cadastrale ou code postal, selon décision).
      Ne **pas** utiliser `surface_terrain` (vide à 99 % pour les appartements).
- [x] Split **chronologique** : les `test_months` (6) derniers mois = test.
- [x] Le prix de référence par zone est calculé **sur le train uniquement** (sinon fuite de données),
      puis appliqué au test ; repli sur la médiane globale si la zone est inconnue ou trop petite.
- [x] Écrire `data/processed/base.parquet` (avec une colonne qui indique train / test) et le **versionner**.

`src/quality.py` (`python -m src.quality`) :
- [x] Vérifier le schéma (colonnes obligatoires et types), les taux de manquants, la part d'outliers.
- [x] Écrire `reports/quality_<version>.json`.
- [x] **Sortir avec un code d'erreur** (`sys.exit(1)`) si le schéma n'est pas bon.

Terminé quand : les deux scripts tournent sans erreur, le parquet est versionné, et le nombre de lignes
est cohérent avec l'EDA (≈ 7 470, ou ≈ 7 430 si on retire les locaux commerciaux).

✅ **Fait** : 7 367 ventes (6 761 train 2021–2025, 606 test 1er semestre 2026). Écart avec l'EDA : 25 ventes sans
coordonnées retirées, et les percentiles P1–P99 sont calculés sur le train (pas sur tout le jeu). Feature ajoutée :
`nb_dependances` (nombre de caves / parkings vendus avec l'appartement).

### Partie 5 — Modélisation (`feature/modeling`)

Fichiers : `src/train.py`, `src/evaluate.py`, `src/package.py`, `models/v1/`, `models/registry.json`.

- [x] Entraîner une **LinearRegression** (baseline) et un **RandomForest** (hyperparamètres de `config.yaml`).
- [x] Cible en log (`log_target: true`) : entraîner sur `log(prix)`, revenir en euros pour les métriques.
- [x] Calculer **RMSE, MAE, R²** sur le test, pour les deux modèles ; écrire `models/v1/metrics.json`.
- [x] Sauvegarder avec `joblib` (compressé) le modèle **et** les objets de prétraitement
      (table des prix de référence, liste des features…) ; chaque fichier bien sous 100 Mo.
- [x] Créer `models/registry.json` : liste des versions + `"current": "v1"`.
- [x] Documenter la petite taille du jeu (≈ 7 470 ventes, ≈ 630 en test) et son effet sur les métriques.

Terminé quand : `models/v1/` et `registry.json` sont versionnés et le RandomForest bat la baseline (sinon l'expliquer).

✅ **Fait** (v1, test = 606 ventes du 1er semestre 2026) :

| Modèle | CV temporelle RMSE (train) | RMSE test | MAE test | R² test | MAPE test |
|---|---|---|---|---|---|
| Régression linéaire log-log (baseline) | 25 900 € ± 1 100 | 28 700 € | 18 000 € | 0,69 | 21,0 % |
| Random Forest (**servi**) | 25 500 € ± 900 | 30 000 € | 18 200 € | 0,66 | 20,9 % |

Le RandomForest gagne en validation croisée (critère de choix), la baseline fait un peu mieux sur le test, mais
l'écart n'est **pas significatif** (IC 95 % bootstrap de l'écart de RMSE : [−900 ; +3 400] €). La baseline est forte
parce qu'elle est en log-log (sans ça, son RMSE dépasse 40 000 €). L'erreur vient surtout des appartements chers
(quintile > 114 000 €) : peu d'exemples, et DVF ne dit rien de l'état, de l'étage ou du DPE.

### Partie 6 — App (**Streamlit**, remplace Flask le 15/12/2026)

- [x] `streamlit_app.py` + `app/pages/` : tableau de bord de l'entraînement (récapitulatif, indicateurs, validation
      croisée, erreurs, importances, qualité), estimation, pipeline et versions.
- [x] `src/predict.py` : charge la version `current` de `models/registry.json` et ses objets de prétraitement.
- [x] Tests `pytest` (`tests/test_app.py`, avec `streamlit.testing`) : chaque page s'exécute sans erreur,
      le formulaire d'estimation renvoie un prix.
- [x] L'ancienne app Flask (`run.py`, `app/routes.py`…) est retirée ; elle reste consultable sur la branche `feature/flask-app`.

### Parties 7–8 — Pipeline + CI (gardées, sans lot v2)

- [x] `src/pipeline.py` : enchaîne qualité → prétraitement → entraînement → évaluation → packaging
      (+ archivage des lots, historique `reports/pipeline_runs.json`, log `reports/pipeline_last.log`).
- [x] `.github/workflows/pipeline.yml` : installe Python et les dépendances, lance le pipeline,
      applique la porte de qualité et la porte de déploiement (RMSE pas pire de plus de 5 % que le modèle en prod),
      commite la nouvelle version (bot), publie les rapports comme artefacts.
- [x] `src/demo_phase_b.py` : démonstration de la Phase B avec de vraies données (v1 sans 2026, puis le
      1er semestre 2026 arrive comme un nouveau lot → v2 servie).
- [ ] Après fusion dans `main` : tester le workflow sur GitHub (déposer un lot dans `data/incoming/` ou
      « Run workflow » dans l'onglet *Actions*) et vérifier que le dépôt autorise l'écriture des workflows
      (*Settings → Actions → General → Workflow permissions → Read and write*).

### Partie 10 — Rapport ([`docs/RAPPORT.md`](RAPPORT.md))

Sections attendues par l'énoncé (§ 6), adaptées à notre sujet :
- [x] Zone choisie et justification : Limoges, appartements uniquement.
      **Signaler l'écart avec l'énoncé** (options proposées : Paris / Île-de-France / 77 ; deux modèles Maison / Appartement).
- [x] Sources : DVF géolocalisées (index par commune 2021–2025 + fichier national du 1er semestre 2026), IPC INSEE (série 011814630).
- [x] EDA : reprendre la synthèse du notebook et les figures `reports/figures/eda_*.png`.
- [x] Prétraitement : règles de nettoyage et effet de chaque étape (tableau de la section 9 de l'EDA).
- [x] Modélisation : baseline vs RandomForest, RMSE / MAE / R², limites (petit jeu de données).
- [x] Architecture du projet (et du pipeline si les parties 7–8 sont gardées).
- [x] Captures de l'application (`reports/figures/app_*.png`).
- [ ] Relecture par le groupe, puis export PDF si le rendu l'exige.

## 5. Rappels Git

- Avant chaque partie : `git checkout main && git pull`, puis `git checkout -b feature/<partie>`.
- Jamais de commit direct sur `main` ; on fusionne par PR ou `git merge --no-ff`, et on ne supprime pas les branches.
- Aucune mention de Claude dans les commits ni dans les PR.
- À la fin d'une partie : mettre à jour le tableau d'avancement de `CLAUDE.md` **et** ce fichier.
