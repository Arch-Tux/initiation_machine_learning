# Rapport — Estimation du prix des appartements à Limoges (DVF)

> TP « Estimation immobilière » (énoncé : `Exercice_ML_Estimation_Immobiliere.pdf`). Rapport au 15/12/2026.
> Code, configuration et données : ce dépôt. Plan de travail et décisions du groupe : [`CLAUDE.md`](../CLAUDE.md).

## Sommaire

1. [Objectif et écarts avec l'énoncé](#1-objectif-et-écarts-avec-lénoncé)
2. [Données](#2-données)
3. [Analyse exploratoire](#3-analyse-exploratoire-eda)
4. [Prétraitement et qualité](#4-prétraitement-et-qualité)
5. [Modélisation](#5-modélisation)
6. [Application Streamlit](#6-application-streamlit)
7. [Pipeline automatisé (Phase B)](#7-pipeline-automatisé-phase-b)
8. [Limites et pistes](#8-limites-et-pistes)
9. [Reproduire les résultats](#9-reproduire-les-résultats)

---

## 1. Objectif et écarts avec l'énoncé

**Phase A** : prédire le prix de vente (`valeur_fonciere`) d'un appartement à partir des données DVF, puis servir
le modèle dans une application web.
**Phase B** : quand un nouveau lot de données arrive, enchaîner sans intervention qualité → prétraitement →
réentraînement → évaluation → nouvelle version du modèle → mise en service.

Choix qui s'écartent des options de l'énoncé, décidés en groupe (détail dans `CLAUDE.md`) :

| Énoncé | Notre choix | Raison |
|---|---|---|
| Zone : Paris, Île-de-France ou Seine-et-Marne | **Limoges** (commune INSEE 87085) | Choix du groupe (15/12/2026) : données légères (≈ 6 Mo), versionnables dans le dépôt pour que tout le groupe et le CI travaillent sur les mêmes. |
| Deux modèles (Maison / Appartement) | **Appartements uniquement** | Les appartements font 71 % des ventes de logements à Limoges (8 567 mutations contre 3 424 maisons) ; un seul type de bien garde un jeu homogène. |
| Lot v2 fourni pour la Phase B | **Pas de lot v2** (sujet modifié) | Le pipeline et le CI sont faits quand même : tout lot déposé dans `data/incoming/` est traité. La Phase B est démontrée avec de vraies données (§ 7.4). |
| Application Flask | **Streamlit** (« Flask ou équivalent ») | Tableau de bord de l'entraînement, estimation et pilotage du pipeline dans la même app. L'ancienne app Flask reste sur la branche `feature/flask-app`. |
| Actualisation des prix (indice Notaires-INSEE) | **Non faite** | Optionnelle ; l'année et le mois sont des variables du modèle. Voir les limites (§ 8). |

## 2. Données

- **Source** : [DVF géolocalisées](https://files.data.gouv.fr/geo-dvf/latest/csv/) (Etalab, data.gouv.fr).
  - 2021 → 2025 : index par commune `geo-dvf/latest` (fichiers `data/raw/dvf_<année>_87085.csv`) ;
  - 1er semestre 2026 : extrait du fichier national de la livraison d'octobre 2026 (`data/raw/dvf_2026_87085.csv`).
- **Période** : 4 janvier 2021 → 30 juin 2026, soit **38 256 lignes × 40 colonnes**.
- Les fichiers bruts sont versionnés : tout le groupe (et le CI) travaille sur les mêmes données.
  `python -m src.download` les re-télécharge.

## 3. Analyse exploratoire (EDA)

Notebook : [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb), figures dans `reports/figures/eda_*.png`.

Constats principaux :

- **Une ligne DVF = un local, pas une vente** : 67 % des mutations s'étalent sur plusieurs lignes
  (appartement + cave + parking…), et `valeur_fonciere` (le prix **total** de la vente) est répétée sur chaque
  ligne. Prendre les lignes telles quelles compterait le prix plusieurs fois.
- 4,5 % des lignes ne sont pas des ventes simples (VEFA, adjudications, échanges) et suivent une autre logique de prix.
- Quelques ventes contiennent un **local commercial** avec l'appartement : prix au m² absurde (jusqu'à 70 000 €/m²).
- Prix médian ≈ **80 000 €**, ≈ **1 565 €/m²**. La **surface** est la variable la plus explicative
  (corrélation log-log ≈ 0,80) : d'où une cible et une surface en log.
- Le prix au m² varie surtout selon le **quartier** : les 3 codes postaux de Limoges (dont 87280, presque vide)
  sont trop grossiers, alors que les **sections cadastrales** donnent des médianes de 860 à 2 280 €/m²
  (sections d'au moins 30 ventes).
- Prix au m² médian (après nettoyage) : 1 540 € en 2021, pic à 1 665 € en 2022, puis baisse jusqu'à 1 482 € au
  1er semestre 2026. Entre 1 150 et 1 550 ventes d'appartements retenues par an.

| | |
|---|---|
| ![Prix au m² par section cadastrale](../reports/figures/eda_prix_m2_section.png) | ![Prix selon la surface](../reports/figures/eda_prix_vs_surface.png) |

## 4. Prétraitement et qualité

Code : `src/preprocess.py`, `src/features.py`, `src/quality.py`. Tous les seuils sont dans `config.yaml`.

### 4.1 Nettoyage

| Étape | Lignes restantes | Retirées |
|---|---:|---:|
| 0. Données brutes | 38 256 | — |
| 1. `nature_mutation == "Vente"` | 36 537 | 1 719 |
| 2. Mutations à **un seul logement**, qui est un appartement (on garde la ligne de l'appartement) | 7 663 | 28 874 |
| 3. Sans local commercial dans la mutation | 7 585 | 78 |
| 4. Prix et surface renseignés et > 0 | 7 584 | 1 |
| 5. Prix ≥ 10 000 €, surface entre 9 et 1 000 m² | 7 548 | 36 |
| 6. Coordonnées, code postal, parcelle et pièces renseignés | 7 523 | 25 |
| 7. Prix au m² entre P1 et P99 **du train** (618 – 2 977 €/m²) | **7 367** | 156 |

Les doublons entre fichiers sont retirés **au niveau de la mutation** (un `id_mutation` déjà vu est ignoré en
entier), pas ligne par ligne : un dédoublonnage ligne à ligne supprimait à tort des caves et parkings identiques
d'une même vente et faussait le décompte des logements.

### 4.2 Split et variables

- **Split chronologique** : les 6 derniers mois (1er semestre 2026) forment le test : **6 761 ventes
  d'entraînement** (janv. 2021 → déc. 2025) et **606 ventes de test** (janv. → juin 2026). Comme en conditions
  réelles, on prédit le futur à partir du passé.
- **Variables** : surface, nombre de pièces, **nombre de dépendances** (cave, parking : leur prix est inclus dans la
  vente), latitude, longitude, année, mois, code postal, et **prix au m² de référence de la section cadastrale**.
- **Prix de référence** : médiane du prix au m² par section cadastrale (`id_parcelle[:10]`), **calculée sur le
  train uniquement** (pas de fuite du test). Une section qui a moins de 10 ventes reçoit la médiane globale
  (1 574 €/m²) : 88 sections sur 102 ont une référence propre.

### 4.3 Portes de qualité

`src/quality.py` contrôle les données brutes (colonnes obligatoires, commune attendue, dates, part de manquants)
et le jeu nettoyé (schéma, types, tailles du train et du test, ordre chronologique, bornes, dérive du prix au m²
médian entre test et train : −5,9 %, seuil 10 %). Un contrôle bloquant en échec arrête le pipeline (code de
sortie 1) : c'est la **porte de qualité** du CI. Rapports : `reports/quality_<version>.json`.

## 5. Modélisation

Code : `src/train.py`, `src/evaluate.py`, `src/package.py`. Cible apprise en log (`log_target: true`), prédictions
remises en euros.

### 5.1 Modèles

- **Baseline — régression linéaire log-log** : surface et prix de référence passés au log (relation log-log vue
  à l'EDA), autres variables standardisées, code postal en one-hot. Une première version avec la surface brute
  explosait sur les grandes surfaces (exponentielle d'un terme linéaire : 2,6 M€ prédits pour 293 m²) ;
  la version log-log fait passer le RMSE de validation croisée de 41 000 € (± 23 000) à 25 900 € (± 1 100).
- **Random Forest** : 200 arbres, profondeur max 20, au moins 3 ventes par feuille. Une petite grille
  (feuilles 3/5/10 × `max_features` × profondeur) n'a pas trouvé mieux.

### 5.2 Sélection : validation croisée temporelle

Le modèle servi est celui qui a le meilleur RMSE moyen en **validation croisée temporelle sur le train**
(`TimeSeriesSplit`, 5 plis : chaque pli apprend sur le passé et valide sur la période suivante). Le test ne sert
qu'à l'évaluation finale et à la porte de déploiement : choisir sur le test reviendrait à l'utiliser pour
l'entraînement.

![Validation croisée temporelle](../reports/figures/app_entrainement_cv.png)

### 5.3 Résultats (version v1)

| Modèle | RMSE test | IC 95 % (bootstrap) | MAE | R² | MAPE | Erreur médiane | À ±20 % | RMSE CV (± écart-type) | R² train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (servi)** | 29 981 € | 23 641 – 38 370 € | 18 188 € | 0,664 | 20,9 % | 16,8 % | 57,6 % | **25 473 € ± 893** | 0,91 |
| Régression linéaire (baseline) | 28 733 € | 23 302 – 35 677 € | 17 988 € | 0,692 | 21,0 % | 16,8 % | 57,9 % | 25 907 € ± 1 104 | 0,73 |

Lecture :

- Le Random Forest a le meilleur RMSE moyen en validation croisée (il gagne les 3 plis les plus récents sur 5) ;
  la baseline est un peu meilleure sur le test.
  L'écart de RMSE sur le test a un **IC 95 % de [−924 € ; +3 359 €]** (1 000 tirages bootstrap) : il **n'est pas
  significatif**. Les deux modèles se valent ; on garde la règle fixée à l'avance (sélection par CV).
- Le RMSE de test (≈ 30 000 €) est plus haut que celui de la CV (≈ 25 500 €) : le 1er semestre 2026 est plus
  difficile (prix au m² médian en baisse de 5,9 %, quelques ventes chères mal prédites). Le RMSE est très sensible
  à ces quelques grosses erreurs, d'où un IC large ; l'**erreur médiane (16,8 %)** est plus parlante.
- Le Random Forest sur-apprend (R² 0,91 en train contre 0,73 en CV), sans que cela dégrade la CV.
- **Fourchette affichée** dans l'app : sur le test, 80 % des prix réels sont entre ×0,72 et ×1,32 le prix prédit.

| | |
|---|---|
| ![Prédit vs réel](../reports/figures/app_entrainement_predit_reel.png) | ![Erreurs par tranche de prix](../reports/figures/app_entrainement_segments.png) |

Erreur absolue médiane du Random Forest par tranche de prix réel : 19,5 % sous 50 000 €, 12,6 % entre
50 000 et 80 000 €, 16,7 % entre 80 000 et 120 000 €, 18,1 % entre 120 000 et 200 000 €, **28,9 % au-delà
de 200 000 €** (19 ventes seulement). Les biens atypiques (très petits ou haut de gamme) sont les moins bien
estimés.

### 5.4 Importance des variables

![Importance des variables](../reports/figures/app_entrainement_importances.png)

La **surface** domine (73 % de la réduction d'impureté du Random Forest), puis le **prix de référence de la
section** (11 %) : la localisation passe surtout par cette variable. Par permutation sur le test, l'année n'apporte rien (toutes les ventes de test sont en 2026) et le mois presque
rien.

### 5.5 Taille du jeu de données

Avec ≈ 1 200 à 1 600 ventes par an, Limoges a beaucoup moins de données que Paris : les métriques varient
d'un pli à l'autre (RMSE de 24 200 à 26 500 € en CV) et les intervalles de confiance sont larges. Les sections
cadastrales peu actives retombent sur la médiane globale. C'est pour cela que les modèles restent simples et que
chaque métrique est donnée avec sa dispersion.

## 6. Application Streamlit

Lancement : `streamlit run streamlit_app.py` (http://localhost:8501). L'app lit la version `current` de
`models/registry.json` et suit une nouvelle version sans redémarrage.

**Entraînement du modèle** : récapitulatif de l'entraînement (données, durée, déploiement), indicateurs de test
comparés à la baseline, validation croisée, prédit vs réel, erreurs par segment et carte des erreurs, importance
des variables, nettoyage et contrôles qualité, paramètres. Un sélecteur permet de revoir chaque version.

![Récapitulatif de l'entraînement](../reports/figures/app_entrainement_recap.png)

| | |
|---|---|
| ![Carte des erreurs](../reports/figures/app_entrainement_carte.png) | ![Données et qualité](../reports/figures/app_entrainement_qualite.png) |

**Estimer un appartement** : surface, pièces, dépendances, rue (ou coordonnées GPS) et date → prix estimé,
fourchette, prix au m² de la section, second avis de la baseline, courbe du prix selon la surface et ventes
comparables de la même section.

| | |
|---|---|
| ![Estimation](../reports/figures/app_estimation.png) | ![Prix selon la surface](../reports/figures/app_estimation_courbe.png) |

La courbe prix / surface montre une propriété du Random Forest : il procède **par paliers** (sauts locaux
jusqu'à 20-25 % pour quelques m²), là où la régression linéaire est lisse. Sur 30 rues et des surfaces de 30 à 100 m²,
5,7 % des pas de +5 m² font un saut de plus de 25 % ou une baisse de plus de 5 % (0 % pour la régression
linéaire).

**Pipeline et versions** : registre des versions, dépôt d'un lot CSV (avec contrôle qualité immédiat), bouton
« Relancer le pipeline » (log en direct), historique des runs et durée de chaque étape.

## 7. Pipeline automatisé (Phase B)

### 7.1 Architecture

```mermaid
flowchart LR
    A[Nouveau lot<br/>data/incoming/*.csv] --> B{Porte de qualité<br/>données brutes}
    B -- erreur --> X[Échec : rien n'est déployé]
    B -- ok --> C[Prétraitement<br/>raw + archive + lot]
    C --> D{Porte de qualité<br/>jeu nettoyé}
    D -- erreur --> X
    D -- ok --> E[Entraînement<br/>baseline + RF, CV temporelle]
    E --> F[Évaluation<br/>+ modèle en prod sur le même test]
    F --> G{Porte de déploiement<br/>RMSE ≤ RMSE prod × 1,05}
    G -- oui --> H[models/vN + registry current = vN]
    G -- non --> I[models/vN gardée, non servie]
    H --> J[Lot archivé<br/>data/archive/]
    I --> J
```

`python -m src.pipeline` (`src/pipeline.py`) enchaîne ces étapes ; s'il n'y a ni lot ni `--force`, il ne fait
rien. Chaque run est tracé dans `reports/pipeline_runs.json` (statut, durée de chaque étape, version créée et
servie) et `reports/pipeline_last.log`. Un verrou empêche deux runs simultanés.

### 7.2 Versionnement et règle de déploiement

- Chaque run crée `models/v<N>/` : modèles (`joblib` compressé, ≈ 11 Mo pour le Random Forest), objets de
  prétraitement (tables de référence), `metrics.json`, prédictions de test.
- `models/registry.json` liste les versions et désigne la version servie (`current`).
- **Porte de déploiement** : le nouveau modèle et le modèle en prod sont évalués **sur le même test** (le prod avec
  ses propres tables de prétraitement). Le nouveau n'est servi que si son RMSE n'est pas pire de plus de 5 %.
  Sinon la version est gardée pour la traçabilité mais l'app continue de servir l'ancienne.

### 7.3 GitHub Actions

`.github/workflows/pipeline.yml`, déclenché par un **push sur `main` dans `data/incoming/**`** ou à la main
(« Run workflow », option « réentraîner même sans nouveau lot ») :

1. récupère le dépôt, installe Python 3.10 et les dépendances (cache pip) ;
2. lance le pipeline (portes de qualité et de déploiement incluses) : s'il échoue, le workflow échoue ;
3. lance les tests (`pytest`) ;
4. écrit un résumé du run dans la page du workflow ;
5. commite la nouvelle version, le lot archivé et les rapports (bot `github-actions`) ;
6. publie les rapports en artefacts.

Le **redéploiement** est ce commit : l'app lit `models/registry.json` et sert la nouvelle version (un
hébergement branché sur `main`, comme Streamlit Community Cloud, se met à jour seul).

### 7.4 Démonstration avec de vraies données

Sans lot v2, `python -m src.demo_phase_b` rejoue la Phase B dans un dossier à part (le dépôt n'est pas modifié) :

1. le projet est copié **sans le fichier du 1er semestre 2026** ;
2. premier run → **v1**, entraînée sur 2021-01 → 2025-06, testée sur le 2nd semestre 2025 ;
3. le fichier 2026 est déposé dans `data/incoming/` comme un nouveau lot ;
4. second run, sans intervention → qualité, réentraînement, comparaison avec v1 **sur le même test**, mise en
   service, archivage du lot.

| Version | Données | Train / test | RMSE test | R² | Décision |
|---|---|---:|---:|---:|---|
| v1 | jusqu'au 31/12/2025 | 6 085 / 670 | 23 700 € | 0,726 | premier modèle : déployé d'office |
| v2 | + lot 1er semestre 2026 | 6 761 / 606 | 29 981 € | 0,664 | 29 981 € ≤ 31 436 € (RMSE de v1 sur le même test + 5 %) : **déployé** |
| v3 | relance depuis l'app, sans lot | 6 761 / 606 | 29 981 € | 0,664 | déployé (identique à v2 : l'entraînement est reproductible) |

Chaque run dure ≈ 5 à 7 s. Le RMSE de v2 est plus haut que celui de v1 parce qu'il est mesuré sur un test plus
difficile (2026) ; sur ce même test, v1 fait 29 939 € (R² 0,665) : les deux modèles se valent et la porte laisse passer v2,
qui connaît les prix les plus récents.

| | |
|---|---|
| ![Versions du modèle](../reports/figures/app_pipeline_versions.png) | ![Historique des runs](../reports/figures/app_pipeline_runs.png) |

## 8. Limites et pistes

- **Variables absentes de DVF** : état du bien, étage, ascenseur, DPE, exposition… expliquent une bonne part de
  l'erreur restante (≈ 17 % d'erreur médiane).
- **Petit jeu de données** (≈ 7 400 ventes) : métriques instables, sections cadastrales peu actives ramenées à la
  médiane globale.
- **Pas d'actualisation des prix** (indice Notaires-INSEE) : la tendance passe seulement par l'année et le mois,
  que le Random Forest extrapole mal au-delà de la dernière date vue.
- **Biens atypiques** (< 50 000 € ou > 200 000 €) nettement moins bien estimés.
- **Paliers du Random Forest** : de petits changements de surface peuvent faire sauter l'estimation ; l'app
  montre le second avis de la baseline et la courbe prix / surface pour le rendre visible.
- **Poids du dépôt** : chaque version ajoute ≈ 11 Mo ; au-delà de quelques versions, il faudrait stocker les
  modèles hors de Git (Git LFS, registre de modèles type MLflow, stockage objet).
- Pistes : gradient boosting (LightGBM), variables de voisinage (prix des ventes proches, distance au centre),
  indice INSEE, modèle Maison sur l'agglomération.

## 9. Reproduire les résultats

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline --force          # qualité → prétraitement → entraînement → évaluation → nouvelle version
python -m pytest -q                     # 23 tests
streamlit run streamlit_app.py          # application
python -m src.demo_phase_b              # démonstration de la Phase B (dossier temporaire)
```

Étape par étape : `python -m src.preprocess --version v1`, `python -m src.quality --version v1`,
`python -m src.train`, `python -m src.evaluate`, `python -m src.package`.
