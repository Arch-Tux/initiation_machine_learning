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
| Actualisation des prix (indice Notaires-INSEE) | **Projection par l'inflation (IPC INSEE)** au-delà de la dernière vente connue | Demande du groupe (15/12/2026) : estimer jusqu'à fin 2026. L'indice Notaires-INSEE n'existe pas pour Limoges ; l'IPC est publié chaque mois. Le modèle servi est aussi réentraîné sur toutes les ventes, 1er semestre 2026 compris (§ 5.2 et 5.6). |

## 2. Données

- **Source** : [DVF géolocalisées](https://files.data.gouv.fr/geo-dvf/latest/csv/) (Etalab, data.gouv.fr).
  - 2021 → 2025 : index par commune `geo-dvf/latest` (fichiers `data/raw/dvf_<année>_87085.csv`) ;
  - 1er semestre 2026 : extrait du fichier national de la livraison d'octobre 2026 (`data/raw/dvf_2026_87085.csv`).
- **Période** : 4 janvier 2021 → 30 juin 2026, soit **38 256 lignes × 40 colonnes**.
- Les fichiers bruts sont versionnés : tout le groupe (et le CI) travaille sur les mêmes données.
  `python -m src.download` les re-télécharge.
- **Inflation** : indice des prix à la consommation (IPC) mensuel de l'INSEE, base 2025, ensemble des ménages,
  France (série [011814630](https://www.insee.fr/fr/statistiques/serie/011814630), API publique BDM), de janvier 2020
  à novembre 2026, versionné dans `data/reference/ipc_insee.csv`. La série base 2015 (001759970) est arrêtée depuis
  décembre 2025. `python -m src.download --ipc` la met à jour (l'INSEE publie vers le 15 de chaque mois).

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
  réelles, on prédit le futur à partir du passé. Une fois évalué, le modèle servi est réentraîné sur les
  **7 367 ventes** (§ 5.2).
- **Variables** : surface, nombre de pièces, **nombre de dépendances** (cave, parking : leur prix est inclus dans la
  vente), latitude, longitude, année, mois, code postal, et **prix au m² de référence de la section cadastrale**.
- **Prix de référence** : médiane du prix au m² par section cadastrale (`id_parcelle[:10]`), **calculée sur le
  train uniquement** pour l'évaluation (pas de fuite du test). Une section qui a moins de 10 ventes reçoit la médiane globale
  (1 574 €/m²) : 88 sections sur 102 ont une référence propre. Pour le modèle servi, elle est recalculée sur
  toutes les ventes.

### 4.3 Portes de qualité

`src/quality.py` contrôle les données brutes (colonnes obligatoires, commune attendue, dates, part de manquants)
et le jeu nettoyé (schéma, types, tailles du train et du test, ordre chronologique, bornes, dérive du prix au m²
médian entre test et train : −5,9 %, seuil 10 %, présence de la série IPC et publication jusqu'au dernier mois des
données). Un contrôle bloquant en échec arrête le pipeline (code de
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

**Réentraînement final** (`model.refit_all: true`) : une fois le modèle choisi et évalué, il est réentraîné sur
**toutes les ventes** (7 367, janv. 2021 → juin 2026), avec des prix de référence par section recalculés sur
toutes les ventes. Le modèle servi connaît ainsi le 1er semestre 2026. Les métriques ci-dessous restent celles du
modèle entraîné **sans** le test : c'est la seule mesure honnête de l'erreur sur des ventes jamais vues. Les
modèles d'évaluation ne sont pas versionnés (seuls les modèles servis vont dans `models/v<N>/`).

![Validation croisée temporelle](../reports/figures/app_entrainement_cv.png)

### 5.3 Résultats (version v2, servie)

Ventes de test et de validation projetées comme dans l'app (§ 5.6).

| Modèle | RMSE test | IC 95 % (bootstrap) | MAE | R² | MAPE | Erreur médiane | À ±20 % | RMSE CV (± écart-type) | R² train |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (servi)** | 29 466 € | 24 110 – 36 628 € | 18 286 € | 0,676 | 21,0 % | 16,5 % | 57,6 % | **25 310 € ± 833** | 0,91 |
| Régression linéaire (baseline) | 28 379 € | 23 271 – 34 854 € | 18 126 € | 0,699 | 21,8 % | 16,7 % | 58,9 % | 25 538 € ± 1 091 | 0,73 |

Lecture :

- Le Random Forest a le meilleur RMSE moyen en validation croisée (il gagne les 4 plis les plus récents sur 5) ;
  la baseline est un peu meilleure sur le test.
  L'écart de RMSE sur le test a un **IC 95 % de [−477 € ; +2 715 €]** (1 000 tirages bootstrap) : il **n'est pas
  significatif**. Les deux modèles se valent ; on garde la règle fixée à l'avance (sélection par CV).
- Le RMSE de test (≈ 29 500 €) est plus haut que celui de la CV (≈ 25 300 €) : le 1er semestre 2026 est plus
  difficile (prix au m² médian en baisse de 5,9 %, quelques ventes chères mal prédites). Le RMSE est très sensible
  à ces quelques grosses erreurs, d'où un IC large ; l'**erreur médiane (16,5 %)** est plus parlante.
- Le Random Forest sur-apprend (R² 0,91 en train contre 0,73 en CV), sans que cela dégrade la CV.
- **Fourchette affichée** dans l'app : sur le test, 80 % des prix réels sont entre ×0,70 et ×1,33 le prix prédit.
- La v1 (sans projection, ni réentraînement final) avait un RMSE de test de 29 981 € pour le même modèle :
  l'écart vient seulement de la projection (§ 5.6).

| | |
|---|---|
| ![Prédit vs réel](../reports/figures/app_entrainement_predit_reel.png) | ![Erreurs par tranche de prix](../reports/figures/app_entrainement_segments.png) |

Erreur absolue médiane du Random Forest par tranche de prix réel : 19,3 % sous 50 000 €, 13,7 % entre
50 000 et 80 000 €, 17,0 % entre 80 000 et 120 000 €, 15,6 % entre 120 000 et 200 000 €, **32,2 % au-delà
de 200 000 €** (19 ventes seulement). Les biens atypiques (très petits ou haut de gamme) sont les moins bien
estimés.

### 5.4 Importance des variables

![Importance des variables](../reports/figures/app_entrainement_importances.png)

La **surface** domine (73 % de la réduction d'impureté du Random Forest), puis le **prix de référence de la
section** (10,5 %) : la localisation passe surtout par cette variable. Par permutation sur le test, l'année et le
mois n'apportent rien : les ventes de test sont postérieures au train, leur date est donc figée au dernier mois
connu (§ 5.6).

### 5.5 Taille du jeu de données

Avec ≈ 1 200 à 1 600 ventes par an, Limoges a beaucoup moins de données que Paris : les métriques varient
d'un pli à l'autre (RMSE de 24 200 à 26 500 € en CV) et les intervalles de confiance sont larges. Les sections
cadastrales peu actives retombent sur la médiane globale. C'est pour cela que les modèles restent simples et que
chaque métrique est donnée avec sa dispersion.

### 5.6 Estimer dans le temps (jusqu'au 31/12/2026)

**Problème.** Un Random Forest ne sait pas extrapoler : il découpe l'année en seuils (« année > 2024,5 »…). Pour
toute date postérieure à ses données, il répond comme pour les dernières ventes vues. Avant ce changement, l'app
donnait **82 054 €** pour le même appartement en 2026, 2031, 2035 ou 2050, alors que la régression linéaire
prolongeait la pente 2021-2025 jusqu'à des valeurs absurdes (63 000 € en 2050).

**Solution** (`src/features.projeter`, section `projection` de `config.yaml`). Pour une vente postérieure à la
dernière vente vue par le modèle :

1. l'année et le mois sont **figés au dernier mois connu** (ce que fait déjà le Random Forest, mais de façon explicite
   et identique pour les deux modèles) ;
2. le prix est **actualisé avec l'inflation** : × IPC(mois de la vente) / IPC(dernier mois connu). Au-delà du
   dernier IPC publié (novembre 2026), l'IPC est prolongé au rythme moyen des 12 derniers mois ;
3. l'app n'accepte pas de date après le **31/12/2026** (`projection.date_max`) : au-delà, il faudrait prévoir le
   marché (taux, conjoncture), ce que DVF ne permet pas.

La même projection est appliquée **partout** : validation croisée (chaque pli projette sa période de validation),
jeu de test, porte de déploiement, app et ligne de commande. Les métriques mesurent donc exactement ce que l'app sert.

Exemple (appartement de 60 m², 3 pièces, 1 dépendance, rue François Perrin, modèle v2 connu jusqu'au 30/06/2026) :

| Date de vente | 30/06/2026 | 15/09/2026 | 15/10/2026 | 15/11/2026 | 31/12/2026 |
|---|---:|---:|---:|---:|---:|
| Inflation depuis juin 2026 | — | +0,94 % | +1,32 % | +0,60 % | +0,83 % (IPC prolongé) |
| Prix estimé (Random Forest) | 85 475 € | 86 279 € | 86 606 € | 85 986 € | 86 187 € |

**Est-ce une bonne hypothèse ?** Elle suppose que les prix réels restent constants après la dernière vente connue.
Ce n'est pas ce qu'on a observé à Limoges sur la période : le prix au m² médian est revenu à son niveau de 2021
(indice 100 → 100,7 entre le 1er semestre 2021 et le 1er semestre 2026, après un pic à 114,6 fin 2022), quand
l'IPC prenait +15,9 %. Sur 6 mois, l'effet reste faible et dans le bruit des métriques :

| Test | Modèle | RMSE sans actualisation | RMSE avec IPC |
|---|---|---:|---:|
| 1er semestre 2026 (v2) | Random Forest | 29 981 € | 29 466 € |
| 1er semestre 2026 (v2) | Régression linéaire | 28 733 € | 28 379 € |
| 2nd semestre 2025 (démo, v1) | Random Forest | 23 700 € | 23 925 € |

L'IPC est donc une hypothèse simple et transparente pour un horizon court, pas une prévision. `projection.methode:
aucune` donne le prix du dernier mois connu, sans actualisation.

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

**Estimer un appartement** : surface, pièces, dépendances, rue (ou coordonnées GPS) et date (jusqu'au 31/12/2026)
→ prix estimé, fourchette, prix au m² de la section, second avis de la baseline, courbe du prix selon la surface et
ventes comparables de la même section. Pour une date postérieure à la dernière vente connue (30/06/2026), un
encadré « Estimation projetée » indique l'actualisation appliquée (§ 5.6).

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
    D -- ok --> E[Entraînement<br/>baseline + RF, CV temporelle<br/>+ réentraînement sur toutes les ventes]
    E --> F[Évaluation<br/>+ modèle en prod sur les ventes<br/>qu'il n'a pas vues]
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

- Chaque run crée `models/v<N>/` : modèles servis, réentraînés sur toutes les ventes (`joblib` compressé,
  ≈ 12 Mo pour le Random Forest), objets de prétraitement (tables de référence, IPC connu à l'entraînement),
  `metrics.json`, prédictions de test.
- `models/registry.json` liste les versions et désigne la version servie (`current`).
- **Porte de déploiement** : le nouveau modèle et le modèle en prod sont évalués **sur les mêmes ventes** (le prod
  avec ses propres tables de prétraitement). Comme le modèle en prod a été réentraîné sur toutes ses données, il
  est comparé sur les ventes du test **postérieures à ses données** (celles qu'il n'a jamais vues, c'est-à-dire
  le nouveau lot). S'il y en a moins de 100 (`deployment.min_ventes_comparaison`, ex. relance sans nouveau lot),
  on compare au RMSE de test enregistré lors de son évaluation. Le nouveau n'est servi que si son RMSE n'est pas
  pire de plus de 5 %. Sinon la version est gardée pour la traçabilité mais l'app continue de servir l'ancienne.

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
2. premier run → **v1**, évaluée en s'entraînant sur 2021-01 → 2025-06 et en testant sur le 2nd semestre 2025,
   puis réentraînée sur toutes ses ventes (jusqu'au 31/12/2025) pour être servie ;
3. le fichier 2026 est déposé dans `data/incoming/` comme un nouveau lot ;
4. second run, sans intervention → qualité, réentraînement, comparaison avec v1 **sur les 606 ventes de 2026**
   (qu'elle n'a jamais vues), mise en service, archivage du lot.

| Version | Données | Train / test | RMSE test | R² | Décision |
|---|---|---:|---:|---:|---|
| v1 | jusqu'au 31/12/2025 | 6 085 / 670 | 23 925 € | 0,721 | premier modèle : déployé d'office |
| v2 | + lot 1er semestre 2026 | 6 761 / 606 | 29 466 € | 0,676 | 29 466 € ≤ 30 795 € (RMSE de v1 sur les 606 ventes postérieures à ses données + 5 %) : **déployé** |
| v3 | relance depuis l'app, sans lot | 6 761 / 606 | 29 466 € | 0,676 | déployé (identique à v2 : l'entraînement est reproductible ; comparaison au RMSE enregistré de v2, faute de ventes nouvelles) |

Chaque run dure ≈ 6 à 7 s. Le RMSE de v2 est plus haut que celui de v1 parce qu'il est mesuré sur un test plus
difficile (2026) ; sur ces mêmes ventes, v1 fait 29 329 € (R² 0,679) : les deux modèles se valent et la porte
laisse passer v2, qui connaît les prix les plus récents.

| | |
|---|---|
| ![Versions du modèle](../reports/figures/app_pipeline_versions.png) | ![Historique des runs](../reports/figures/app_pipeline_runs.png) |

## 8. Limites et pistes

- **Variables absentes de DVF** : état du bien, étage, ascenseur, DPE, exposition… expliquent une bonne part de
  l'erreur restante (≈ 17 % d'erreur médiane).
- **Petit jeu de données** (≈ 7 400 ventes) : métriques instables, sections cadastrales peu actives ramenées à la
  médiane globale.
- **Projection par l'inflation** (§ 5.6) : hypothèse de prix réels constants après la dernière vente connue, que
  l'historique de Limoges ne confirme pas (prix stables en euros courants depuis 2021, IPC +15,9 %). Acceptable sur
  6 mois, pas au-delà : l'app s'arrête au 31/12/2026. Un indice de prix immobilier local (Notaires-INSEE, ou indice
  construit sur les ventes DVF) serait plus juste.
- **Effet du mois bruité** : pour un bien donné, le Random Forest peut varier de quelques % d'un mois à l'autre
  (ex. 78 879 € en mars 2026 contre 85 475 € en juin pour l'appartement du § 5.6), alors qu'en moyenne sur
  1 500 biens les mois de 2026 sont à ±1 % de juin. La projection part du dernier mois connu et hérite de ce bruit.
- **Biens atypiques** (< 50 000 € ou > 200 000 €) nettement moins bien estimés.
- **Paliers du Random Forest** : de petits changements de surface peuvent faire sauter l'estimation ; l'app
  montre le second avis de la baseline et la courbe prix / surface pour le rendre visible.
- **Poids du dépôt** : chaque version ajoute ≈ 12 Mo ; au-delà de quelques versions, il faudrait stocker les
  modèles hors de Git (Git LFS, registre de modèles type MLflow, stockage objet).
- Pistes : gradient boosting (LightGBM), variables de voisinage (prix des ventes proches, distance au centre),
  indice de prix immobilier local pour la projection, modèle Maison sur l'agglomération.

## 9. Reproduire les résultats

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.pipeline --force          # qualité → prétraitement → entraînement → évaluation → nouvelle version
python -m pytest -q                     # 31 tests
streamlit run streamlit_app.py          # application
python -m src.demo_phase_b              # démonstration de la Phase B (dossier temporaire)
python -m src.download --ipc            # mettre l'IPC INSEE à jour (puis pipeline --force)
```

Étape par étape : `python -m src.preprocess --version v1`, `python -m src.quality --version v1`,
`python -m src.train`, `python -m src.evaluate`, `python -m src.package`.
