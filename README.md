# Estimation immobilière — Limoges (DVF)

Projet de machine learning de bout en bout : prédiction du prix de vente d'un
appartement à Limoges (Haute-Vienne, commune 87085) à partir des données DVF, avec un pipeline automatisé
**nouvelles données → réentraînement → redéploiement** déclenché par GitHub Actions.

Énoncé : `Exercice_ML_Estimation_Immobiliere.pdf`

Ce qu'il reste à faire : [`docs/RESTE_A_FAIRE.md`](docs/RESTE_A_FAIRE.md). Plan commun et règles Git : [`CLAUDE.md`](CLAUDE.md).

## Structure

```
config.yaml          configuration centrale (zone, filtres, seuils, modèles)
src/                 scripts du pipeline (download, quality, preprocess, train, evaluate, package, pipeline)
app/                 application Flask (formulaire + API /predict)
notebooks/           analyse exploratoire (EDA)
docs/                documentation du groupe (reste à faire…)
tests/               tests
data/raw/            DVF brutes de Limoges (versionnées)
data/processed/      jeu nettoyé
data/incoming/       nouveaux lots de données → déclenchent le pipeline
data/archive/        lots déjà traités
models/              modèles versionnés (v1, v2, …) + registry.json
reports/             rapports qualité et métriques
.github/workflows/   workflow CI du pipeline automatisé
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Données

```bash
# Les fichiers bruts de Limoges sont déjà versionnés dans data/raw/ (mêmes données pour tout le groupe).
# Pour les re-télécharger depuis data.gouv.fr :
python -m src.download          # DVF géolocalisées Limoges (87085), 5 dernières années → data/raw/
python -m src.download --force  # re-télécharger
```

Source : [DVF géolocalisées](https://files.data.gouv.fr/geo-dvf/latest/csv/) (data.gouv.fr).


## Flask app
Cette application web permet à un utilisateur de renseigner les caractéristiques d'un bien immobilier via une interface web afin d'obtenir une estimation de son prix grâce à un modèle de Machine Learning.

L'application est développée avec Flask (Python) pour la partie backend, et **HTML, CSS et JavaScript** pour l'interface utilisateur.

### Structure du dossier
app/  
├── __init__.py  
├── routes.py  
├── services.py  
├── templates/  
│   ├── base.html  
│   ├── index.html  
│   └── result.html  
└── static/  
    ├── css/  
    │   └── style.css  
    ├── js/  
    │   └── script.js  
    └── images/  

### Lancer l'application
```shell
# Lancer la commande à partir de la racine du projet /initiation_machine_learning
python run.py
```
