"""Tests de l'app Streamlit (exécution des pages sans navigateur, avec streamlit.testing)."""
from streamlit.testing.v1 import AppTest

from src.config import ROOT
from src.predict import Estimateur, libelle_voie

DELAI = 120


def page(nom: str) -> AppTest:
    return AppTest.from_file(str(ROOT / nom), default_timeout=DELAI)


def test_point_d_entree():
    at = page("streamlit_app.py").run()
    assert not at.exception


def test_tableau_de_bord_entrainement():
    at = page("app/pages/entrainement.py").run()
    assert not at.exception
    libelles = [m.label for m in at.metric]
    for attendu in ("RMSE", "MAE", "R²", "MAPE", "Ventes d'entraînement", "Ventes de test"):
        assert attendu in libelles
    # changer de découpage des erreurs ne casse rien
    for choix in ("Surface", "Nombre de pièces", "Code postal", "Mois de vente"):
        at.selectbox[1].select(choix).run()
        assert not at.exception


def test_estimation_par_formulaire():
    at = page("app/pages/estimation.py").run()
    assert not at.exception
    at.number_input[0].set_value(45.0)
    at.button[0].click().run()
    assert not at.exception
    prix = next(m for m in at.metric if m.label == "Prix estimé")
    assert "€" in prix.value


def test_page_pipeline():
    at = page("app/pages/pipeline.py").run()
    assert not at.exception


def test_estimateur_coherent():
    e = Estimateur()
    voie = e.voies.sort_values("nb_ventes").iloc[-1]["adresse_nom_voie"]
    petit = e.estimer(30, 1, 0, voie=voie)
    grand = e.estimer(100, 4, 1, voie=voie)
    assert 20_000 < petit.prix < grand.prix < 400_000
    assert petit.prix_bas < petit.prix < petit.prix_haut
    point = e.estimer(60, 3, 1, latitude=45.8315, longitude=1.2578)
    assert point.section.startswith("87085") and point.prix > 0


def test_libelle_voie():
    assert libelle_voie("AV DU GENERAL LECLERC") == "Avenue du General Leclerc"
    assert libelle_voie("RUE D'ARSONVAL") == "Rue d'Arsonval"


def test_estimation_projetee_affiche_l_actualisation():
    from datetime import date
    at = page("app/pages/estimation.py").run()
    at.date_input[0].set_value(date(2026, 11, 15))
    at.button[0].click().run()
    assert not at.exception
    assert any("Estimation projetée" in i.value for i in at.info)
