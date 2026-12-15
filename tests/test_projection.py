"""Projection dans le temps : temps figé au dernier mois connu + actualisation par l'IPC INSEE."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.features import ipc_des_mois, projeter
from src.predict import Estimateur

PROJ = {"methode": "ipc", "ipc_extrapolation_mois": 2,
        "ipc": {"2026-04": 100.0, "2026-05": 101.0, "2026-06": 102.01}}


def test_ventes_jusqu_a_la_derniere_date_inchangees():
    X = pd.DataFrame({"annee": [2026, 2026], "mois": [5, 6], "surface": [40.0, 60.0]})
    Xp, coef = projeter(X, ["2026-05-03", "2026-06-30"], "2026-06-30", PROJ)
    pd.testing.assert_frame_equal(Xp, X)
    assert np.all(coef == 1)


def test_ventes_futures_figees_et_actualisees():
    X = pd.DataFrame({"annee": [2026, 2026], "mois": [5, 8], "surface": [40.0, 60.0]}, index=[10, 20])
    Xp, coef = projeter(X, ["2026-05-03", "2026-08-15"], "2026-06-30", PROJ)
    assert Xp.loc[20, "annee"] == 2026 and Xp.loc[20, "mois"] == 6 and Xp.loc[10, "mois"] == 5
    # IPC prolongé de +1 %/mois (rythme des 2 derniers mois) : août = juin × 1,01²
    assert coef[0] == 1 and coef[1] == pytest.approx(1.01 ** 2)


def test_methode_aucune_fige_sans_actualiser():
    X = pd.DataFrame({"annee": [2026], "mois": [9]})
    Xp, coef = projeter(X, ["2026-09-01"], "2026-06-30", {"methode": "aucune", "ipc": None})
    assert Xp["mois"].iat[0] == 6 and coef[0] == 1


def test_ipc_des_mois():
    v = ipc_des_mois([pd.Period(m, "M") for m in ("2026-01", "2026-05", "2026-07")], PROJ)
    assert v[0] == 100.0 and v[1] == 101.0 and v[2] == pytest.approx(102.01 * 1.01)


def test_estimateur_projete_jusqu_a_la_date_max():
    e = Estimateur()
    voie = e.voies.sort_values("nb_ventes").iloc[-1]["adresse_nom_voie"]
    connu = e.estimer(60, 3, 1, voie=voie, date_vente=e.date_max_donnees)
    assert not connu.projete and connu.coef_inflation == 1
    fin = e.estimer(60, 3, 1, voie=voie, date_vente=e.date_max_estimation)
    assert fin.projete and fin.date_donnees == e.date_max_donnees
    # même marché (temps figé), seul l'IPC change le prix
    assert fin.prix == pytest.approx(connu.prix * fin.coef_inflation)
    with pytest.raises(ValueError, match="Pas d'estimation après"):
        e.estimer(60, 3, 1, voie=voie, date_vente=e.date_max_estimation + timedelta(days=1))


def test_date_max_estimation_fin_2026():
    assert Estimateur().date_max_estimation == date(2026, 12, 31)
