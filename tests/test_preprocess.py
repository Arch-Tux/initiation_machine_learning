import pandas as pd

from src.features import add_model_features, prix_m2_reference, section_cadastrale
from src.preprocess import preprocess, split_chronologique
from src.quality import check_processed, check_raw


def test_regles_de_nettoyage(brut, cfg):
    base, _, resume = preprocess(brut, cfg)
    ids = set(base["id_mutation"])
    assert not ids & {"BLOC", "MIX", "COM", "ECH", "BAS", "GEO"}
    assert ids == {f"M{i}" for i in range(18)}
    # une seule ligne par vente, et le nombre de dépendances de la mutation est gardé
    assert base["id_mutation"].is_unique
    assert base.set_index("id_mutation").loc["M0", "nb_dependances"] == 1
    assert base.set_index("id_mutation").loc["M1", "nb_dependances"] == 0
    assert resume["etapes"][0]["lignes"] == len(brut)


def test_split_chronologique_6_derniers_mois(brut, cfg):
    base, _, resume = preprocess(brut, cfg)
    assert resume["debut_test"] == "2026-01-01"
    assert base.loc[base["jeu"] == "test", "date_mutation"].min() >= pd.Timestamp("2026-01-01")
    assert base.loc[base["jeu"] == "train", "date_mutation"].max() < pd.Timestamp("2026-01-01")
    assert (base["jeu"] == "test").sum() == 6


def test_split_mois_civils():
    df = pd.DataFrame({"date_mutation": pd.to_datetime(["2025-12-31", "2026-01-01", "2026-06-30"])})
    jeu, debut = split_chronologique(df, 6)
    assert debut == pd.Timestamp("2026-01-01")
    assert jeu.tolist() == ["train", "test", "test"]


def test_prix_de_reference_sans_fuite(brut, cfg):
    """Changer les prix du test ne doit pas changer le prix de référence (calculé sur le train)."""
    base1, tables1, _ = preprocess(brut, cfg)
    brut2 = brut.copy()
    brut2.loc[brut2["date_mutation"] >= "2026-01-01", "valeur_fonciere"] *= 3
    base2, tables2, _ = preprocess(brut2, cfg)
    assert tables1["prix_m2_section"] == tables2["prix_m2_section"]
    communs = base1.merge(base2, on="id_mutation", suffixes=("_1", "_2"))
    assert len(communs) > 0
    assert (communs["prix_m2_ref_section_1"] == communs["prix_m2_ref_section_2"]).all()


def test_repli_sur_la_mediane_globale(brut, cfg):
    _, tables, _ = preprocess(brut, cfg)
    ref = prix_m2_reference(pd.Series(["87085000AB", "INCONNUE"]), tables)
    assert ref.iloc[0] == tables["prix_m2_section"]["87085000AB"]
    assert ref.iloc[1] == tables["prix_m2_global"]
    assert "prix_m2_ref_section" in add_model_features(pd.DataFrame({"section": ["X"]}), tables)


def test_section_cadastrale():
    assert section_cadastrale(pd.Series(["87085000AB0123"])).iloc[0] == "87085000AB"


def test_qualite_ok_puis_schema_casse(brut, cfg):
    base, _, _ = preprocess(brut, cfg)
    assert all(c["statut"] != "erreur" for c in check_processed(base, cfg)["controles"])
    casse = check_processed(base.drop(columns=["surface_reelle_bati"]), cfg)
    assert any(c["statut"] == "erreur" for c in casse["controles"])


def test_qualite_brut(brut, cfg):
    assert all(c["statut"] != "erreur" for c in check_raw(brut, cfg)["controles"])
    mauvais = check_raw(brut.drop(columns=["valeur_fonciere"]), cfg)
    assert mauvais["controles"][0]["statut"] == "erreur"
    autre_commune = check_raw(brut.assign(code_commune="75056"), cfg)
    assert any(c["statut"] == "erreur" for c in autre_commune["controles"])
