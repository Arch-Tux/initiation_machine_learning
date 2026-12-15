"""Point d'entrée de l'application Streamlit.

Lancement (depuis la racine du projet) : streamlit run streamlit_app.py
"""
import streamlit as st

from app import donnees
from app.format import euros, nombre

st.set_page_config(page_title="Estimation immobilière — Limoges", page_icon=":material/apartment:", layout="wide")

pages = [
    st.Page("app/pages/entrainement.py", title="Entraînement du modèle", icon=":material/monitoring:", default=True),
    st.Page("app/pages/estimation.py", title="Estimer un appartement", icon=":material/calculate:"),
    st.Page("app/pages/pipeline.py", title="Pipeline et versions", icon=":material/sync:"),
]
navigation = st.navigation(pages)

with st.sidebar:
    st.markdown("**Estimation immobilière**  \nAppartements à Limoges (DVF 2021 → 2026)")
    registry = donnees.registry()
    if registry["current"]:
        m = donnees.metrics(registry["current"])
        servi = m["modele_servi"]
        st.caption(f"Modèle servi : **{registry['current']}** · {m['entrainement']['modeles'][servi]['nom']}  \n"
                   f"RMSE test {euros(m['test'][servi]['rmse'])} · R² {nombre(m['test'][servi]['r2'], 2)}")
    else:
        st.warning("Aucun modèle servi : lancer le pipeline.")

navigation.run()
