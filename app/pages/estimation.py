"""Estimation du prix d'un appartement avec la version servie du modèle."""
from datetime import date

import pandas as pd
import streamlit as st

from app import donnees
from app import graphiques as g
from app.format import date_fr, euros, mois_annee, nombre

st.title("Estimer un appartement à Limoges")

registry = donnees.registry()
if not registry["current"]:
    st.info("Aucun modèle servi : lancer le pipeline depuis la page « Pipeline et versions ».")
    st.stop()

est = donnees.estimateur(registry["current"])
noms_modeles = {n: i.get("nom", g.NOMS.get(n, n)) for n, i in est.metrics["entrainement"]["modeles"].items()}
baseline = "linear_regression" if "linear_regression" in est.modeles and est.nom_modele != "linear_regression" \
    else next((n for n in est.modeles if n != est.nom_modele), None)
actualisation = ("actualisé avec l'inflation (IPC INSEE)" if est.projection.get("methode") == "ipc"
                 else "au niveau du dernier mois connu")
st.caption(f"Modèle servi : **{est.version}** ({noms_modeles.get(est.nom_modele, est.nom_modele)}), entraîné sur "
           f"les ventes DVF jusqu'au {date_fr(est.tables['date_max_train'])}. Estimation possible jusqu'au "
           f"{date_fr(est.date_max_estimation.isoformat())} : au-delà de la dernière vente connue, le prix est "
           f"{actualisation}.")

mode = st.radio("Localisation", ["Rue", "Coordonnées GPS"], horizontal=True)
with st.form("estimation"):
    c1, c2, c3 = st.columns(3)
    surface = c1.number_input("Surface habitable (m²)", min_value=9.0, max_value=400.0, value=60.0, step=1.0)
    pieces = c2.number_input("Pièces principales", min_value=0, max_value=12, value=3, step=1)
    dependances = c3.number_input("Dépendances (cave, parking, garage)", min_value=0, max_value=6, value=1, step=1)
    voies = est.voies
    defaut = int(voies["nb_ventes"].idxmax())
    c1, c2, c3 = st.columns([2, 1, 1])
    libelle = c1.selectbox("Rue (tapez pour chercher)", voies["libelle"].tolist(), index=defaut,
                           disabled=mode != "Rue")
    lat = c2.number_input("Latitude", value=45.8315, format="%.5f", disabled=mode == "Rue")
    lon = c3.number_input("Longitude", value=1.2578, format="%.5f", disabled=mode == "Rue")
    date_vente = st.date_input("Date de la vente", value=min(date.today(), est.date_max_estimation),
                               min_value=date(2021, 1, 1), max_value=est.date_max_estimation, format="DD/MM/YYYY")
    envoye = st.form_submit_button("Estimer le prix", type="primary")

if envoye:
    try:
        voie = voies.loc[voies["libelle"] == libelle, "adresse_nom_voie"].iat[0] if mode == "Rue" else None
        e = est.estimer(surface, int(pieces), int(dependances), voie=voie,
                        latitude=None if voie else lat, longitude=None if voie else lon, date_vente=date_vente)
    except ValueError as err:
        st.error(str(err))
        st.stop()
    st.session_state["derniere_estimation"] = e

e = st.session_state.get("derniere_estimation")
if e is None or e.version != est.version:
    st.stop()

st.divider()
c1, c2 = st.columns([1, 1])
with c1:
    st.metric("Prix estimé", euros(e.prix))
    st.markdown(f"Fourchette probable : **{euros(e.prix_bas)} – {euros(e.prix_haut)}**")
    st.caption("80 % des ventes du jeu de test avaient un prix réel dans une fourchette de cette largeur autour du "
               "prix prédit.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Prix au m² estimé", f"{nombre(e.prix_m2)} €/m²")
    m2.metric(f"Prix au m² de la section {e.section[-2:]}", f"{nombre(e.prix_m2_ref_section)} €/m²",
              help="Médiane des ventes d'appartements de la section cadastrale dans le jeu d'entraînement "
                   "(médiane de Limoges si la section a trop peu de ventes).")
    if e.pm2_voisins is not None:
        m3.metric("Prix au m² des 10 ventes voisines", f"{nombre(e.pm2_voisins)} €/m²",
                  help="Médiane du prix au m² des 10 ventes d'appartements les plus proches (variable ajoutée par "
                       "l'itération 2).")

    def avis(nom: str, prix: float) -> str:
        return (f"{noms_modeles.get(nom, nom)} : **{euros(prix)}** "
                f"({'+' if prix > e.prix else ''}{nombre(100 * (prix / e.prix - 1), 1)} %)")

    if baseline in e.autres_modeles:
        st.markdown("Second avis — " + avis(baseline, e.autres_modeles[baseline]))
    autres = {n: p for n, p in e.autres_modeles.items() if n != baseline}
    if autres:
        with st.expander("Avis des autres modèles"):
            for nom, prix in autres.items():
                st.markdown("- " + avis(nom, prix))
    st.caption(f"Code postal {e.code_postal} · section cadastrale {e.section} · modèle {e.version}")
    if e.projete:
        base_txt = mois_annee(e.date_donnees.isoformat())
        if est.projection.get("methode") == "ipc":
            ipc_txt = (" (IPC de ce mois pas encore publié : prolongé au rythme des 12 derniers mois)"
                       if e.ipc_extrapole else "")
            signe = "+" if e.coef_inflation >= 1 else ""
            st.info(f"**Estimation projetée.** La vente du {date_fr(e.date_vente.isoformat())} est postérieure à la "
                    f"dernière vente connue du modèle ({date_fr(e.date_donnees.isoformat())}) : le prix est estimé au "
                    f"niveau du marché de {base_txt}, puis actualisé avec l'inflation "
                    f"(**{signe}{nombre(100 * (e.coef_inflation - 1), 2)} %**){ipc_txt}.")
        else:
            st.info(f"**Estimation projetée.** La vente du {date_fr(e.date_vente.isoformat())} est postérieure à la "
                    f"dernière vente connue du modèle : le prix est celui du marché de {base_txt}, sans actualisation.")
with c2:
    st.map(pd.DataFrame({"lat": [e.latitude], "lon": [e.longitude]}), zoom=14, size=40, color="#257de0")

st.subheader("Prix estimé selon la surface")
courbe = est.courbe_surface(e)
courbe = courbe[courbe["modele"].isin([est.nom_modele, baseline])]   # modèle servi et baseline
courbe["modele"] = courbe["modele"].map(lambda n: g.NOMS.get(n, n))
courbe["surface_txt"] = courbe["surface"].map(lambda v: f"{nombre(v)} m²")
courbe["prix_txt"] = courbe["prix"].map(euros)
st.altair_chart(g.courbe_surface(courbe, e.surface), use_container_width=True, theme=None)
st.caption("Même adresse, mêmes pièces et dépendances, seule la surface varie (modèle servi et baseline). La "
           "régression linéaire donne une courbe lisse ; les modèles à arbres procèdent par paliers (ils découpent les "
           "surfaces en intervalles appris sur peu de ventes), ce qui explique des sauts locaux.")

st.subheader("Ventes comparables")
base = donnees.base()
comp = base[(base["section"] == e.section) & base["surface_reelle_bati"].between(e.surface * 0.75, e.surface * 1.25)]
comp = comp.sort_values("date_mutation", ascending=False).head(10)
if comp.empty:
    st.caption("Aucune vente d'une surface proche dans cette section.")
else:
    st.dataframe(pd.DataFrame({
        "Date": comp["date_mutation"].dt.strftime("%d/%m/%Y"),
        "Rue": comp["adresse_nom_voie"].map(lambda v: v.title() if isinstance(v, str) else ""),
        "Surface": comp["surface_reelle_bati"].map(lambda s: f"{nombre(s)} m²"),
        "Pièces": comp["nombre_pieces_principales"],
        "Dépendances": comp["nb_dependances"],
        "Prix": comp["valeur_fonciere"].map(euros),
        "Prix au m²": comp["prix_m2"].map(lambda x: f"{nombre(x)} €/m²"),
    }), hide_index=True, use_container_width=True)
    st.caption("Ventes d'appartements de la même section cadastrale, de surface à ±25 %, les plus récentes d'abord "
               "(données DVF nettoyées).")
