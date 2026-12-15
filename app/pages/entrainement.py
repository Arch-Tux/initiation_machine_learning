"""Tableau de bord de l'entraînement : récapitulatif et indicateurs d'une version du modèle."""
import pandas as pd
import streamlit as st

from app import donnees
from app import graphiques as g
from app.format import date_fr, euros, mois_annee, nombre, pct

VARIABLES = {
    "surface_reelle_bati": "Surface", "nombre_pieces_principales": "Pièces", "nb_dependances": "Dépendances",
    "latitude": "Latitude", "longitude": "Longitude", "annee": "Année", "mois": "Mois",
    "prix_m2_ref_section": "Prix au m² de la section", "code_postal": "Code postal",
}
ICONES = {"ok": "✅ ok", "alerte": "⚠️ alerte", "erreur": "❌ erreur"}

st.title("Entraînement du modèle")

registry = donnees.registry()
if not registry["versions"]:
    st.info("Aucun modèle entraîné pour l'instant : lancer `python -m src.pipeline` ou la page « Pipeline et versions ».")
    st.stop()

courant = registry["current"]
versions = [v["version"] for v in reversed(registry["versions"])]
choix = st.selectbox("Version du modèle", versions, index=versions.index(courant) if courant in versions else 0,
                     format_func=lambda v: f"{v} — servie actuellement" if v == courant else v)
m = donnees.metrics(choix)
entree = next(v for v in registry["versions"] if v["version"] == choix)
servi = m["modele_servi"]
autre = next(n for n in m["test"] if n != servi)
ent, d, t = m["entrainement"], m["donnees"], m["test"]
infos_servi = ent["modeles"][servi]

# --- Récapitulatif --------------------------------------------------------------------------------
st.subheader("Récapitulatif de l'entraînement")
with st.container(border=True):
    st.markdown(
        f"Le **{infos_servi['nom']}** (version **{choix}**) a été entraîné le **{date_fr(ent['date_entrainement'])}** "
        f"sur **{nombre(d['nb_train'])} ventes** d'appartements ({mois_annee(d['periode_train'][0])} → "
        f"{mois_annee(d['periode_train'][1])}), puis testé sur **{nombre(d['nb_test'])} ventes** plus récentes "
        f"({mois_annee(d['periode_test'][0])} → {mois_annee(d['periode_test'][1])}). "
        f"Sur ce test, l'erreur médiane est de **{pct(t[servi]['mdape'])}** et "
        f"**{pct(t[servi]['pct_a_20pct'], 0)}** des estimations tombent à ±20 % du prix réel. "
        f"Il a été choisi parce qu'il a le {m.get('critere_selection', 'meilleur RMSE')}."
    )
    final = d.get("modele_servi")
    if final and final.get("refit"):
        st.markdown(
            f"Pour la mise en service, il a ensuite été **réentraîné sur toutes les ventes** "
            f"({nombre(final['nb_lignes'])} ventes, {mois_annee(final['periode'][0])} → "
            f"{mois_annee(final['periode'][1])}), test compris : les indicateurs ci-dessous sont ceux du modèle "
            f"entraîné sans le test, seule mesure honnête de l'erreur sur des ventes jamais vues."
        )
    proj = m.get("projection")
    if proj and proj.get("methode") == "ipc":
        sans = m.get("test_sans_projection", {}).get(servi)
        ecart = f" (RMSE sans actualisation : {euros(sans['rmse'])})" if sans else ""
        st.caption(
            f"Projection dans le temps : au-delà de la dernière vente vue, l'année et le mois sont figés au dernier "
            f"mois connu et le prix est actualisé avec l'inflation (IPC INSEE, série {proj.get('ipc_idbank')}, "
            f"publiée jusqu'à {mois_annee(proj['ipc_dernier_mois'] + '-01')}). Le test est évalué de la même façon"
            f"{ecart}. Estimations possibles jusqu'au {date_fr(proj['date_max_estimation'])}."
        )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ventes d'entraînement", nombre(d["nb_train"]),
              help=f"Du {date_fr(d['periode_train'][0])} au {date_fr(d['periode_train'][1])}")
    c2.metric("Ventes de test", nombre(d["nb_test"]),
              help=f"Du {date_fr(d['periode_test'][0])} au {date_fr(d['periode_test'][1])} (split chronologique)")
    c3.metric("Durée d'entraînement", f"{nombre(infos_servi['duree_entrainement_s'], 1)} s",
              help=f"+ {nombre(infos_servi['duree_validation_croisee_s'], 1)} s de validation croisée ; "
                   f"fichier du modèle : {nombre(infos_servi['taille_fichier_mo'], 1)} Mo")
    c4.metric("Déploiement", "✅ déployée" if entree["deploye"] else "⛔ non déployée",
              help="Porte de déploiement : RMSE pas pire de plus de 5 % que le modèle en prod, sur les "
                   "ventes du test qu'il n'a pas vues.")
    st.caption(f"Porte de déploiement : {m['deploiement']['raison']} · Déclencheur : {entree.get('declencheur', '—')}")

# --- Indicateurs de test ---------------------------------------------------------------------------
st.subheader(f"Indicateurs sur le jeu de test — {infos_servi['nom']}")
ts, ta = t[servi], t[autre]


def indicateur(col, libelle: str, cle: str, texte, decimales: int, unite: str, plus_bas_mieux: bool, aide: str):
    """Valeur du modèle servi, et en dessous l'écart avec la baseline (vert = meilleur, rien si écart nul)."""
    ecart = ts[cle] - ta[cle]
    arrondi = round(ecart, decimales)
    delta = None if arrondi == 0 else f"{'+' if ecart > 0 else ''}{nombre(ecart, decimales)}{unite}"
    col.metric(libelle, texte(ts[cle]), delta, delta_color="inverse" if plus_bas_mieux else "normal", help=aide)


k = st.columns(6)
indicateur(k[0], "RMSE", "rmse", euros, 0, " €", True,
           "Racine de l'erreur quadratique moyenne, en euros : pénalise fortement les grosses erreurs.")
indicateur(k[1], "MAE", "mae", euros, 0, " €", True, "Erreur absolue moyenne, en euros.")
indicateur(k[2], "R²", "r2", lambda v: nombre(v, 3), 3, "", False,
           "Part de la variance du prix expliquée par le modèle (1 = parfait).")
indicateur(k[3], "MAPE", "mape", pct, 1, " pt", True, "Erreur relative moyenne.")
indicateur(k[4], "Erreur médiane", "mdape", pct, 1, " pt", True,
           "Une estimation sur deux est plus proche du prix réel que cette valeur.")
indicateur(k[5], "À ±20 % du prix", "pct_a_20pct", lambda v: pct(v, 0), 1, " pt", False,
           "Part des ventes du test dont le prix prédit est à ±20 % du prix réel.")
st.caption("Sous chaque indicateur : écart avec la baseline (en vert quand le modèle servi fait mieux).")

lignes = []
for nom in (servi, autre):
    cv = ent["modeles"][nom]["validation_croisee"]
    tr = ent["modeles"][nom]["metriques_train"]
    ic = m.get("bootstrap", {}).get("ic95", {}).get(nom, {}).get("rmse")
    lignes.append({
        "Modèle": ent["modeles"][nom]["nom"] + (" (servi)" if nom == servi else ""),
        "RMSE test": euros(t[nom]["rmse"]),
        "IC 95 % RMSE test": f"{euros(ic[0])} – {euros(ic[1])}" if ic else "—",
        "MAE test": euros(t[nom]["mae"]),
        "R² test": nombre(t[nom]["r2"], 3),
        "RMSE validation croisée": f"{euros(cv['moyenne']['rmse'])} ± {euros(cv['ecart_type']['rmse'])}",
        "R² validation croisée": nombre(cv["moyenne"]["r2"], 3),
        "RMSE entraînement": euros(tr["rmse"]),
        "R² entraînement": nombre(tr["r2"], 3),
    })
st.dataframe(pd.DataFrame(lignes), hide_index=True, use_container_width=True)
ecart = m.get("bootstrap", {}).get("ecart_rmse_servi_moins_autre", {}).get(autre)
if ecart:
    st.caption(
        f"Écart de RMSE {infos_servi['nom']} − baseline sur le test : IC 95 % bootstrap "
        f"[{euros(ecart['ic95'][0])} ; {euros(ecart['ic95'][1])}] → "
        f"{'différence significative' if ecart['significatif'] else 'différence non significative'} "
        f"({nombre(m['bootstrap']['tirages'])} tirages). L'écart entre les métriques d'entraînement et de "
        "validation croisée mesure le sur-apprentissage.")

# --- Onglets de détail -----------------------------------------------------------------------------
onglets = st.tabs(["Validation croisée", "Prédit vs réel", "Erreurs par segment", "Importance des variables",
                   "Données et qualité", "Paramètres"])

with onglets[0]:
    plis = []
    for nom, infos in ent["modeles"].items():
        for p in infos["validation_croisee"]["plis"]:
            plis.append({
                "modele": g.NOMS[nom], "pli": p["pli"], "rmse": p["rmse"],
                "periode": f"{mois_annee(p['debut_validation'])} → {mois_annee(p['fin_validation'])}",
                "periode_longue": f"{date_fr(p['debut_validation'])} → {date_fr(p['fin_validation'])}",
                "rmse_txt": euros(p["rmse"]), "mae_txt": euros(p["mae"]), "r2_txt": nombre(p["r2"], 3),
                "nb_train_txt": nombre(p["nb_train"]),
            })
    plis = pd.DataFrame(plis)
    st.altair_chart(g.validation_croisee(plis), use_container_width=True, theme=None)
    st.caption("Validation croisée temporelle (TimeSeriesSplit) sur le jeu d'entraînement : chaque pli entraîne sur "
               "le passé et valide sur la période suivante, comme le vrai test. Un RMSE stable d'un pli à l'autre "
               "indique un modèle robuste dans le temps.")
    with st.expander("Valeurs par pli"):
        st.dataframe(plis.rename(columns={"modele": "Modèle", "pli": "Pli", "periode_longue": "Validation",
                                          "rmse_txt": "RMSE", "mae_txt": "MAE", "r2_txt": "R²",
                                          "nb_train_txt": "Ventes d'entraînement"})
                     [["Modèle", "Pli", "Validation", "Ventes d'entraînement", "RMSE", "MAE", "R²"]],
                     hide_index=True, use_container_width=True)

pred = donnees.predictions(choix)
with onglets[1]:
    nom = st.radio("Modèle", [servi, autre], format_func=lambda n: g.NOMS[n] + (" (servi)" if n == servi else ""),
                   horizontal=True, key="modele_nuage")
    tp = g.table_predictions(pred, f"pred_{nom}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Prix prédit selon le prix réel** (échelles log)")
        st.altair_chart(g.predit_vs_reel(tp), use_container_width=True, theme=None)
        st.caption("Chaque point est une vente du test. Sur la diagonale pointillée, la prédiction est parfaite.")
    with c2:
        st.markdown("**Distribution de l'écart prédit / réel**")
        st.altair_chart(g.histogramme_ecarts(tp), use_container_width=True, theme=None)
        inter = m["intervalle"]
        st.caption(f"Pour le modèle servi, 80 % des ventes du test ont un prix réel compris entre "
                   f"×{nombre(inter['ratio_bas'], 2)} et ×{nombre(inter['ratio_haut'], 2)} le prix prédit : "
                   "c'est la fourchette affichée avec chaque estimation.")
    with st.expander("Les 20 plus grosses erreurs"):
        pire = tp.assign(abs_=tp["ecart_pct"].abs()).nlargest(20, "abs_")
        st.dataframe(pire[["date_txt", "surface_txt", "pieces", "section_txt", "reel_txt", "pred_txt", "ecart_txt"]]
                     .rename(columns={"date_txt": "Date", "surface_txt": "Surface", "pieces": "Pièces",
                                      "section_txt": "Section", "reel_txt": "Prix réel", "pred_txt": "Prix prédit",
                                      "ecart_txt": "Écart"}), hide_index=True, use_container_width=True)

with onglets[2]:
    choix_seg = st.selectbox("Découper le test par", ["Tranche de prix", "Surface", "Nombre de pièces", "Code postal",
                                                      "Mois de vente"])
    if choix_seg == "Tranche de prix":
        cle = g.tranches(pred["valeur_fonciere"], [50_000, 80_000, 120_000, 200_000], "€")
    elif choix_seg == "Surface":
        cle = g.tranches(pred["surface_reelle_bati"], [30, 50, 70, 90, 120], "m²")
    elif choix_seg == "Nombre de pièces":
        p = pred["nombre_pieces_principales"].clip(upper=5)
        cle = pd.Series(pd.Categorical(p.map(lambda x: "5 et +" if x >= 5 else str(x)),
                                       categories=["0", "1", "2", "3", "4", "5 et +"], ordered=True), index=pred.index)
    elif choix_seg == "Code postal":
        cle = pred["code_postal"].astype("category")
    else:
        mois = pred["date_mutation"].dt.strftime("%Y-%m-01")
        ordre = [mois_annee(x) for x in sorted(mois.unique())]
        cle = pd.Series(pd.Categorical(mois.map(mois_annee), categories=ordre, ordered=True), index=pred.index)
    seg = g.segments(pred, cle, [servi, autre])
    st.altair_chart(g.erreurs_par_segment(seg, choix_seg), use_container_width=True, theme=None)
    st.caption("Erreur absolue médiane en % du prix réel. Le biais médian (info-bulle) est positif quand le modèle "
               "surestime.")
    with st.expander("Valeurs"):
        st.dataframe(seg.rename(columns={"segment": choix_seg, "modele": "Modèle", "erreur_txt": "Erreur médiane",
                                         "biais_txt": "Biais médian", "n": "Ventes"})
                     [[choix_seg, "Modèle", "Ventes", "Erreur médiane", "Biais médian"]],
                     hide_index=True, use_container_width=True)
    st.markdown(f"**Carte des erreurs du {infos_servi['nom']}** (ventes du test, survoler un point pour le détail)")
    st.pydeck_chart(g.carte_erreurs(g.table_predictions(pred, f"pred_{servi}")), use_container_width=True)
    st.markdown(g.legende_rampe("Erreur absolue (prix prédit vs prix réel)"), unsafe_allow_html=True)

with onglets[3]:
    perm = []
    for nom, valeurs in m["importances"]["permutation"].items():
        for rang, (var, v) in enumerate(valeurs.items()):
            perm.append({"variable": VARIABLES.get(var, var), "modele": g.NOMS[nom], "valeur": v["moyenne"],
                         "valeur_txt": f"{nombre(v['moyenne'], 4)} ± {nombre(v['ecart_type'], 4)}",
                         "rang": rang if nom == servi else 99})
    perm = pd.DataFrame(perm)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Importance par permutation** (sur le test, les deux modèles)")
        st.altair_chart(g.importances(perm, "Hausse du RMSE (en log) quand la variable est mélangée"),
                        use_container_width=True, theme=None)
        st.caption("On mélange une variable et on mesure combien l'erreur augmente : plus la barre est longue, plus le "
                   "modèle dépend de cette variable.")
    with c2:
        st.markdown("**Importance par impureté** (Random Forest)")
        imp = pd.DataFrame([{"variable": VARIABLES.get(var, var), "modele": g.NOMS["random_forest"], "valeur": v,
                             "valeur_txt": pct(100 * v), "rang": i}
                            for i, (var, v) in enumerate(m["importances"]["impurete_random_forest"].items())])
        st.altair_chart(g.importances(imp, "Part de la réduction d'impureté", pourcentage=True), use_container_width=True, theme=None)
        st.caption("Part de chaque variable dans les découpages des arbres (somme = 100 %).")

with onglets[4]:
    net = d.get("nettoyage", {})
    if net.get("etapes"):
        st.markdown("**Nettoyage des données DVF** (lignes restantes après chaque étape)")
        etapes = pd.DataFrame(net["etapes"])
        etapes["lignes_txt"] = etapes["lignes"].map(nombre)
        etapes["retirees_txt"] = etapes["retirees"].map(nombre)
        st.altair_chart(g.entonnoir(etapes), use_container_width=True, theme=None)
        c1, c2, c3 = st.columns(3)
        c1.metric("Bornes du prix au m² (P1 – P99 du train)",
                  f"{nombre(net['bornes_prix_m2'][0])} – {nombre(net['bornes_prix_m2'][1])} €/m²")
        c2.metric("Prix au m² médian (train)", f"{nombre(net['prix_m2_global_train'])} €/m²")
        c3.metric("Sections cadastrales fiables", f"{net['nb_sections_fiables']} / {net['nb_sections']}",
                  help="Sections avec assez de ventes dans le train pour avoir leur propre prix de référence.")
    q = donnees.qualite(choix)
    if q:
        st.markdown(f"**Contrôles qualité** — statut global : {ICONES.get(q['statut'], q['statut'])}")
        rows = []
        for niveau in ("brut", "traite"):
            for r in q.get(niveau, {}).get("rapports", []):
                for c in r["controles"]:
                    rows.append({"Source": r["source"], "Contrôle": c["controle"], "Statut": ICONES[c["statut"]],
                                 "Valeur": str(c["valeur"]), "Seuil": "" if c["seuil"] is None else str(c["seuil"]),
                                 "Bloquant": "oui" if c["bloquant"] else "non"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.caption("Pas de rapport qualité pour cette version.")

with onglets[5]:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Variables utilisées**")
        st.write(", ".join(VARIABLES.get(v, v) for v in ent["features"]["numeriques"] + ent["features"]["categorielles"]))
        st.markdown("**Cible** : prix de vente " + ("appris en log (retour en euros pour les métriques)"
                                                   if ent["log_target"] else "en euros"))
        st.markdown("**Hyperparamètres**")
        st.json(ent["hyperparametres"], expanded=True)
    with c2:
        st.markdown("**Fichiers du modèle**")
        fichiers = pd.DataFrame([{"Fichier": f.name, "Taille": f"{nombre(f.stat().st_size / 1e6, 2)} Mo"}
                                 for f in sorted(donnees.dossier(choix).iterdir())])
        st.dataframe(fichiers, hide_index=True, use_container_width=True)
        with st.expander("metrics.json complet"):
            st.json(m, expanded=False)
