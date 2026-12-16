"""Pipeline et versions : registre des modèles, dépôt d'un lot, bouton « Relancer le pipeline », historique."""
import subprocess
import sys

import pandas as pd
import streamlit as st

from app import donnees
from app import graphiques as g
from app.format import date_fr, euros, nombre, pct
from src.config import ROOT, chemin
from src.preprocess import lire_csv
from src.quality import check_raw

CFG = donnees.CFG
st.title("Pipeline et versions")

# --- Registre des versions -------------------------------------------------------------------------
registry = donnees.registry()
st.subheader("Versions du modèle")
if registry["versions"]:
    lignes = []
    for v in registry["versions"]:
        statut = "servie" if v["version"] == registry["current"] else ("déployée" if v["deploye"] else "non déployée")
        lignes.append({
            "version": v["version"], "date_txt": date_fr(v["date"]), "rmse": v["metriques_test"]["rmse"],
            "rmse_txt": euros(v["metriques_test"]["rmse"]), "statut": statut, "decision": v["decision"],
            "Modèle": g.NOMS.get(v["modele_servi"], v["modele_servi"]), "MAE": euros(v["metriques_test"]["mae"]),
            "R²": nombre(v["metriques_test"]["r2"], 3), "MAPE": pct(v["metriques_test"]["mape"]),
            "Erreur médiane": pct(v["metriques_test"]["mdape"]) if "mdape" in v["metriques_test"] else "—",
            "Erreur médiane (cœur)": pct(v["metriques_test"]["mdape_coeur"])
            if "mdape_coeur" in v["metriques_test"] else "—",
            "Ventes (train / test)": f"{nombre(v['nb_train'])} / {nombre(v['nb_test'])}",
            "Données jusqu'au": date_fr(v["periode"][1]), "Déclencheur": v.get("declencheur", "—"),
        })
    table = pd.DataFrame(lignes)
    st.dataframe(table.rename(columns={"version": "Version", "date_txt": "Date", "rmse_txt": "RMSE test",
                                       "statut": "Statut", "decision": "Décision"})
                 [["Version", "Statut", "Date", "Déclencheur", "Modèle", "Erreur médiane", "Erreur médiane (cœur)",
                   "RMSE test", "MAE", "R²", "MAPE",
                   "Ventes (train / test)", "Données jusqu'au", "Décision"]].iloc[::-1],
                 hide_index=True, use_container_width=True)
    if len(table) > 1:
        st.altair_chart(g.evolution_versions(table), use_container_width=True, theme=None)
        st.caption("Chaque version est évaluée sur le test de son propre run (les 6 derniers mois des données "
                   "disponibles) ; la porte de déploiement compare les modèles sur les mêmes ventes.")
else:
    st.info("Aucune version : lancer le pipeline ci-dessous.")

# --- Déposer un lot ---------------------------------------------------------------------------------
st.subheader("Nouvelles données")
incoming = chemin(CFG["data"]["incoming_dir"])
c1, c2 = st.columns([3, 2])
with c1:
    fichier = st.file_uploader("Déposer un lot CSV au format DVF géolocalisé (commune 87085)", type="csv")
    if fichier is not None and st.button("Ajouter ce lot à data/incoming/"):
        dest = incoming / fichier.name
        dest.write_bytes(fichier.getvalue())
        rapport = check_raw(lire_csv(dest), CFG, fichier.name)
        erreurs = [c["controle"] for c in rapport["controles"] if c["statut"] == "erreur"]
        if erreurs:
            st.warning(f"Lot déposé, mais il ne passera pas la porte de qualité : {', '.join(erreurs)}.")
        else:
            st.success(f"Lot déposé ({nombre(rapport['nb_lignes'])} lignes, "
                       f"{nombre(rapport['nb_ventes_appartements'])} ventes d'appartements).")
with c2:
    lots = sorted(incoming.glob("*.csv"))
    st.markdown("**Lots en attente dans `data/incoming/`**")
    if lots:
        for lot in lots:
            st.markdown(f"- `{lot.name}` ({nombre(lot.stat().st_size / 1e3)} ko)")
    else:
        st.caption("Aucun lot en attente.")
    archives = sorted(chemin(CFG["data"]["archive_dir"]).glob("*.csv"))
    st.caption(f"{len(archives)} lot(s) déjà traité(s) dans `data/archive/`.")

# --- Relancer le pipeline ---------------------------------------------------------------------------
st.subheader("Relancer le pipeline")
st.markdown("Enchaîne sans intervention : qualité → prétraitement → entraînement → évaluation → nouvelle version "
            "→ mise en service si la porte de déploiement est franchie.")
force = st.checkbox("Réentraîner même sans nouveau lot", value=False)
if st.button("Relancer le pipeline", type="primary", icon=":material/play_arrow:"):
    commande = [sys.executable, "-m", "src.pipeline", "--declencheur", "app"] + (["--force"] if force else [])
    sortie = []
    with st.status("Pipeline en cours…", expanded=True) as statut:
        zone = st.empty()
        proc = subprocess.Popen(commande, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for ligne in proc.stdout:
            sortie.append(ligne.rstrip())
            zone.code("\n".join(sortie[-25:]), language="log")
        code = proc.wait()
        if code == 0:
            statut.update(label="Pipeline terminé", state="complete")
        else:
            statut.update(label="Le pipeline a échoué (voir le log)", state="error")
    st.session_state["dernier_run_app"] = "\n".join(sortie)
    st.rerun()

if st.session_state.get("dernier_run_app"):
    dernier = donnees.historique()[-1:] or [{}]
    texte = dernier[0].get("statut", "")
    st.info(f"Dernier run lancé depuis l'app : **{texte or 'rien à faire'}** — version servie : "
            f"**{donnees.registry()['current']}**.")
    with st.expander("Sortie du run"):
        st.code(st.session_state["dernier_run_app"], language="log")

# --- Historique des runs ----------------------------------------------------------------------------
st.subheader("Historique des runs")
runs = donnees.historique()
if runs:
    st.dataframe(pd.DataFrame([{
        "Date": date_fr(r["run"]), "Déclencheur": r["declencheur"], "Lots": ", ".join(r["lots"]) or "—",
        "Statut": {"déployé": "✅ déployé", "non déployé": "⛔ non déployé", "échec": "❌ échec"}.get(r["statut"],
                                                                                                   r["statut"]),
        "Version créée": r.get("version") or "—", "Version servie après": r.get("version_apres") or "—",
        "Durée": f"{nombre(r['duree_s'], 1)} s", "Erreur": r.get("erreur", ""),
    } for r in reversed(runs)]), hide_index=True, use_container_width=True)
    dernier = runs[-1]
    if dernier["etapes"]:
        st.markdown(f"**Durée des étapes du dernier run** ({date_fr(dernier['run'])})")
        etapes = pd.DataFrame(dernier["etapes"])
        etapes["duree_txt"] = etapes["duree_s"].map(lambda x: f"{nombre(x, 2)} s")
        st.altair_chart(g.durees_etapes(etapes), use_container_width=True, theme=None)
    with st.expander("Log du dernier run (reports/pipeline_last.log)"):
        st.code(donnees.dernier_log() or "(vide)", language="log")
else:
    st.caption("Aucun run enregistré.")
