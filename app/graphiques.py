"""Graphiques Altair du tableau de bord.

Règles suivies (palette validée, voir README) : la couleur suit le modèle, jamais son rang (bleu = Random Forest,
orange = baseline, aqua = moyenne, violet = XGBoost, magenta foncé = LightGBM, vert foncé = arbre de décision).
Six couleurs ne se distinguent pas toutes deux à deux (validateur, toutes paires) : un graphique ne compare que deux
modèles, le modèle servi et la baseline, et chaque couleur a été validée face à l'orange de la baseline. Les autres
modèles sont dans les tableaux. Un seul axe des ordonnées par graphique, traits fins, info-bulle au survol, grille
discrète, et un tableau des valeurs à côté de chaque graphique.
"""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk

from app.format import euros, nombre, pct
from src.modeles import NOMS

BLEU, ORANGE = "#257de0", "#f47230"
# Palette catégorielle validée, ordre fixe : chaque modèle garde sa couleur d'une version à l'autre
COULEURS = {
    NOMS["random_forest"]: BLEU, NOMS["linear_regression"]: ORANGE, NOMS["moyenne"]: "#00b894",
    NOMS["xgboost"]: "#6a4ce2", NOMS["lightgbm"]: "#b8336a", NOMS["decision_tree"]: "#006c10",
}
ENCRE_2, GRILLE, AXE, NEUTRE = "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
RAMPE_BLEUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
POLICE = "system-ui, -apple-system, 'Segoe UI', sans-serif"
# Format français des axes (Vega ne connaît que la virgule comme séparateur de milliers)
LABEL_EUROS = "replace(format(datum.value, ',.0f'), regexp(',', 'g'), ' ') + ' €'"
LABEL_ENTIER = "replace(format(datum.value, ',.0f'), regexp(',', 'g'), ' ')"


def echelle_modeles(presents=None) -> alt.Scale:
    """Couleur fixe par modèle ; domaine limité aux modèles présents (la légende ne liste que ceux-là)."""
    noms = [n for n in COULEURS if presents is None or n in set(presents)]
    return alt.Scale(domain=noms, range=[COULEURS[n] for n in noms])


def style(chart: alt.Chart, hauteur: int = 320) -> alt.Chart:
    return (
        chart.properties(height=hauteur)
        .configure(font=POLICE, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(gridColor=GRILLE, domainColor=AXE, tickColor=AXE, labelColor=ENCRE_2,
                        titleColor=ENCRE_2, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
        .configure_legend(labelColor=ENCRE_2, titleColor=ENCRE_2, orient="top", labelFontSize=12,
                          title=None, symbolStrokeWidth=2)
    )


def validation_croisee(plis: pd.DataFrame) -> alt.Chart:
    """RMSE de chaque pli de la validation croisée temporelle, pour les deux modèles."""
    base = alt.Chart(plis).encode(
        x=alt.X("periode:N", sort=None, title="Période de validation du pli", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rmse:Q", title="RMSE", scale=alt.Scale(zero=False, nice=True),
                axis=alt.Axis(labelExpr=LABEL_EUROS, tickCount=5)),
        color=alt.Color("modele:N", scale=echelle_modeles(plis["modele"])),
    )
    lignes = base.mark_line(strokeWidth=2)
    points = base.mark_point(filled=True, size=80, opacity=1, stroke="white", strokeWidth=2).encode(
        tooltip=[alt.Tooltip("modele:N", title="Modèle"), alt.Tooltip("pli:N", title="Pli"),
                 alt.Tooltip("periode_longue:N", title="Validation"), alt.Tooltip("rmse_txt:N", title="RMSE"),
                 alt.Tooltip("mae_txt:N", title="MAE"), alt.Tooltip("r2_txt:N", title="R²"),
                 alt.Tooltip("nb_train_txt:N", title="Ventes d'entraînement")])
    return style(lignes + points, 300)


def predit_vs_reel(df: pd.DataFrame) -> alt.Chart:
    """Nuage prix prédit / prix réel (échelles log), avec la diagonale « prédiction parfaite »."""
    bornes = [float(min(df["reel"].min(), df["pred"].min())), float(max(df["reel"].max(), df["pred"].max()))]
    log = alt.Scale(type="log", domain=bornes, nice=False)
    graduations = [v for v in (10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000)
                   if bornes[0] <= v <= bornes[1]]
    diagonale = alt.Chart(pd.DataFrame({"x": bornes, "y": bornes})).mark_line(
        color=NEUTRE, strokeDash=[4, 4], strokeWidth=1.5).encode(x="x:Q", y="y:Q")
    points = alt.Chart(df).mark_circle(size=36, opacity=0.55, color=BLEU, stroke="white", strokeWidth=0.5).encode(
        x=alt.X("reel:Q", scale=log, title="Prix de vente réel",
                axis=alt.Axis(labelExpr=LABEL_EUROS, values=graduations)),
        y=alt.Y("pred:Q", scale=log, title="Prix prédit", axis=alt.Axis(labelExpr=LABEL_EUROS, values=graduations)),
        tooltip=[alt.Tooltip("date_txt:N", title="Date"), alt.Tooltip("surface_txt:N", title="Surface"),
                 alt.Tooltip("pieces:Q", title="Pièces"), alt.Tooltip("section_txt:N", title="Section"),
                 alt.Tooltip("reel_txt:N", title="Prix réel"), alt.Tooltip("pred_txt:N", title="Prix prédit"),
                 alt.Tooltip("ecart_txt:N", title="Écart")])
    return style(diagonale + points, 380)


def histogramme_ecarts(df: pd.DataFrame) -> alt.Chart:
    """Distribution de l'écart relatif (prédit / réel − 1), en %."""
    d = df.assign(ecart=df["ecart_pct"].clip(-80, 150))
    barres = alt.Chart(d).mark_bar(color=BLEU, cornerRadiusTopLeft=3, cornerRadiusTopRight=3, binSpacing=2).encode(
        x=alt.X("ecart:Q", bin=alt.Bin(step=5), title="Écart prédit / réel (%, borné à −80 / +150)",
                axis=alt.Axis(values=list(range(-80, 151, 20)))),
        y=alt.Y("count():Q", title="Nombre de ventes"),
        tooltip=[alt.Tooltip("ecart:Q", bin=alt.Bin(step=5), title="Écart (%)"),
                 alt.Tooltip("count():Q", title="Ventes")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=ENCRE_2, strokeWidth=1.5).encode(x="x:Q")
    return style(barres + zero, 380)


def erreurs_par_segment(seg: pd.DataFrame, titre_x: str) -> alt.Chart:
    """Erreur absolue médiane (%) par segment, barres groupées par modèle."""
    chart = alt.Chart(seg).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("segment:N", sort=None, title=titre_x, axis=alt.Axis(labelAngle=0),
                scale=alt.Scale(paddingInner=0.25)),
        xOffset=alt.XOffset("modele:N", scale=alt.Scale(paddingInner=0.06)),
        y=alt.Y("erreur:Q", title="Erreur absolue médiane (%)"),
        color=alt.Color("modele:N", scale=echelle_modeles(seg["modele"])),
        tooltip=[alt.Tooltip("segment:N", title=titre_x), alt.Tooltip("modele:N", title="Modèle"),
                 alt.Tooltip("erreur_txt:N", title="Erreur médiane"), alt.Tooltip("biais_txt:N", title="Biais médian"),
                 alt.Tooltip("n:Q", title="Ventes")])
    return style(chart, 320)


def _couleur_rampe(valeur: float, vmax: float) -> list[int]:
    """Couleur RGB interpolée sur la rampe bleue (clair = faible, foncé = fort)."""
    rampe = [tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in RAMPE_BLEUE[1:]]
    x = min(max(valeur / vmax, 0.0), 1.0) * (len(rampe) - 1)
    i = min(int(x), len(rampe) - 2)
    t = x - i
    return [round(a + (b - a) * t) for a, b in zip(rampe[i], rampe[i + 1])] + [220]


def carte_erreurs(df: pd.DataFrame, vmax: float = 50.0) -> pdk.Deck:
    """Ventes du test sur fond de carte, colorées par l'erreur absolue (plus foncé = pire)."""
    d = df.copy()
    d["couleur"] = d["erreur_abs"].map(lambda v: _couleur_rampe(v, vmax))
    couche = pdk.Layer("ScatterplotLayer", d, get_position="[longitude, latitude]", get_fill_color="couleur",
                       get_radius=45, radius_min_pixels=3, radius_max_pixels=9, stroked=True,
                       get_line_color=[255, 255, 255, 200], line_width_min_pixels=1, pickable=True)
    vue = pdk.ViewState(latitude=float(d["latitude"].median()), longitude=float(d["longitude"].median()), zoom=12.4)
    info = {"html": "<b>Section {section_txt}</b><br/>{surface_txt} · réel {reel_txt}<br/>"
                    "prédit {pred_txt} ({ecart_txt})",
            "style": {"fontSize": "12px"}}
    return pdk.Deck(layers=[couche], initial_view_state=vue, tooltip=info, map_provider="carto", map_style="light")


def legende_rampe(titre: str, vmax: float = 50.0) -> str:
    """Légende HTML de la rampe bleue de la carte."""
    degrade = ", ".join(RAMPE_BLEUE[1:])
    return (f"<div style='font-size:12px;color:{ENCRE_2}'>{titre}<div style='display:flex;align-items:center;"
            f"gap:8px;margin-top:4px'><span>0 %</span><span style='display:inline-block;width:180px;height:10px;"
            f"border-radius:2px;background:linear-gradient(90deg, {degrade})'></span>"
            f"<span>≥ {vmax:.0f} %</span></div></div>")


def importances(df: pd.DataFrame, titre_x: str, pourcentage: bool = False) -> alt.Chart:
    """Barres horizontales groupées par modèle (variables triées par importance pour le modèle servi).

    Avec un seul modèle, pas de légende (une seule série)."""
    ordre = df.sort_values("rang")["variable"].drop_duplicates().tolist()
    legende = alt.Legend() if df["modele"].nunique() > 1 else None
    chart = alt.Chart(df).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y=alt.Y("variable:N", sort=ordre, title=None, scale=alt.Scale(paddingInner=0.25)),
        yOffset=alt.YOffset("modele:N", scale=alt.Scale(paddingInner=0.06)),
        # Une importance par permutation légèrement négative veut dire « aucun apport » : l'axe part de 0.
        x=alt.X("valeur:Q", title=titre_x, scale=alt.Scale(domainMin=0, clamp=True, nice=True),
                axis=alt.Axis(labelExpr="format(datum.value * 100, '.0f') + ' %'") if pourcentage
                else alt.Axis(labelExpr="replace(format(datum.value, '.2f'), '.', ',')")),
        color=alt.Color("modele:N", scale=echelle_modeles(df["modele"]), legend=legende),
        tooltip=[alt.Tooltip("variable:N", title="Variable"), alt.Tooltip("modele:N", title="Modèle"),
                 alt.Tooltip("valeur_txt:N", title="Importance")])
    return style(chart, max(260, 46 * len(ordre)))


def entonnoir(etapes: pd.DataFrame) -> alt.Chart:
    """Lignes restantes après chaque étape du nettoyage."""
    base = alt.Chart(etapes).encode(
        y=alt.Y("etape:N", sort=None, title=None, axis=alt.Axis(labelLimit=420)),
        x=alt.X("lignes:Q", title="Lignes restantes", axis=alt.Axis(labelExpr=LABEL_ENTIER),
                scale=alt.Scale(domain=[0, float(etapes["lignes"].max()) * 1.12])),
    )
    barres = base.mark_bar(color=BLEU, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        tooltip=[alt.Tooltip("etape:N", title="Étape"), alt.Tooltip("lignes_txt:N", title="Lignes restantes"),
                 alt.Tooltip("retirees_txt:N", title="Lignes retirées")])
    textes = base.mark_text(align="left", dx=6, color=ENCRE_2, fontSize=12).encode(text="lignes_txt:N")
    return style(barres + textes, 34 * len(etapes) + 40)


def evolution_versions(df: pd.DataFrame) -> alt.Chart:
    """RMSE de test de chaque version (un seul indicateur, un seul axe)."""
    base = alt.Chart(df).encode(
        x=alt.X("version:N", sort=None, title="Version", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rmse:Q", title="RMSE de test", scale=alt.Scale(zero=False),
                axis=alt.Axis(labelExpr=LABEL_EUROS, tickCount=5)),
    )
    ligne = base.mark_line(color=BLEU, strokeWidth=2)
    statuts = ["servie", "déployée", "non déployée"]
    points = base.mark_point(filled=True, opacity=1, color=BLEU, stroke="white", strokeWidth=1.5).encode(
        shape=alt.Shape("statut:N", title=None, scale=alt.Scale(domain=statuts, range=["diamond", "circle", "cross"])),
        # le losange paraît plus petit qu'un rond de même aire : on le grossit (légende fusionnée avec la forme)
        size=alt.Size("statut:N", title=None, scale=alt.Scale(domain=statuts, range=[420, 150, 200])),
        tooltip=[alt.Tooltip("version:N", title="Version"), alt.Tooltip("date_txt:N", title="Date"),
                 alt.Tooltip("rmse_txt:N", title="RMSE"), alt.Tooltip("statut:N", title="Statut"),
                 alt.Tooltip("decision:N", title="Décision")])
    return style(ligne + points, 280)


def courbe_surface(df: pd.DataFrame, surface: float) -> alt.Chart:
    """Prix estimé selon la surface pour chaque modèle, à la même adresse (survol : point + info-bulle)."""
    survol = alt.selection_point(fields=["surface"], nearest=True, on="pointerover", empty=False,
                                 clear="pointerout")
    base = alt.Chart(df).encode(
        x=alt.X("surface:Q", title="Surface (m²)", scale=alt.Scale(zero=False, nice=False)),
        y=alt.Y("prix:Q", title="Prix estimé", scale=alt.Scale(zero=False),
                axis=alt.Axis(labelExpr=LABEL_EUROS, tickCount=5)),
        color=alt.Color("modele:N", scale=echelle_modeles(df["modele"])),
    )
    lignes = base.mark_line(strokeWidth=2)
    points = base.mark_point(filled=True, size=80, stroke="white", strokeWidth=2).encode(
        opacity=alt.condition(survol, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("modele:N", title="Modèle"), alt.Tooltip("surface_txt:N", title="Surface"),
                 alt.Tooltip("prix_txt:N", title="Prix estimé")]).add_params(survol)
    curseur = alt.Chart(df).mark_rule(color=AXE).encode(x="surface:Q").transform_filter(survol)
    votre_bien = alt.Chart(pd.DataFrame({"surface": [surface], "texte": ["votre bien"]})).encode(x="surface:Q")
    repere = votre_bien.mark_rule(color=ENCRE_2, strokeDash=[4, 4], strokeWidth=1.5)
    etiquette = votre_bien.mark_text(align="left", dx=4, dy=-6, color=ENCRE_2, fontSize=11).encode(
        text="texte:N", y=alt.value(0))
    return style(lignes + curseur + points + repere + etiquette, 300)


def durees_etapes(df: pd.DataFrame) -> alt.Chart:
    chart = alt.Chart(df).mark_bar(color=BLEU, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y=alt.Y("etape:N", sort=None, title=None, axis=alt.Axis(labelLimit=360)),
        x=alt.X("duree_s:Q", title="Durée (s)", axis=alt.Axis(labelExpr="replace(format(datum.value, '~g'), '.', ',')")),
        tooltip=[alt.Tooltip("etape:N", title="Étape"), alt.Tooltip("duree_txt:N", title="Durée"),
                 alt.Tooltip("statut:N", title="Statut")])
    return style(chart, 30 * len(df) + 40)


# --- Préparation des données des graphiques -------------------------------------------------------

def table_predictions(pred: pd.DataFrame, colonne: str) -> pd.DataFrame:
    """Colonnes texte pour les info-bulles (format français)."""
    d = pd.DataFrame({
        "reel": pred["valeur_fonciere"], "pred": pred[colonne],
        "pieces": pred["nombre_pieces_principales"], "latitude": pred["latitude"], "longitude": pred["longitude"],
    })
    d["ecart_pct"] = 100 * (d["pred"] / d["reel"] - 1)
    d["erreur_abs"] = d["ecart_pct"].abs()
    d["date_txt"] = pred["date_mutation"].dt.strftime("%d/%m/%Y")
    d["surface_txt"] = pred["surface_reelle_bati"].map(lambda s: f"{nombre(s)} m²")
    d["section_txt"] = pred["section"].str[-2:] + " (" + pred["code_postal"] + ")"
    d["reel_txt"] = d["reel"].map(euros)
    d["pred_txt"] = d["pred"].map(euros)
    d["ecart_txt"] = d["ecart_pct"].map(lambda x: ("+" if x > 0 else "") + pct(x))
    return d


def segments(pred: pd.DataFrame, cle: pd.Series, modeles: list[str]) -> pd.DataFrame:
    lignes = []
    for m in modeles:
        rel = pred[f"pred_{m}"] / pred["valeur_fonciere"] - 1
        g = pd.DataFrame({"segment": cle, "abs": rel.abs() * 100, "rel": rel * 100}).groupby(
            "segment", observed=True, sort=True)
        for seg, grp in g:
            lignes.append({"segment": str(seg), "modele": NOMS.get(m, m), "erreur": float(grp["abs"].median()),
                           "biais": float(grp["rel"].median()), "n": int(len(grp))})
    d = pd.DataFrame(lignes)
    d["erreur_txt"] = d["erreur"].map(pct)
    d["biais_txt"] = d["biais"].map(lambda x: ("+" if x > 0 else "") + pct(x))
    return d


def tranches(serie: pd.Series, bornes: list[float], unite: str) -> pd.Series:
    """Découpe en tranches lisibles : « < 50 000 € », « 50 000 – 80 000 € », « ≥ 150 000 € »."""
    etiquettes = [f"< {nombre(bornes[0])} {unite}"]
    etiquettes += [f"{nombre(a)} – {nombre(b)} {unite}" for a, b in zip(bornes[:-1], bornes[1:])]
    etiquettes.append(f"≥ {nombre(bornes[-1])} {unite}")
    return pd.cut(serie, [-np.inf, *bornes, np.inf], labels=etiquettes, right=False)
