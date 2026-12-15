// ---------------------------------------------------------------
// Estimation immobilière : interactions dynamiques + requête AJAX
// Compatible avec templates/index.html (ids result-*, err-*, etc.)
// ---------------------------------------------------------------

const DEPARTEMENT = "77";   // préfixe de code postal accepté
const CHAMPS_NUMERIQUES = ["surface_reelle_bati", "nombre_pieces_principales", "surface_terrain"];

const formatEuro = new Intl.NumberFormat("fr-FR", {
  style: "currency",
  currency: "EUR",
  maximumFractionDigits: 0,
});

// ---------- Affichage : un seul bloc visible à la fois ----------
function afficherEtat(nom) {
  const blocs = {
    empty: "result-empty",
    loading: "result-loading",
    error: "result-error",
    content: "result-content",
  };
  Object.entries(blocs).forEach(([etat, id]) => {
    document.getElementById(id).hidden = etat !== nom;
  });
}

// ---------- Interaction : le terrain n'existe que pour une maison ----------
function majChampsSelonType() {
  const form = document.getElementById("estimate-form");
  const estMaison = form.elements["type_local"].value === "Maison";
  const champTerrain = document.getElementById("field-terrain");
  const inputTerrain = document.getElementById("surface_terrain");

  champTerrain.hidden = !estMaison;
  inputTerrain.disabled = !estMaison;   // un champ désactivé n'est pas envoyé
  if (!estMaison) inputTerrain.value = "";
}

// ---------- Validation ----------
// Le formulaire a l'attribut novalidate : on déclenche la validation
// native nous-mêmes avec reportValidity() (required, min, max du HTML)
// et on ajoute la règle du code postal.
function formulaireValide() {
  const form = document.getElementById("estimate-form");
  const codePostal = form.elements["code_postal"];
  const valeur = codePostal.value.trim();

  if (!/^\d{5}$/.test(valeur)) {
    codePostal.setCustomValidity("Le code postal comporte 5 chiffres.");
  } else if (!valeur.startsWith(DEPARTEMENT)) {
    codePostal.setCustomValidity("Le modèle couvre uniquement le département " + DEPARTEMENT + ".");
  } else {
    codePostal.setCustomValidity("");
  }
  return form.reportValidity();
}

// ---------- Lecture du formulaire -> objet JSON ----------
function lireFormulaire() {
  const form = document.getElementById("estimate-form");
  const donnees = Object.fromEntries(new FormData(form));

  CHAMPS_NUMERIQUES.forEach((nom) => {
    if (nom in donnees) {
      donnees[nom] = donnees[nom] === "" ? 0 : Number(donnees[nom]);
    }
  });
  donnees.code_postal = donnees.code_postal.trim();
  return donnees;
}

// ---------- Fonction principale : clic sur le bouton ou touche Entrée ----------
async function soumettreEstimation(event) {
  if (event) event.preventDefault();
  if (!formulaireValide()) return;

  const form = document.getElementById("estimate-form");
  const bouton = document.getElementById("submit-btn");
  const donnees = lireFormulaire();

  bouton.disabled = true;
  bouton.textContent = "Estimation en cours…";
  afficherEtat("loading");

  try {
    // Requête AJAX vers la vue Flask main.predict
    const reponse = await fetch(form.dataset.endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(donnees),
    });

    const resultat = await reponse.json().catch(() => ({}));

    if (!reponse.ok) {
      throw new Error(resultat.error || "Le serveur n’a pas pu calculer l’estimation.");
    }
    afficherResultat(resultat, donnees.surface_reelle_bati);
  } catch (erreur) {
    const injoignable = erreur instanceof TypeError;
    document.getElementById("result-error-text").textContent = injoignable
      ? "Connexion impossible avec le serveur. Vérifiez qu’il est démarré."
      : erreur.message;
    afficherEtat("error");
  } finally {
    bouton.disabled = false;
    bouton.textContent = "Estimer le prix";
  }
}

// ---------- Affichage de la réponse de la vue ----------
function afficherResultat(resultat, surface) {
  const prix = Number(resultat.prix_estime);
  if (!Number.isFinite(prix)) {
    throw new Error("La réponse du serveur ne contient pas de prix.");
  }

  document.getElementById("result-price").textContent = formatEuro.format(Math.round(prix));
  document.getElementById("result-m2").textContent =
    "Soit environ " + formatEuro.format(Math.round(prix / surface)) + " le m²";

  // Fourchette facultative : fourchette_basse / fourchette_haute
  const bloc = document.getElementById("result-range");
  const basse = Number(resultat.fourchette_basse);
  const haute = Number(resultat.fourchette_haute);
  if (resultat.fourchette_basse != null && resultat.fourchette_haute != null
      && Number.isFinite(basse) && Number.isFinite(haute) && haute > basse) {
    const position = Math.min(Math.max((prix - basse) / (haute - basse), 0), 1);
    document.getElementById("range-low").textContent = formatEuro.format(Math.round(basse));
    document.getElementById("range-high").textContent = formatEuro.format(Math.round(haute));
    document.getElementById("range-dot").style.left = position * 100 + "%";
    bloc.hidden = false;
  } else {
    bloc.hidden = true;
  }

  // Version du modèle facultative : model_version
  if (resultat.model_version) {
    document.getElementById("result-version").textContent = "Modèle " + resultat.model_version;
  }

  afficherEtat("content");
}

// ---------- Initialisation ----------
document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("estimate-form");

  // Changement Maison / Appartement
  form.querySelectorAll('input[name="type_local"]').forEach((radio) =>
    radio.addEventListener("change", majChampsSelonType)
  );

  // Le bouton est de type "submit" : un clic OU la touche Entrée
  // déclenche l'événement submit, donc la même fonction.
  form.addEventListener("submit", soumettreEstimation);

  majChampsSelonType();
  afficherEtat("empty");
});