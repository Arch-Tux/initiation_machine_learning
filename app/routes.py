from flask import Blueprint, render_template, jsonify

main = Blueprint("main", __name__)

@main.route("/")
def home():
    return render_template("index.html")

@main.route("/predict", methods=["POST"])
def predict():

    # Récupération des données du formulaire
    # surface = request.form.get("surface")
    # juste for test
    surface = 110000
    # Nous ajouterons ici la prédiction ML

    return jsonify({
        "success": True,
        "prix_estime": surface
    })