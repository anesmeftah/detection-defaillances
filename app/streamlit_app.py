"""
Démo : prédiction du risque de panne d'une machine.

Lancement (depuis la racine du dépôt) :
    streamlit run app/streamlit_app.py

L'utilisateur saisit les paramètres d'une machine. L'application affiche :
1. la probabilité de panne (meilleur modèle supervisé, choisi dans le notebook 04) ;
2. la décision (panne / pas de panne) avec le seuil réglé sur la validation ;
3. le profil de fonctionnement (cluster K-Means du notebook 05).

Les modèles doivent avoir été créés au préalable en exécutant les notebooks 02 à 05.
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Pour pouvoir importer src/ (le dossier parent de app/)
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from src.data import TYPE_MAPPING, add_physical_features  # noqa: E402

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

# Variables utilisées par K-Means (voir notebook 05)
CLUSTER_FEATURES = ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear"]

# Noms des profils, donnés dans le notebook 05 d'après les moyennes de chaque cluster
CLUSTER_NAMES = {
    0: "Ambiance froide",
    1: "Ambiance chaude",
    2: "Haute vitesse, faible couple",
}


# ---------------------------------------------------------------------------
# 1. Chargement des modèles (une seule fois grâce au cache de Streamlit)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    """Charge le modèle supervisé, ses informations, le K-Means et les profils."""
    best_model = joblib.load(MODELS_DIR / "best_model.joblib")
    best_model_info = joblib.load(MODELS_DIR / "best_model_info.joblib")
    kmeans_pipeline = joblib.load(MODELS_DIR / "kmeans.joblib")
    cluster_profiles = pd.read_csv(RESULTS_DIR / "kmeans_cluster_profiles.csv", index_col="cluster")
    return best_model, best_model_info, kmeans_pipeline, cluster_profiles


best_model, best_model_info, kmeans_pipeline, cluster_profiles = load_models()
threshold = best_model_info["threshold"]

# ---------------------------------------------------------------------------
# 2. Formulaire de saisie
# ---------------------------------------------------------------------------
st.title("Maintenance prédictive : risque de panne")
st.write(
    "Saisissez les mesures de fonctionnement d'une machine. "
    f"Modèle utilisé : **{best_model_info['name']}** "
    f"(seuil de décision : **{threshold}**, réglé sur la validation)."
)

st.sidebar.header("Paramètres de la machine")
product_type = st.sidebar.selectbox("Type de produit (qualité)", ["L", "M", "H"])
air_temperature = st.sidebar.slider("Température de l'air [K]", 295.0, 305.0, 300.0, 0.1)
process_temperature = st.sidebar.slider("Température du process [K]", 305.0, 314.0, 310.0, 0.1)
rotational_speed = st.sidebar.slider("Vitesse de rotation [rpm]", 1150, 2900, 1500, 10)
torque = st.sidebar.slider("Couple [Nm]", 3.0, 77.0, 40.0, 0.5)
tool_wear = st.sidebar.slider("Usure de l'outil [min]", 0, 255, 100, 1)

# Une ligne de données, avec les mêmes noms de colonnes que pour l'entraînement
machine = pd.DataFrame([{
    "type": TYPE_MAPPING[product_type],
    "air_temperature": air_temperature,
    "process_temperature": process_temperature,
    "rotational_speed": rotational_speed,
    "torque": torque,
    "tool_wear": tool_wear,
}])

# Variables physiques : utiles pour l'explication (et pour un modèle à 9 variables)
machine = add_physical_features(machine)

# ---------------------------------------------------------------------------
# 3. Prédiction du risque de panne
# ---------------------------------------------------------------------------
failure_probability = best_model.predict_proba(machine[best_model_info["features"]])[0, 1]
is_failure = failure_probability >= threshold

st.header("1. Risque de panne")
col1, col2 = st.columns(2)
col1.metric("Probabilité de panne", f"{failure_probability:.1%}")
col2.metric("Seuil de décision", f"{threshold:.0%}")

if is_failure:
    st.error("⚠️ Risque de panne : intervention de maintenance recommandée.")
else:
    st.success("✅ Pas de panne prévue avec ces paramètres.")

st.subheader("Variables physiques de cette machine")
st.write(
    "Ces valeurs sont liées aux règles de panne du dataset : "
    "puissance < 3 500 W ou > 9 000 W (panne de puissance), "
    "écart de température < 8,6 K avec vitesse < 1 380 rpm (dissipation thermique), "
    "usure × couple élevé (surcharge, seuil de 11 000 à 13 000 selon le type)."
)
physics_display = pd.DataFrame({
    "Puissance [W]": [round(machine.loc[0, "power"])],
    "Écart de température [K]": [round(machine.loc[0, "temp_diff"], 1)],
    "Usure × couple": [round(machine.loc[0, "strain"])],
})
st.table(physics_display)

# ---------------------------------------------------------------------------
# 4. Profil de fonctionnement (K-Means)
# ---------------------------------------------------------------------------
cluster = int(kmeans_pipeline.predict(machine[CLUSTER_FEATURES])[0])
cluster_failure_rate = cluster_profiles.loc[cluster, "failure_rate"]

st.header("2. Profil de fonctionnement (K-Means)")
st.write(f"Cette machine appartient au profil **{cluster} — {CLUSTER_NAMES.get(cluster, '?')}**.")
st.write(f"Taux de panne observé dans ce profil (train) : **{cluster_failure_rate:.1%}**.")

st.write("Moyennes de chaque profil (train) :")
profiles_display = cluster_profiles.copy()
profiles_display.insert(0, "profil", [CLUSTER_NAMES.get(c, "?") for c in profiles_display.index])
st.dataframe(profiles_display.round(3))

st.caption(
    "Source des données : AI4I 2020 Predictive Maintenance Dataset (UCI), licence CC BY 4.0. "
    "Projet IDS4 Machine Learning."
)
