# app.py
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

st.title("🚢 Titanic Survival Prediction System")
st.caption("Educational project — predicts survival based on passenger details.")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "titanic_survival_model.pkl")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}\n"
            "Run: python -m model.model_development (from project root) to generate it."
        )
    payload = joblib.load(MODEL_PATH)
    return payload

payload = load_model()
pipeline = payload["pipeline"]
label_map = payload["label_map"]
selected_features = payload["selected_features"]

st.subheader("Enter Passenger Details")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Pclass", [1, 2, 3], index=2)
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0, step=1.0)

with col2:
    fare = st.number_input("Fare", min_value=0.0, value=32.0, step=1.0)
    embarked = st.selectbox("Embarked", ["C", "Q", "S"], index=2)

# Build input row in correct order
input_df = pd.DataFrame([{
    "Pclass": pclass,
    "Sex": sex,
    "Age": age,
    "Fare": fare,
    "Embarked": embarked
}])[selected_features]

if st.button("Predict Survival", type="primary"):
    pred = int(pipeline.predict(input_df)[0])
    st.success(f"Prediction: **{label_map[pred]}**")
