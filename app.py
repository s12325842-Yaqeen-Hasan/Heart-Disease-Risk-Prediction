from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Heart Risk Review")
st.title("Heart Risk Review")
st.write("Enter a fictional record to see how the model flags it for review.")
st.caption(
    "Classroom demonstration. The model score is uncalibrated "
    "and should not be interpreted as a personal medical probability."
)

@st.cache_resource
def load_bundle():
    path = Path(__file__).with_name("heart_risk_model.joblib")
    return joblib.load(path)

bundle = load_bundle()

# Labels and starting values for one fictional example.
measurements = {
    "age": ("Age (years)", 50),
    "cigsPerDay": ("Cigarettes per day", 0),
    "totChol": ("Total cholesterol", 220),
    "sysBP": ("Systolic blood pressure", 130),
    "diaBP": ("Diastolic blood pressure", 80),
    "BMI": ("Body mass index", 25.0),
    "heartRate": ("Heart rate", 75),
    "glucose": ("Glucose", 85),
}

binary_fields = {
    "currentSmoker": "Current smoker",
    "BPMeds": "Taking blood pressure medication",
    "prevalentStroke": "Previous stroke",
    "prevalentHyp": "Existing hypertension",
    "diabetes": "Diabetes",
}

with st.form("record"):
    left, right = st.columns(2)
    record = {}

    with left:
        st.subheader("Measurements")
        st.caption("Clear a field to use the training median.")
        for key, (label, example) in measurements.items():
            record[key] = st.number_input(label, min_value=type(example)(0), value=example)

    with right:
        st.subheader("Background")
        sex = st.selectbox("Sex recorded in dataset", ["Female", "Male", "Unknown"])
        record["male"] = {"Female": 0, "Male": 1, "Unknown": np.nan}[sex]

        education = st.selectbox("Education code", [1, 2, 3, 4, "Unknown"], index=1)
        record["education"] = np.nan if education == "Unknown" else education

        for key, label in binary_fields.items():
            answer = st.selectbox(label, ["No", "Yes", "Unknown"])
            record[key] = {"No": 0, "Yes": 1, "Unknown": np.nan}[answer]

    submitted = st.form_submit_button("Evaluate record")

if submitted:
    row = pd.DataFrame([record], columns=bundle["features"], dtype=float)
    classes = bundle["pipeline"].classes_.tolist()
    score = bundle["pipeline"].predict_proba(row)[0, classes.index(1)]
    threshold = bundle["threshold"]

    st.subheader("Result")
    st.write("Flagged for review" if score >= threshold else "Below review threshold")
    st.metric("Model score", f"{score:.4f}")
    st.caption(f"Decision threshold: {threshold:.2f}")
