

import streamlit as st
import numpy as np
import pandas as pd
import pickle

st.set_page_config(page_title="Multiple Disease Prediction", layout="wide")

# -----------------------------
# Load Models
# -----------------------------
with open("liver_model.pkl", "rb") as f:
    l_model = pickle.load(f)

with open("kidney_model.pkl", "rb") as f:
    k_model = pickle.load(f)

with open("parkinson_model.pkl", "rb") as f:
    p_model = pickle.load(f)

# -----------------------------
# Title
# -----------------------------
st.markdown(
    "<h1 style='text-align:center;'>🩺 Multiple Disease Prediction System</h1>",
    unsafe_allow_html=True
)

st.divider()

# -----------------------------
# Sidebar
# -----------------------------
menu = ["Liver Disease", "Kidney Disease", "Parkinson Disease"]
choice = st.sidebar.selectbox("Select Disease", menu)

# =====================================================
# Liver Disease
# =====================================================

if choice == "Liver Disease":

    st.header("🫁 Liver Disease Prediction")

    df_liver = pd.read_csv("Liver_cleaned_data.csv")
    features = df_liver.drop("Dataset", axis=1).columns
    user_input = []

    for col in features:

        if col == "Gender":
            gender = st.selectbox("Gender", ["Male", "Female"])
            value = 1 if gender == "Male" else 0
        else:
            value = st.number_input(col, value=0.0)

        user_input.append(value)

    if st.button("Predict Liver Disease"):

        data = l_model["scaler"].transform([user_input])
        prediction = l_model["model"].predict(data)[0]

        if prediction == 1:
            st.error("⚠ Liver Disease Detected")
        else:
            st.success("✅ Liver is Healthy")

# =====================================================
# Kidney Disease
# =====================================================

elif choice == "Kidney Disease":

    st.header("🧪 Kidney Disease Prediction")

    df_kidney = pd.read_csv("Kidney_cleaned_data.csv")

    features = df_kidney.drop("classification", axis=1).columns
    encoders = k_model["encoders"]

    user_input = {}

    for col in features:

        if col in encoders:
            value = st.selectbox(col, encoders[col].classes_)
            value = encoders[col].transform([value])[0]
        else:
            value = st.number_input(col, value=0.0)

        user_input[col] = value

    if st.button("Predict Kidney Disease"):

        ordered = [user_input[col] for col in features]

        data = k_model["scaler"].transform([ordered])
        prediction = k_model["model"].predict(data)[0]

        if prediction == 1:
            st.error("⚠ Chronic Kidney Disease Detected")
        else:
            st.success("✅ Kidney is Healthy")

# =====================================================
# Parkinson Disease
# =====================================================

else:

    st.header("🧠 Parkinson Disease Prediction")

    df_park = pd.read_csv("Parkinsion_cleaned_data.csv")
    features = df_park.drop("status", axis=1).columns
    user_input = []

    for col in features:
        value = st.number_input(col, value=0.0)
        user_input.append(value)

    if st.button("Predict Parkinson Disease"):

        data = p_model["scaler"].transform([user_input])
        prediction = p_model["model"].predict(data)[0]

        if prediction == 1:
            st.error("⚠ Parkinson Disease Detected")
        else:
            st.success("✅ Person is Healthy")


        

        