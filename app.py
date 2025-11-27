import streamlit as st
import joblib
import numpy as np
import pandas as pd

# -----------------------------
# Load model and features
# -----------------------------
NB_CLF = joblib.load("loan_Approval_predict.pkl")
features = joblib.load("features.pkl")   # Should be list of feature names

st.title("🏦 Loan Approval Prediction App")

st.write("Fill in the details below and click *Predict* to see if your loan will be approved.")

# -----------------------------
# Create input fields dynamically
# -----------------------------
user_inputs = {}

for feat in features:
    # You can modify the input type per feature if needed (number, selectbox, etc.)
    user_inputs[feat] = st.number_input(f"{feat}", value=0.0)

# Convert to array
input_array = np.array([list(user_inputs.values())])

# -----------------------------
# Prediction button
# -----------------------------
if st.button("🔍 Predict Loan Approval"):
    prediction = NB_CLF.predict(input_array)[0]

    if prediction == 1:
        st.success("🎉 Loan Approved!")
        st.balloons()   # <-- Balloons animation
    else:
        st.error("❌ Loan Not Approved.")




