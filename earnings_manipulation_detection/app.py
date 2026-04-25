import streamlit as st
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import pandas as pd

# ------------------ CONFIG ------------------
st.set_page_config(
    page_title="Fraud Detection Dashboard",
    layout="wide"
)

# ------------------ LOAD ------------------
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")
background = joblib.load("models/background.pkl")

# ------------------ TITLE ------------------
st.markdown("""
    <h1 style='text-align: center;'>🔍 Earnings Manipulation Detection</h1>
    <p style='text-align: center; color: grey;'>
    AI-powered forensic accounting dashboard
    </p>
""", unsafe_allow_html=True)

st.markdown("---")

# ------------------ LAYOUT ------------------
col1, col2 = st.columns([1, 2])

# ------------------ INPUT PANEL ------------------
with col1:
    st.subheader("📥 Input Financial Indicators")

    dsri = st.number_input("DSRI", value=1.0)
    gmi = st.number_input("GMI", value=1.0)
    aqi = st.number_input("AQI", value=1.0)
    sgi = st.number_input("SGI", value=1.0)
    depi = st.number_input("DEPI", value=1.0)
    sgai = st.number_input("SGAI", value=1.0)
    tata = st.number_input("TATA", value=0.0)
    lvgi = st.number_input("LVGI", value=1.0)

    analyze = st.button("🚀 Run Analysis")

# ------------------ OUTPUT PANEL ------------------
with col2:

    if analyze:

        # Prepare input
        features = np.array([[dsri, gmi, aqi, sgi, depi, sgai, tata, lvgi]])
        features_scaled = scaler.transform(features)

        # Prediction
        prob = model.predict_proba(features_scaled)[0][1] * 100

        # Flags
        flags = {
            "Receivables Risk (DSRI)": dsri > 1.2,
            "Margin Risk (GMI)": gmi > 1,
            "Asset Quality Risk (AQI)": aqi > 1,
            "Growth Risk (SGI)": sgi > 1.2,
            "Accrual Risk (TATA)": tata > 0.1,
            "Leverage Risk (LVGI)": lvgi > 1
        }

        risk_score = sum(flags.values()) / len(flags) * 100

        # ------------------ RISK LEVEL ------------------
        if prob < 30:
            risk_level = "🟢 Low Risk"
            color = "green"
        elif prob < 70:
            risk_level = "🟠 Moderate Risk"
            color = "orange"
        else:
            risk_level = "🔴 High Risk"
            color = "red"

        # ------------------ KPI ROW ------------------
        k1, k2, k3 = st.columns(3)

        k1.metric("Fraud Probability", f"{prob:.2f}%")
        k2.metric("Risk Score", f"{risk_score:.2f}%")
        k3.markdown(f"<h3 style='color:{color};'>{risk_level}</h3>", unsafe_allow_html=True)

        st.markdown("---")

        # ------------------ PROGRESS BARS ------------------
        st.subheader("📊 Risk Visualization")

        st.write("Fraud Probability")
        st.progress(int(prob))

        st.write("Rule-Based Risk Score")
        st.progress(int(risk_score))

        # ------------------ FLAGS ------------------
        st.markdown("---")
        st.subheader("🚩 Red Flag Indicators")

        flagged = [k for k, v in flags.items() if v]

        if flagged:
            for f in flagged:
                st.error(f"⚠️ {f}")
        else:
            st.success("No major red flags detected")

        # ------------------ INSIGHT BOX ------------------
        st.markdown("---")
        st.subheader("🧠 Key Insight")

        if prob > 70:
            st.warning("High likelihood of earnings manipulation. Strong indicators of aggressive accounting detected.")
        elif prob > 30:
            st.info("Moderate risk. Some financial indicators suggest potential manipulation.")
        else:
            st.success("Low risk. Financial indicators appear stable.")
        

        # ------------------ SHAP EXPLANATION ------------------
st.markdown("---")
st.subheader("🔍 Model Explanation (SHAP Waterfall)")

# Feature names
feature_names = ['DSRI','GMI','AQI','SGI','DEPI','SGAI','TATA','LVGI']

# Convert input to DataFrame
input_df = pd.DataFrame(features, columns=feature_names)

# Create SHAP explainer
explainer = shap.Explainer(model, background)

# Compute SHAP values
shap_values = explainer(scaler.transform(input_df))

# Plot waterfall
fig, ax = plt.subplots()

shap.plots.waterfall(shap_values[0], show=False)

st.pyplot(fig)