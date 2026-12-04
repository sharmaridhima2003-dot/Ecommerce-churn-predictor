import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="E-Commerce Churn Predictor", layout="centered")
st.title("E-Commerce Customer Churn Predictor")
st.write("Adjust customer behavioral metrics below to predict 30-day churn risk.")

artifact = joblib.load("models/xgb_churn_model.pkl")
model = artifact["pipeline"]
defaults = artifact["defaults"]

col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (Months)", 0, 60, 1)
    complain = st.selectbox("Raised Complaint Recently?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    satisfaction = st.slider("Satisfaction Score (1-5)", 1, 5, 3)
    order_cat = st.selectbox("Preferred Order Category", ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"])
    devices = st.slider("Registered Devices", 1, 6, 4)
with col2:
    days_since_last = st.slider("Days Since Last Order", 0, 45, 2)
    cashback = st.number_input("Cashback Amount (₹)", min_value=0.0, max_value=500.0, value=150.0)
    warehouse_dist = st.slider("Warehouse to Home Distance (km)", 5, 40, 15)
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    addresses = st.slider("Number of Addresses", 1, 10, 3)

input_data = defaults.copy()
input_data.update({
    "Tenure": tenure,
    "Complain": complain,
    "SatisfactionScore": satisfaction,
    "PreferedOrderCat": order_cat,
    "MaritalStatus": marital_status,
    "NumberOfDeviceRegistered": devices,
    "NumberOfAddress": addresses,
    "DaySinceLastOrder": days_since_last,
    "CashbackAmount": cashback,
    "WarehouseToHome": warehouse_dist,
    "Cashback_Per_Tenure": cashback / (tenure + 1),
    "Recency_Tenure_Ratio": days_since_last / (tenure + 1),
})

input_df = pd.DataFrame([input_data])

if st.button("Predict Churn Risk"):
    prob = model.predict_proba(input_df)[0][1]
    st.metric("Churn Probability", f"{prob * 100:.1f}%")
    if prob >= 0.50:
        st.error("High Churn Risk — Trigger retention discount and priority support outreach.")
    else:
        st.success("Low Churn Risk — Customer engagement is healthy.")