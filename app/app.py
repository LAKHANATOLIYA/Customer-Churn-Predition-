
"""
Streamlit app for Customer Churn Prediction (Professional Version)
"""
import streamlit as st
import numpy as np
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from model import load_model
from config import MODEL_PATH

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")
st.title("Customer Churn Prediction")
st.markdown("""
This app predicts the likelihood of a customer churning based on their information. Please enter the details below:
""")

model = load_model(MODEL_PATH)



# --- FULL FEATURE INPUTS ---
import pandas as pd
from sklearn.preprocessing import LabelEncoder

gender = st.selectbox("Gender", ["Female", "Male"])
SeniorCitizen = st.selectbox("Senior Citizen", [0, 1])
Partner = st.selectbox("Partner", ["Yes", "No"])
Dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
MultipleLines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
InternetService = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
OnlineSecurity = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
OnlineBackup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
DeviceProtection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
TechSupport = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
StreamingTV = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
StreamingMovies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
Contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
PaperlessBilling = st.selectbox("Paperless Billing", ["Yes", "No"])
PaymentMethod = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, value=50.0)
TotalCharges = st.number_input("Total Charges", min_value=0.0, value=600.0)

def preprocess_input():
    input_dict = {
        'gender': gender,
        'SeniorCitizen': SeniorCitizen,
        'Partner': Partner,
        'Dependents': Dependents,
        'tenure': tenure,
        'PhoneService': PhoneService,
        'MultipleLines': MultipleLines,
        'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity,
        'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection,
        'TechSupport': TechSupport,
        'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies,
        'Contract': Contract,
        'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod,
        'MonthlyCharges': MonthlyCharges,
        'TotalCharges': TotalCharges
    }
    df = pd.DataFrame([input_dict])
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        if col == 'gender':
            le.fit(["Female", "Male"])
        elif col in ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
            le.fit(["Yes", "No"])
        elif col == 'MultipleLines':
            le.fit(["No", "Yes", "No phone service"])
        elif col == 'InternetService':
            le.fit(["DSL", "Fiber optic", "No"])
        elif col in ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']:
            le.fit(["No", "Yes", "No internet service"])
        elif col == 'Contract':
            le.fit(["Month-to-month", "One year", "Two year"])
        elif col == 'PaymentMethod':
            le.fit(["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        df[col] = le.transform(df[col])
    return df

if st.button("Predict"):
    features = preprocess_input()
    # Ensure feature order matches model training
    if hasattr(model, 'feature_names_in_'):
        features = features[model.feature_names_in_]
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0][1]
    if prediction == 1:
        st.error(f"Customer likely to churn (Probability: {proba:.2%})")
    else:
        st.success(f"Customer unlikely to churn (Probability: {proba:.2%})")