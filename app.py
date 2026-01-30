import streamlit as st
import pandas as pd
import numpy as np
import joblib
import math
import string

# --- FEATURE EXTRACTION LOGIC (From your Notebook) ---
def calculate_entropy(password):
    if not password:
        return 0
    prob = [float(password.count(c)) / len(password) for c in set(password)]
    return -sum([p * math.log2(p) for p in prob])

def extract_features(password):
    upper = sum(1 for c in password if c.isupper())
    lower = sum(1 for c in password if c.islower())
    digits = sum(1 for c in password if c.isdigit())
    special = sum(1 for c in password if not c.isalnum())

    features = {
        'num_upper': upper,
        'num_lower': lower,
        'num_digits': digits,
        'num_special': special,
        'has_upper': int(upper > 0),
        'has_lower': int(lower > 0),
        'has_digit': int(digits > 0),
        'has_special': int(special > 0),
        'entropy': calculate_entropy(password)
    }
    return pd.DataFrame([features])

# --- APP CONFIGURATION ---
st.set_page_config(page_title="Password Strength Predictor", page_icon="🔐")

st.title("🔐 Password Strength Classifier")
st.markdown("""
Enter a password below to see how strong it is according to different Machine Learning models.
""")

# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    rf = joblib.load('random_forest_model.pkl')
    lr = joblib.load('logistic_regression_model.pkl')
    dt = joblib.load('decision_tree_model.pkl')
    le = joblib.load('label_encoder.pkl')
    return rf, lr, dt, le

try:
    rf_model, lr_model, dt_model, label_encoder = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}. Ensure .pkl files are in the root directory.")
    st.stop()

# --- USER INPUT ---
password_input = st.text_input("Enter Password", type="password", placeholder="e.g. P@ssw0rd123!")

selected_model = st.selectbox(
    "Choose Model for Prediction",
    ("Random Forest", "Logistic Regression", "Decision Tree")
)

if st.button("Predict Strength"):
    if password_input:
        # Extract features
        features_df = extract_features(password_input)
        
        # Select appropriate model
        if selected_model == "Random Forest":
            model = rf_model
        elif selected_model == "Logistic Regression":
            model = lr_model
        else:
            model = dt_model
        
        # Predict
        prediction_encoded = model.predict(features_df)
        prediction_label = label_encoder.inverse_transform(prediction_encoded)[0]
        
        # Display Result
        st.subheader(f"Result: {prediction_label.upper()}")
        
        if prediction_label.lower() == "strong":
            st.success("This is a very secure password!")
        elif prediction_label.lower() == "moderate":
            st.warning("This password is okay, but could be better.")
        else:
            st.error("This is a weak password. Change it immediately!")
            
        # Show Metrics
        st.write("### Extracted Features:")
        st.dataframe(features_df)
    else:
        st.info("Please enter a password first.")