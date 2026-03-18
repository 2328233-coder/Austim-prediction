import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# --- Configuration ---
st.set_page_config(
    page_title="Disease Prediction App",
    page_icon="🧬"
)

# --- Define the definitive, ordered list of features based on training data ---
# CRUCIAL FIX: Removed 'age_desc' as it was not present in encoders.pkl (meaning it was likely dropped from the trained model's features).
FEATURE_COLS_MODEL = [
    'A1_Score', 'A2_Score', 'A3_Score', 'A4_Score', 'A5_Score', 
    'A6_Score', 'A7_Score', 'A8_Score', 'A9_Score', 'A10_Score', 
    'age', 'gender', 'ethnicity', 'jaundice', 'austim', 
    'contry_of_res', 'used_app_before', 'result', 
    'relation' # Note: 'age_desc' has been removed from this list.
]


# --- 1. Load Model and Encoders (Cached to run only once) ---

@st.cache_resource
def load_assets():
    """Loads the pickled model and encoders, ensuring files exist."""
    encoders_file = 'encoders.pkl'
    model_file = 'best_model.pkl'

    if not all(os.path.exists(f) for f in [encoders_file, model_file]):
        st.error("Error: Required model files are missing.")
        st.error(f"Please ensure '{encoders_file}' and '{model_file}' are in the same directory as app.py.")
        return None, None
    
    try:
        with open(encoders_file, 'rb') as f:
            encoders = pickle.load(f)
        
        with open(model_file, 'rb') as f:
            best_model = pickle.load(f)

        st.success("Model and encoders loaded successfully.")
        return best_model, encoders
    
    except Exception as e:
        st.error(f"An error occurred while loading the assets: {e}")
        return None, None

best_model, encoders = load_assets()

if best_model is None or encoders is None:
    st.stop() # Stop the app if assets couldn't be loaded

# ----------------------------------------------------------------------

# --- 2. Define the Prediction Function ---

def make_prediction(input_df, model, encoders, feature_cols):
    """
    Preprocesses the input data using the loaded encoders and makes a prediction.
    Ensures all inputs are numerically encoded and in the correct order.
    """
    df_processed = input_df.copy()

    # Get list of categorical columns that need Label Encoding (Keys in encoders.pkl)
    categorical_cols_to_encode = list(encoders.keys())

    # 1. Apply Label Encoders to all required categorical columns
    for col in categorical_cols_to_encode:
        # Only process columns that are both in the input and have a corresponding encoder
        if col in df_processed.columns:
            le = encoders[col]
            
            # Function to safely transform the value (prevents string-to-float errors)
            def transform_value(val):
                try:
                    return le.transform([val])[0]
                except ValueError:
                    # Fallback to 0 for unknown classes
                    return 0 

            df_processed[col] = df_processed[col].apply(transform_value)

    # 2. Ensure numerical features (A-scores, age, result) are integers/floats
    numeric_cols = ['age', 'result'] + [f'A{i}_Score' for i in range(1, 11)]
    for col in numeric_cols:
        if col in df_processed.columns:
            # Coerce non-numeric inputs to 0, then convert to integer
            df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce').fillna(0).astype(int)

    # 3. Select the final features in the exact required order (THE KEY FIX)
    try:
        # Select ONLY the features in the FEATURE_COLS_MODEL list, in that precise order.
        X_final = df_processed[feature_cols]
    except KeyError as e:
        st.error(f"Prediction failed: Missing required feature column in the final input data: {e}.")
        return None, None
    
    # --- Prediction ---
    prediction = model.predict(X_final)
    prediction_proba = model.predict_proba(X_final)

    return prediction[0], prediction_proba[0]

# ----------------------------------------------------------------------

# --- 3. Streamlit UI and Input Form ---

st.title("🧬 Autism Spectrum Disorder (ASD) Prediction")
st.markdown("Enter the subject's details below to predict the likelihood of a positive ASD diagnosis (`Class/ASD` = 1).")

# Use st.form to batch inputs
with st.form(key='prediction_form'):
    
    st.subheader("A-Score Section (A1 to A10)")
    # A1-A10 are binary scores (0 or 1)
    col1, col2, col3, col4, col5 = st.columns(5)
    
    a_scores = {}
    for i in range(1, 6):
        with globals()[f'col{i}']:
            a_scores[f'A{i}_Score'] = st.selectbox(f'A{i}', options=[0, 1], index=0, key=f'a{i}')
            a_scores[f'A{i+5}_Score'] = st.selectbox(f'A{i+5}', options=[0, 1], index=0, key=f'a{i+5}')

    st.subheader("Demographic and Health Information")
    
    # Column 1: Age, Gender, Jaundice
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        age = st.number_input('Age (years)', min_value=0, max_value=80, value=25, step=1)
        
        # Gender
        gender_options = encoders.get('gender', pd.Series(['f', 'm'])).classes_.tolist()
        gender_map = {'f': 'Female', 'm': 'Male'}
        gender_display = st.selectbox('Gender', options=gender_options, format_func=lambda x: gender_map.get(x, x))
        
        # Jaundice
        jaundice_options = encoders.get('jaundice', pd.Series(['no', 'yes'])).classes_.tolist()
        jaundice_display = st.selectbox('Jaundice at Birth', options=jaundice_options)

    # Column 2: Ethnicity, Austim, Result
    with col_d2:
        # Ethnicity
        ethnicity_options = encoders.get('ethnicity', pd.Series(['White-European', 'Asian', 'Others'])).classes_.tolist()
        ethnicity_display = st.selectbox('Ethnicity', options=ethnicity_options)
        
        # Austim (Family History)
        austim_options = encoders.get('austim', pd.Series(['no', 'yes'])).classes_.tolist()
        austim_display = st.selectbox('Family History of Autism (austim)', options=austim_options)

        # Result is the raw screening score
        result = st.number_input('Screening Score (Result)', min_value=0.0, max_value=20.0, value=10.0, step=0.01)

    # Full-width: Country, Used App Before, and Relation (The remaining features)
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        # Country of Residence
        country_options = encoders.get('contry_of_res', pd.Series(['United States', 'United Kingdom'])).classes_.tolist()
        contry_of_res_display = st.selectbox('Country of Residence', options=country_options)
    
    with col_f2:
        # Used App Before (Binary)
        used_app_before_options = encoders.get('used_app_before', pd.Series(['no', 'yes'])).classes_.tolist()
        used_app_before_display = st.selectbox('Used Screening App Before', options=used_app_before_options)
        
    with col_f3:
        # Relation
        relation_options = encoders.get('relation', pd.Series(['Self', 'Parent', 'Relative'])).classes_.tolist()
        relation_display = st.selectbox('Relation to Subject', options=relation_options)
    
    st.markdown("---")
    predict_button = st.form_submit_button('✨ Predict Diagnosis')


# --- 4. Prediction Logic and Output ---

if predict_button:
    # 1. Assemble all user inputs into a single dictionary/DataFrame row
    input_data = {
        **a_scores,
        'age': age,
        'gender': gender_display,
        'ethnicity': ethnicity_display,
        'jaundice': jaundice_display,
        'austim': austim_display,
        'contry_of_res': contry_of_res_display,
        'used_app_before': used_app_before_display,
        'result': result,
        'relation': relation_display # Only features in FEATURE_COLS_MODEL are used
    }
    
    # Create DataFrame from the single input row
    input_df = pd.DataFrame([input_data])
    
    # 2. Make Prediction
    prediction, prediction_proba = make_prediction(input_df, best_model, encoders, FEATURE_COLS_MODEL)

    # 3. Display Results
    if prediction is not None:
        
        st.subheader("--- Prediction Result ---")
        
        if prediction == 1:
            st.error("## **Prediction: Positive Diagnosis (ASD)**")
            st.markdown(f"The model predicts the subject is likely **Positive** for Autism Spectrum Disorder.")
            
        else:
            st.success("## **Prediction: Negative Diagnosis**")
            st.markdown(f"The model predicts the subject is likely **Negative** for Autism Spectrum Disorder.")

        st.info(f"**Probability of Positive Diagnosis:** {prediction_proba[1]:.2f} ({(prediction_proba[1]*100):.1f}%)")