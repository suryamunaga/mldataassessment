import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler

st.title('Phishing Website Detection')
st.write('Detect whether a website is legitimate or a phishing attempt using Machine Learning.')

# Load the best model
@st.cache_resource
def load_model():
    try:
        with open('best_phishing_model.pkl', 'rb') as file:
            model = pickle.load(file)
        return model
    except FileNotFoundError:
        st.error('Error: best_phishing_model.pkl not found. Please ensure the model is trained and saved.')
        return None

# Load scaler if it was used
@st.cache_resource
def load_scaler():
    try:
        with open('scaler.pkl', 'rb') as file:
            scaler = pickle.load(file)
        return scaler
    except FileNotFoundError:
        # Scaler might not be used, so no error for not finding it
        return None

# Load label encoders if they were used
@st.cache_resource
def load_label_encoders():
    try:
        with open('label_encoder.pkl', 'rb') as file:
            label_encoders = pickle.load(file)
        return label_encoders
    except FileNotFoundError:
        # Label encoders might not be used, so no error for not finding them
        return {}

model = load_model()
scaler = load_scaler()
label_encoders = load_label_encoders()

if model is None:
    st.stop()

# Define the features - ensure this matches the training data features
# (Assuming all columns except 'Result' are features, and they are numeric or encoded)
# For simplicity, we'll assume 30 features as per common phishing datasets
feature_names = [
    'having_IP_Address', 'URL_Length', 'Shortining_Service', 'having_At_Symbol',
    'double_slash_redirecting', 'Prefix_Suffix', 'having_Sub_Domain', 'SSLfinal_State',
    'Domain_registeration_length', 'Favicon', 'port', 'HTTPS_token',
    'Request_URL', 'URL_of_Anchor', 'Links_in_tags', 'SFH',
    'Submitting_to_email', 'Abnormal_URL', 'Redirect', 'on_mouseover',
    'RightClick', 'popUpWidnow', 'Iframe', 'age_of_domain',
    'DNSRecord', 'web_traffic', 'Page_Rank', 'Google_Index',
    'Links_pointing_to_page', 'Statistical_report'
]

# Helper function to preprocess input data
def preprocess_input(input_df):
    processed_df = input_df.copy()
    
    # Apply label encoding if label_encoders were loaded
    for col, le in label_encoders.items():
        if col in processed_df.columns:
            # Ensure consistent mapping for unseen data or apply inverse transform if needed
            processed_df[col] = processed_df[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1) # Using -1 for unseen, adjust as appropriate for the model

    # Apply scaling if scaler was loaded
    if scaler is not None:
        try:
            processed_df = pd.DataFrame(scaler.transform(processed_df), columns=processed_df.columns)
        except Exception as e:
            st.error(f"Error applying scaler: {e}. Make sure input features match scaler's training features.")
            return None
    return processed_df

# Prediction function
def make_prediction(input_data):
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)
    return prediction[0], prediction_proba[0]

# Input method selection
input_method = st.radio('Choose input method:', ('Enter values manually', 'Upload CSV file'))

input_data_df = pd.DataFrame(columns=feature_names)

if input_method == 'Enter values manually':
    st.subheader('Enter Website Features')
    input_values = {}
    for feature in feature_names:
        # For demonstration, assuming binary features or numerical features
        # In a real app, you'd tailor input widgets based on feature types
        # Using 0 or 1 as per the remapped target variable
        if 'URL_Length' in feature or 'Domain_registeration_length' in feature or 'age_of_domain' in feature or 'web_traffic' in feature or 'Page_Rank' in feature or 'Links_pointing_to_page' in feature:
            input_values[feature] = st.number_input(f'Enter value for {feature}:', value=0.0)
        else:
            input_values[feature] = st.selectbox(f'Select value for {feature}:', [0, 1]) # Remapped -1 to 0 and 1 to 1
    input_data_df = pd.DataFrame([input_values])
    
    if st.button('Predict'):
        processed_input = preprocess_input(input_data_df)
        if processed_input is not None:
            prediction, proba = make_prediction(processed_input)
            st.subheader('Prediction Result:')
            if prediction == 1:
                st.success(f'The website is likely Legitimate (Confidence: {proba[1]:.2f})')
            else:
                st.warning(f'The website is likely Phishing (Confidence: {proba[0]:.2f})')
            st.write(f'Prediction Probability: {proba}')

elif input_method == 'Upload CSV file':
    st.subheader('Upload CSV file')
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            st.write('Uploaded Data Preview:')
            st.write(uploaded_df.head())

            # Ensure columns match expected features
            if not all(col in uploaded_df.columns for col in feature_names):
                st.error('Error: Uploaded CSV file does not contain all required features.')
            else:
                input_data_df = uploaded_df[feature_names] # Select and reorder columns
                if st.button('Predict from CSV'):
                    processed_input = preprocess_input(input_data_df)
                    if processed_input is not None:
                        predictions = model.predict(processed_input)
                        probabilities = model.predict_proba(processed_input)
                        
                        result_df = uploaded_df.copy()
                        result_df['Prediction'] = np.where(predictions == 1, 'Legitimate', 'Phishing')
                        result_df['Confidence (Phishing)'] = probabilities[:, 0]
                        result_df['Confidence (Legitimate)'] = probabilities[:, 1]
                        
                        st.subheader('Predictions for Uploaded Data:')
                        st.write(result_df[['Prediction', 'Confidence (Phishing)', 'Confidence (Legitimate)']])

        except Exception as e:
            st.error(f'Error reading CSV file: {e}')
