import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- Load the Saved Model ---
# Use a try-except block to handle the FileNotFoundError
try:
    with open('rfc_loan_model.pkl', 'rb') as file:
        model = pickle.load(file)
except FileNotFoundError:
    st.error("Model file not found. Please run train_model.py first to create the model file.")
    st.stop() # Stop the app if the model isn't there

# --- App Title and Description ---
st.title('Loan Approval Prediction App 🏦')
st.markdown("Enter your details to find out if your loan application is likely to be approved.")

# --- Create the User Interface in the Sidebar ---
st.sidebar.header('Applicant Details')

def get_user_input():
    """Function to get user input from the sidebar."""
    gender = st.sidebar.selectbox('Gender', ('Male', 'Female'))
    married = st.sidebar.selectbox('Married', ('Yes', 'No'))
    dependents = st.sidebar.selectbox('Dependents', ('0', '1', '2', '3+'))
    education = st.sidebar.selectbox('Education', ('Graduate', 'Not Graduate'))
    self_employed = st.sidebar.selectbox('Self Employed', ('Yes', 'No'))
    credit_history = st.sidebar.selectbox('Credit History Available', ('Yes', 'No'))
    property_area = st.sidebar.selectbox('Property Area', ('Urban', 'Semiurban', 'Rural'))
    
    applicant_income = st.sidebar.number_input('Applicant Income ($)', min_value=0, value=5000)
    coapplicant_income = st.sidebar.number_input('Co-applicant Income ($)', min_value=0, value=1500)
    loan_amount = st.sidebar.number_input('Loan Amount (in thousands $)', min_value=0, value=150)
    loan_amount_term = st.sidebar.number_input('Loan Amount Term (in months)', min_value=0, value=360)
    
    # --- Convert inputs to a DataFrame ---
    # Create a dictionary of the inputs
    input_dict = {
        'Gender': [gender],
        'Married': [married],
        'Dependents': [dependents],
        'Education': [education],
        'Self_Employed': [self_employed],
        'LoanAmount': [loan_amount],
        'Loan_Amount_Term': [loan_amount_term],
        'Credit_History': [credit_history],
        'Property_Area': [property_area],
        'ApplicantIncome': [applicant_income],
        'CoapplicantIncome': [coapplicant_income]
    }
    
    return pd.DataFrame(input_dict)

# Get the user's input
user_input_df = get_user_input()

# --- Preprocess User Input to Match Training Data ---
def preprocess_input(df):
    """Function to preprocess the user input dataframe."""
    processed_df = df.copy()
    
    # Map categorical features to numerical values
    processed_df['Gender'] = processed_df['Gender'].map({'Male': 1, 'Female': 0})
    processed_df['Married'] = processed_df['Married'].map({'Yes': 1, 'No': 0})
    processed_df['Dependents'] = processed_df['Dependents'].map({'0': 0, '1': 1, '2': 2, '3+': 3})
    processed_df['Education'] = processed_df['Education'].map({'Graduate': 0, 'Not Graduate': 1})
    processed_df['Self_Employed'] = processed_df['Self_Employed'].map({'Yes': 1, 'No': 0})
    processed_df['Credit_History'] = processed_df['Credit_History'].map({'Yes': 1.0, 'No': 0.0})
    processed_df['Property_Area'] = processed_df['Property_Area'].map({'Urban': 2, 'Semiurban': 1, 'Rural': 0})
    
    # Feature Engineering (same as in training)
    processed_df['Total_Income'] = processed_df['ApplicantIncome'] + processed_df['CoapplicantIncome']
    processed_df['Total_Income_Log'] = np.log(processed_df['Total_Income'])
    
    # Drop unnecessary columns
    processed_df.drop(columns=['ApplicantIncome', 'CoapplicantIncome', 'Total_Income'], inplace=True)
    
    # Reorder columns to match the model's training order
    # This is a crucial step!
    final_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 
                  'LoanAmount', 'Loan_Amount_Term', 'Credit_History', 'Property_Area',
                  'Total_Income_Log']
    
    return processed_df[final_cols]

# Preprocess the collected user data
processed_user_input = preprocess_input(user_input_df)

# --- Display Prediction ---
st.subheader('Prediction Result')

# Add a predict button
if st.button('Predict Loan Approval'):
    prediction = model.predict(processed_user_input)
    probability = model.predict_proba(processed_user_input)

    if prediction[0] == 1:
        st.success(f'Congratulations! Your loan is likely to be **Approved**. ✅')
        st.write(f'Approval Probability: **{probability[0][1]*100:.2f}%**')
    else:
        st.error(f'Sorry, your loan is likely to be **Rejected**. ❌')
        st.write(f'Approval Probability: **{probability[0][1]*100:.2f}%**')
        
    st.subheader("Your Entered Details:")
    st.write(user_input_df)