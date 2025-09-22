import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import pickle

# --- 1. Load and Preprocess Data ---
# Load the dataset
data = pd.read_csv("LoanApprovalPrediction.csv")

# Drop Loan_ID
data.drop(['Loan_ID'], axis=1, inplace=True)

# Impute missing values
# Numerical
data['LoanAmount'] = data['LoanAmount'].fillna(data['LoanAmount'].median())
data['Loan_Amount_Term'] = data['Loan_Amount_Term'].fillna(data['Loan_Amount_Term'].median())
data['Credit_History'] = data['Credit_History'].fillna(data['Credit_History'].median())
# Categorical
data['Gender'] = data['Gender'].fillna(data['Gender'].mode()[0])
data['Married'] = data['Married'].fillna(data['Married'].mode()[0])
data['Dependents'] = data['Dependents'].fillna(data['Dependents'].mode()[0])
data['Self_Employed'] = data['Self_Employed'].fillna(data['Self_Employed'].mode()[0])

# --- 2. Feature Engineering & Encoding ---
# Create Total_Income and log transform it
data['Total_Income'] = data['ApplicantIncome'] + data['CoapplicantIncome']
data['Total_Income_Log'] = np.log(data['Total_Income'])

# Drop original income columns
data = data.drop(columns=['ApplicantIncome', 'CoapplicantIncome', 'Total_Income'])

# Label Encode categorical variables
# We need to save the mappings for the app later, but for simplicity here we just transform
le = LabelEncoder()
categorical_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

# --- 3. Prepare for Training ---
# Define features (X) and target (Y)
X = data.drop(columns=['Loan_Status'], axis=1)
Y = data['Loan_Status']

# --- 4. Train the Best Model ---
# Using the best parameters found from GridSearchCV in the previous step
# Note: You can re-run GridSearchCV here or just use the optimal parameters
rfc = RandomForestClassifier(criterion='gini',
                             max_depth=10,
                             min_samples_split=5,
                             n_estimators=100,
                             random_state=42)

# Fit the model on the entire dataset
rfc.fit(X, Y)

# --- 5. Save the Model ---
# Use pickle to save the trained model to a file
with open('rfc_loan_model.pkl', 'wb') as file:
    pickle.dump(rfc, file)

print("Model trained and saved successfully as rfc_loan_model.pkl")