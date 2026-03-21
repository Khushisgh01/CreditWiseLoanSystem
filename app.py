import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="CreditWise AI", layout="wide")
st.title("🤖 CreditWise: AI Loan Predictor")

@st.cache_data
def load_and_train():
    df = pd.read_csv("loan_approval_data.csv")
    df.columns = df.columns.str.strip()
    
    # Handle missing values simply
    df = df.dropna()

    # Encode Categorical Data (Turning Text into Numbers for AI)
    le = LabelEncoder()
    # Let's encode Education and Loan_Status (Yes/No)
    df['Education_Encoded'] = le.fit_transform(df['Education_Level'])
    df['Status_Encoded'] = le.fit_transform(df['Loan_Approved']) # 1 for Yes, 0 for No
    
    # Define Features (X) and Target (y)
    # Using Credit_Score, Income, and Education to predict
    X = df[['Credit_Score', 'income_annum', 'Education_Encoded']]
    y = df['Status_Encoded']
    
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    
    return df, model, le

try:
    df, model, le = load_and_train()

    # --- INPUT SECTION ---
    st.header("🔍 Check New Applicant Eligibility")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        u_score = st.number_input("Credit Score", 300, 900, 700)
    with col2:
        u_income = st.number_input("Annual Income ($)", 0, 1000000, 50000)
    with col3:
        u_edu = st.selectbox("Education Level", df['Education_Level'].unique())

    if st.button("Predict Approval Status"):
        # Convert user's education choice back to the number the AI understands
        edu_encoded = 1 if u_edu == "Graduate" else 0 
        
        # Make Prediction
        prediction = model.predict([[u_score, u_income, edu_encoded]])
        probability = model.predict_proba([[u_score, u_income, edu_encoded]])[0][1]

        if prediction[0] == 1:
            st.success(f"✅ Approved! Confidence: {probability:.2%}")
            st.balloons()
        else:
            st.error(f"❌ Rejected. Confidence: {1-probability:.2%}")

    # --- VISUALIZATION SECTION ---
    st.divider()
    st.subheader("Data Insights")
    st.dataframe(df.head(5))

except Exception as e:
    st.error(f"Error: {e}")