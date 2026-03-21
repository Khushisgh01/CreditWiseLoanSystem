import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="CreditWise AI", layout="wide")
st.title("🤖 CreditWise: AI Loan Predictor")

@st.cache_data
def load_and_train():
    df = pd.read_csv("loan_approval_data.csv")
    df.columns = df.columns.str.strip() # Remove hidden spaces
    
    # --- DYNAMIC COLUMN DETECTION ---
    # We find the best matching columns so the code doesn't crash
    score_col = next((c for c in df.columns if 'score' in c.lower()), df.columns[0])
    income_col = next((c for c in df.columns if 'income' in c.lower()), df.columns[1])
    edu_col = next((c for c in df.columns if 'education' in c.lower()), df.columns[2])
    status_col = next((c for c in df.columns if 'approved' in c.lower() or 'status' in c.lower()), df.columns[-1])

    df = df.dropna()

    le_edu = LabelEncoder()
    le_status = LabelEncoder()
    
    df['Edu_Enc'] = le_edu.fit_transform(df[edu_col])
    df['Target'] = le_status.fit_transform(df[status_col])
    
    # Train Model
    X = df[[score_col, income_col, 'Edu_Enc']]
    y = df['Target']
    
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    
    return df, model, le_edu, le_status, score_col, income_col, edu_col

try:
    df, model, le_edu, le_status, score_col, income_col, edu_col = load_and_train()

    st.header("🔍 Check New Applicant Eligibility")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        u_score = st.number_input(f"Enter {score_col}", 300, 900, 700)
    with col2:
        u_income = st.number_input(f"Enter {income_col}", 0, 1000000, 50000)
    with col3:
        u_edu = st.selectbox(f"Select {edu_col}", df[edu_col].unique())

    if st.button("Predict Approval Status"):
        edu_encoded = le_edu.transform([u_edu])[0]
        prediction = model.predict([[u_score, u_income, edu_encoded]])
        
        if prediction[0] == 1:
            st.success("✅ Prediction: LOAN APPROVED")
            st.balloons()
        else:
            st.error("❌ Prediction: LOAN REJECTED")

    st.divider()
    st.subheader("Reference Data Preview")
    st.dataframe(df[[score_col, income_col, edu_col]].head())

except Exception as e:
    st.error(f"Error: {e}")
    st.info("Check your CSV column names. The app is looking for columns related to 'income', 'score', and 'education'.")