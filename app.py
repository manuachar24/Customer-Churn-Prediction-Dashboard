import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

h1 {
    text-align: center;
    color: #1f4e79;
}

.stButton>button {
    background-color: #4CAF50;
    color: white;
    font-size: 18px;
    border-radius: 10px;
    height: 3em;
    width: 100%;
}

.stButton>button:hover {
    background-color: #45a049;
}

.sidebar .sidebar-content {
    background-color: #1f4e79;
}

.metric-box {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.1);
    text-align:center;
}

</style>
""", unsafe_allow_html=True)

model = joblib.load("churn_model.pkl")

st.title("📊 Customer Churn Prediction Dashboard")

st.write("Predict whether a telecom customer will **stay or churn** using a Machine Learning model.")

st.sidebar.header("Enter Customer Details")

gender = st.sidebar.selectbox("Gender", ["Male","Female"])
senior = st.sidebar.selectbox("Senior Citizen", [0,1])
partner = st.sidebar.selectbox("Partner", [0,1])
dependents = st.sidebar.selectbox("Dependents", [0,1])

tenure = st.sidebar.slider("Tenure (months)",1,72)

phone_service = st.sidebar.selectbox("Phone Service",[0,1])
multiple_lines = st.sidebar.selectbox("Multiple Lines",[0,1])

internet_service = st.sidebar.selectbox("Internet Service",[0,1,2])
online_security = st.sidebar.selectbox("Online Security",[0,1])
online_backup = st.sidebar.selectbox("Online Backup",[0,1])
device_protection = st.sidebar.selectbox("Device Protection",[0,1])
tech_support = st.sidebar.selectbox("Tech Support",[0,1])

streaming_tv = st.sidebar.selectbox("Streaming TV",[0,1])
streaming_movies = st.sidebar.selectbox("Streaming Movies",[0,1])

contract = st.sidebar.selectbox("Contract",[0,1,2])
paperless = st.sidebar.selectbox("Paperless Billing",[0,1])

payment = st.sidebar.selectbox("Payment Method",[0,1,2,3])

monthly_charges = st.sidebar.number_input("Monthly Charges",0.0,200.0)
total_charges = st.sidebar.number_input("Total Charges",0.0,10000.0)

if gender == "Male":
    gender = 1
else:
    gender = 0


data = pd.DataFrame({
"gender":[gender],
"SeniorCitizen":[senior],
"Partner":[partner],
"Dependents":[dependents],
"tenure":[tenure],
"PhoneService":[phone_service],
"MultipleLines":[multiple_lines],
"InternetService":[internet_service],
"OnlineSecurity":[online_security],
"OnlineBackup":[online_backup],
"DeviceProtection":[device_protection],
"TechSupport":[tech_support],
"StreamingTV":[streaming_tv],
"StreamingMovies":[streaming_movies],
"Contract":[contract],
"PaperlessBilling":[paperless],
"PaymentMethod":[payment],
"MonthlyCharges":[monthly_charges],
"TotalCharges":[total_charges]
})

st.subheader("Customer Input Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Tenure (Months)", tenure)
col2.metric("Monthly Charges", monthly_charges)
col3.metric("Total Charges", total_charges)

if st.button("Predict Churn"):

    prediction = model.predict(data)
    prob = model.predict_proba(data)[0][1]

    st.subheader("🔍 Prediction Result")

    if prediction[0] == 1:
        st.error("⚠ Customer will churn")
    else:
        st.success("✅ Customer will stay")

    st.write("### Churn Probability:", round(prob*100,2), "%")