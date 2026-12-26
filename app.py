import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Telco Churn Risk Calculator", page_icon="📡", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

st.title("📡 Telecom Customer Churn & Retention Engine")
st.write("Enter customer information to estimate churn risk and support retention decisions.")

with st.form("customer_form"):
    st.subheader("Customer profile")
    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with c2:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
        backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
        protection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])

    with c3:
        support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
        tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
        movies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ])

    c4, c5 = st.columns(2)
    with c4:
        monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=300.0, value=70.0, step=1.0)
    with c5:
        total = st.number_input("Total Charges ($)", min_value=0.0, max_value=20000.0, value=float(monthly * tenure), step=10.0)

    submitted = st.form_submit_button("Calculate Churn Risk", use_container_width=True)

if submitted:
    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    probability = float(model.predict_proba(customer)[0][1])
    prediction = int(probability >= 0.5)

    st.subheader("Prediction result")
    st.metric("Estimated churn probability", f"{probability * 100:.1f}%")
    st.progress(min(max(probability, 0.0), 1.0))

    if prediction == 1:
        st.error("High churn classification (model threshold: 50%).")
    else:
        st.success("Low churn classification (model threshold: 50%).")

    if probability >= 0.70:
        st.warning("Suggested action: Prioritize a retention contact. Review contract fit, billing concerns, and support history before considering a targeted offer.")
    elif probability >= 0.40:
        st.info("Suggested action: Proactive check-in. Review service satisfaction and explain suitable plan options.")
    else:
        st.info("Suggested action: Continue normal customer engagement and monitor future signals.")

    st.caption("This prediction is decision support, not a guarantee. Retention offers should follow company policy and human review.")
