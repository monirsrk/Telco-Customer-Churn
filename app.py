import streamlit as st
import pandas as pd
import joblib
import numpy as np
from datetime import datetime
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score, roc_curve)

# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Telco AI | Customer Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM STYLING
# =========================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #26334A;
        --muted: #687891;
        --line: #E5EAF2;
        --paper: #FFFFFF;
        --page: #F6F8FE;
        --blue: #3978E8;
        --teal: #16A6A1;
        --purple: #8967D8;
        --orange: #E99A42;
        --pink: #E56B9A;
    }
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: var(--ink); }
    .stApp { background: linear-gradient(135deg, #F5F8FF 0%, #F9F7FF 48%, #F3FBFA 100%); }
    [data-testid="stHeader"] { background: rgba(246,248,254,.94); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #EEF4FF 0%, #F7F2FF 55%, #EEFAF8 100%); border-right: 1px solid #DDE6F2; }
    [data-testid="stSidebar"] * { color: #34445D; }
    [data-testid="stSidebar"] .brand { padding: 13px 8px 22px; border-bottom: 1px solid #DDE6F2; margin-bottom: 20px; }
    .brand-title { color: #26334A; font-size: 22px; font-weight: 800; letter-spacing: .4px; }
    .brand-sub { color: #718096 !important; font-size: 10px; letter-spacing: 1px; margin-top: 4px; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { border-radius: 9px; padding: 9px 10px; font-size: 13px; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: #DDEBFF; color: #245FC2 !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label p { color: #34445D !important; }

    .eyebrow { color: #647B9B; text-transform: uppercase; letter-spacing: 1.25px; font-size: 10px; font-weight: 800; margin-bottom: 8px; }
    .page-title { color: #253653; font-size: 30px; font-weight: 800; letter-spacing: -.7px; line-height: 1.2; margin-bottom: 7px; }
    .page-subtitle { color: var(--muted); font-size: 13px; line-height: 1.6; margin-bottom: 24px; }
    .section-heading { color: #30415F; font-size: 16px; font-weight: 800; margin: 4px 0 5px; padding-left: 10px; border-left: 4px solid var(--blue); }
    .section-note { color: #718096; font-size: 12px; margin: 7px 0 15px 10px; }

    .metric-card, .panel, .risk-box { background: var(--paper); border: 1px solid var(--line); border-radius: 13px; box-shadow: 0 3px 12px rgba(39,58,88,.045); }
    .metric-card { padding: 17px 18px; min-height: 112px; border-top: 4px solid var(--accent, var(--blue)); background: linear-gradient(180deg, var(--tint, #FFFFFF) 0%, #FFFFFF 70%); }
    .metric-label { color: #718096; font-size: 10px; font-weight: 800; letter-spacing: .6px; margin-bottom: 10px; }
    .metric-value { color: #26334A; font-size: 27px; font-weight: 800; line-height: 1.1; }
    .metric-help { color: #8794A8; font-size: 10px; margin-top: 8px; }
    .panel { padding: 20px 21px; }
    .risk-box { padding: 24px 18px; text-align: center; border-top: 4px solid var(--teal); background: linear-gradient(145deg, #F0FBF9, #FFFFFF 65%); }
    .risk-number { color: #26334A; font-size: 46px; font-weight: 800; line-height: 1.2; letter-spacing: -1.5px; }
    .risk-caption { color: var(--muted); font-size: 12px; margin-top: 5px; }
    .pill { display: inline-block; padding: 6px 12px; border-radius: 20px; font-size: 10px; font-weight: 800; letter-spacing: .4px; margin-top: 12px; }
    .pill-high { background: #FDE8EC; color: #B83250; }
    .pill-medium { background: #FFF1D9; color: #A96508; }
    .pill-low { background: #DDF7EC; color: #16764F; }

    div.stButton > button, div.stFormSubmitButton > button, div[data-testid="stDownloadButton"] > button { border-radius: 9px; font-weight: 700; min-height: 42px; font-size: 13px; }
    div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"], div[data-testid="stDownloadButton"] > button[kind="primary"] { background: linear-gradient(90deg, #3978E8, #725BD2); border: 0; color: #FFFFFF; }
    div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover { background: linear-gradient(90deg, #2867D1, #6049C2); border: 0; }
    div[data-testid="stForm"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 14px; padding: 22px; box-shadow: 0 4px 16px rgba(39,58,88,.04); }
    [data-testid="stMetric"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 11px; padding: 14px; }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
    .stProgress > div > div > div > div { background: linear-gradient(90deg, #16A6A1, #3978E8); }

    /* High-contrast widget labels and controls: readable in either Streamlit theme. */
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
    .stSelectbox label, .stSlider label, .stNumberInput label, .stTextInput label, .stFileUploader label,
    [data-testid="stMarkdownContainer"] p { color: #34445D !important; }
    [data-testid="stWidgetLabel"] p { font-size: 13px !important; font-weight: 600 !important; }
    div[data-baseweb="select"] > div { background: #FFFFFF !important; border: 1px solid #D6DFEA !important; border-radius: 8px !important; min-height: 42px !important; box-shadow: none !important; }
    div[data-baseweb="select"] span, div[data-baseweb="select"] input { color: #26334A !important; -webkit-text-fill-color: #26334A !important; }
    div[data-baseweb="select"] svg { fill: #64748B !important; }
    div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div { background: #FFFFFF !important; border: 1px solid #D6DFEA !important; border-radius: 8px !important; box-shadow: none !important; }
    div[data-baseweb="input"] input, div[data-baseweb="textarea"] textarea { color: #26334A !important; background: #FFFFFF !important; -webkit-text-fill-color: #26334A !important; }
    [data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul { background: #FFFFFF !important; }
    [data-baseweb="popover"] [role="option"] { color: #26334A !important; background: #FFFFFF !important; }
    [data-baseweb="popover"] [role="option"]:hover { background: #EAF2FF !important; }
    [data-testid="stSlider"] [data-testid="stTickBar"], [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p { color: #52647E !important; }
    input, textarea, select, button { accent-color: #3978E8; }
    .footer { color: #8794A8; font-size: 10px; text-align: center; padding: 26px 0 12px; border-top: 1px solid var(--line); margin-top: 28px; }
</style>
""", unsafe_allow_html=True)

# =========================================================
# MODEL AND FEATURE SCHEMA
# =========================================================
FEATURE_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

try:
    model = load_model()
    model_error = None
except Exception as exc:
    model = None
    model_error = str(exc)

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# =========================================================
# COMMON HELPERS
# =========================================================
def page_header(eyebrow, title, subtitle):
    st.markdown(
        f'<div class="eyebrow">{eyebrow}</div>'
        f'<div class="page-title">{title}</div>'
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )

def metric_card(label, value, help_text):
    accents = {'PREDICTIONS THIS SESSION': ('#3978E8', '#F0F5FF'), 'HIGH-RISK RECORDS': ('#E99A42', '#FFF7EA'), 'AVERAGE RISK SCORE': ('#8967D8', '#F5F0FF'), 'CHURN CLASSIFICATIONS': ('#16A6A1', '#ECFAF8'), 'CUSTOMERS SCORED': ('#3978E8', '#F0F5FF'), 'HIGH-RISK CUSTOMERS': ('#E99A42', '#FFF7EA'), 'TOTAL SCORED': ('#3978E8', '#F0F5FF'), 'AVERAGE PROBABILITY': ('#8967D8', '#F5F0FF'), 'HIGH-RISK SHARE': ('#E99A42', '#FFF7EA')}
    accent, tint = accents.get(label, ('#16A6A1', '#ECFAF8'))
    st.markdown(
        f'<div class="metric-card" style="--accent:{accent};--tint:{tint}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-help">{help_text}</div>'
        f'</div>',
        unsafe_allow_html=True
    )

def risk_category(probability):
    if probability >= 0.70:
        return "High", "high"
    elif probability >= 0.40:
        return "Medium", "medium"
    return "Low", "low"

def get_recommendation(probability):
    if probability >= 0.70:
        return (
            "Prioritize a retention contact. Review contract fit, billing concerns, "
            "and support history before considering a targeted offer."
        )
    elif probability >= 0.40:
        return (
            "Arrange a proactive check-in. Review service satisfaction and explain "
            "suitable plan options."
        )
    return (
        "Continue normal customer engagement and monitor future customer signals."
    )

def make_customer_frame(values):
    """Create a one-row DataFrame in the exact feature order used by the original app."""
    return pd.DataFrame([values], columns=FEATURE_COLUMNS)

def record_prediction(probability, source):
    st.session_state.prediction_history.append({
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Source": source,
        "Churn Probability": round(probability * 100, 2),
        "Risk": risk_category(probability)[0],
        "Prediction": "Churn" if probability >= 0.5 else "No Churn"
    })


def normalize_churn_labels(series):
    """Convert common Telco churn labels into binary values: No=0, Yes=1."""
    mapping = {
        "yes": 1, "no": 0,
        "churn": 1, "no churn": 0,
        "true": 1, "false": 0,
        "1": 1, "0": 0,
        "1.0": 1, "0.0": 0
    }
    normalized = series.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        bad_values = series[normalized.isna()].dropna().astype(str).unique().tolist()
        raise ValueError(
            "Target column must contain Yes/No, Churn/No Churn, True/False, or 1/0. "
            f"Unrecognized values: {bad_values[:8]}"
        )
    return normalized.astype(int)


def positive_probability(estimator, features):
    """Return probability for the positive churn class, not assuming column order."""
    probabilities = estimator.predict_proba(features)
    classes = list(getattr(estimator, "classes_", [0, 1]))
    positive_index = None
    for index, class_value in enumerate(classes):
        if str(class_value).strip().lower() in {"yes", "1", "1.0", "true", "churn"}:
            positive_index = index
            break
    if positive_index is None:
        positive_index = 1 if probabilities.shape[1] > 1 else 0
    return probabilities[:, positive_index]

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("""
    <div class="brand">
        <div style="font-size:27px;">📡</div>
        <div class="brand-title">TELCO <span style="color:#75a4ff;">AI</span></div>
        <div class="brand-sub">CUSTOMER INTELLIGENCE PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**WORKSPACE**")
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Customer Prediction",
            "Batch Prediction",
            "Analytics",
            "Model Evaluation",
            "Model Information"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    if model is not None:
        st.success("Prediction engine loaded")
    else:
        st.error("Model could not be loaded")
    st.caption("Telecom Customer Churn Project")
    st.caption("Decision-support tool • Not a guarantee")

if model_error:
    st.error(
        "The trained model could not be loaded. Make sure `model.pkl` is in the "
        "same directory as `app.py` and that the required packages are installed."
    )
    with st.expander("Technical details"):
        st.code(model_error)

# =========================================================
# DASHBOARD
# =========================================================
if page == "Dashboard":
    page_header(
        "CUSTOMER INTELLIGENCE / OVERVIEW",
        "Churn Risk Dashboard",
        "Monitor prediction activity and access the customer retention tools."
    )

    history = pd.DataFrame(st.session_state.prediction_history)
    total = len(history)
    high_risk = int((history["Risk"] == "High").sum()) if total else 0
    avg_probability = history["Churn Probability"].mean() if total else 0
    churn_predictions = int((history["Prediction"] == "Churn").sum()) if total else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("PREDICTIONS THIS SESSION", f"{total}", "Individual and batch records")
    with c2:
        metric_card("HIGH-RISK RECORDS", f"{high_risk}", "Risk probability of 70% or higher")
    with c3:
        metric_card("AVERAGE RISK SCORE", f"{avg_probability:.1f}%" if total else "—",
                    "Based on this session's predictions")
    with c4:
        metric_card("CHURN CLASSIFICATIONS", f"{churn_predictions}", "Using the 50% model threshold")

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Welcome to Telco AI</div>', unsafe_allow_html=True)
        st.markdown(
            "Use the prediction workspace to estimate an individual customer's churn "
            "probability, or upload a CSV file to score multiple customers. The system "
            "uses your existing trained machine learning model.",
            unsafe_allow_html=True
        )
        st.write("")
        st.info("Start with **Customer Prediction** to enter a customer's service and account details.")
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Prediction guide</div>', unsafe_allow_html=True)
        st.markdown(
            "- **Low risk:** below 40%\n"
            "- **Medium risk:** 40% to below 70%\n"
            "- **High risk:** 70% or higher\n\n"
            "The churn classification uses a 50% probability threshold.",
            unsafe_allow_html=True
        )
        st.markdown('</div>', unsafe_allow_html=True)

    if total:
        st.write("")
        chart_left, chart_right = st.columns(2)
        with chart_left:
            st.markdown("#### Customer risk distribution")
            dashboard_risk = history["Risk"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
            st.bar_chart(dashboard_risk, color="#3978E8")
        with chart_right:
            st.markdown("#### Prediction classification")
            dashboard_classes = history["Prediction"].value_counts().reindex(["No Churn", "Churn"], fill_value=0)
            st.bar_chart(dashboard_classes, color="#16A6A1")
        st.markdown("#### Recent prediction activity")
        st.dataframe(history.tail(8).iloc[::-1], use_container_width=True, hide_index=True)
    else:
        st.write("")
        st.info("Your dashboard charts will populate automatically after you run individual or batch predictions.")

# =========================================================
# INDIVIDUAL CUSTOMER PREDICTION
# =========================================================
elif page == "Customer Prediction":
    page_header(
        "PREDICTION WORKSPACE",
        "Customer Churn Assessment",
        "Enter customer details below to estimate churn probability using the trained model."
    )

    if model is None:
        st.warning("Prediction is unavailable until `model.pkl` loads successfully.")
    else:
        with st.form("customer_form", clear_on_submit=False):
            st.markdown('<div class="section-heading">01 · Personal information</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-note">Basic customer profile and household information.</div>', unsafe_allow_html=True)
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                gender = st.selectbox("Gender", ["Female", "Male"])
            with p2:
                senior = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            with p3:
                partner = st.selectbox("Partner", ["Yes", "No"])
            with p4:
                dependents = st.selectbox("Dependents", ["Yes", "No"])

            st.divider()
            st.markdown('<div class="section-heading">02 · Account information</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-note">Customer tenure, contract, billing, and payment details.</div>', unsafe_allow_html=True)
            a1, a2, a3, a4 = st.columns(4)
            with a1:
                tenure = st.slider("Tenure (months)", 0, 72, 12)
            with a2:
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            with a3:
                paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            with a4:
                payment = st.selectbox("Payment method", [
                    "Electronic check", "Mailed check",
                    "Bank transfer (automatic)", "Credit card (automatic)"
                ])

            st.divider()
            st.markdown('<div class="section-heading">03 · Phone and internet services</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-note">Select the services currently subscribed to by the customer.</div>', unsafe_allow_html=True)
            s1, s2, s3 = st.columns(3)
            with s1:
                phone = st.selectbox("Phone service", ["Yes", "No"])
                multiple = st.selectbox("Multiple lines", ["No phone service", "No", "Yes"])
            with s2:
                internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
                security = st.selectbox("Online security", ["No internet service", "No", "Yes"])
            with s3:
                backup = st.selectbox("Online backup", ["No internet service", "No", "Yes"])
                protection = st.selectbox("Device protection", ["No internet service", "No", "Yes"])

            st.divider()
            st.markdown('<div class="section-heading">04 · Additional services</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-note">Technical support and entertainment subscriptions.</div>', unsafe_allow_html=True)
            e1, e2, e3 = st.columns(3)
            with e1:
                support = st.selectbox("Tech support", ["No internet service", "No", "Yes"])
            with e2:
                tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
            with e3:
                movies = st.selectbox("Streaming movies", ["No internet service", "No", "Yes"])

            st.divider()
            st.markdown('<div class="section-heading">05 · Monthly charges</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-note">Enter the customer billing amounts.</div>', unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            with b1:
                monthly = st.number_input("Monthly charges ($)", min_value=0.0, max_value=300.0, value=70.0, step=1.0)
            with b2:
                total = st.number_input("Total charges ($)", min_value=0.0, max_value=20000.0,
                                        value=float(monthly * tenure), step=10.0)

            submitted = st.form_submit_button("⚡  Calculate churn probability", type="primary", use_container_width=True)

        if submitted:
            customer = make_customer_frame({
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
            })

            try:
                probability = float(positive_probability(model, customer)[0])
                prediction = int(probability >= 0.5)
                risk, risk_class = risk_category(probability)
                record_prediction(probability, "Individual")

                st.write("")
                st.markdown("## Assessment result")
                r1, r2 = st.columns([1, 1.35])
                with r1:
                    st.markdown(
                        f'<div class="risk-box">'
                        f'<div class="eyebrow">ESTIMATED CHURN PROBABILITY</div>'
                        f'<div class="risk-number">{probability * 100:.1f}%</div>'
                        f'<div class="risk-caption">Model probability for this customer</div>'
                        f'<div class="pill pill-{risk_class}">{risk.upper()} RISK</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                with r2:
                    st.markdown('<div class="panel">', unsafe_allow_html=True)
                    if prediction == 1:
                        st.error("Model classification: **Churn**")
                    else:
                        st.success("Model classification: **No Churn**")
                    st.markdown("**Risk probability scale**")
                    st.progress(min(max(probability, 0.0), 1.0))
                    st.caption("Classification threshold: 50%. Risk bands are presentation categories.")
                    st.markdown("**Suggested retention action**")
                    st.write(get_recommendation(probability))
                    st.markdown('</div>', unsafe_allow_html=True)

                st.caption("This prediction is decision support, not a guarantee. Review customer context and company policy before taking action.")
            except Exception as exc:
                st.error("Prediction failed. Check that the input schema matches the model's training pipeline.")
                st.exception(exc)

# =========================================================
# BATCH PREDICTION
# =========================================================
elif page == "Batch Prediction":
    page_header(
        "BULK SCORING",
        "Batch Customer Prediction",
        "Upload a CSV containing the same 19 customer features used during model training."
    )

    if model is None:
        st.warning("Batch prediction is unavailable until `model.pkl` loads successfully.")
    else:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Upload customer dataset</div>', unsafe_allow_html=True)
        st.write("Your CSV must contain the feature columns listed below. Column names are case-sensitive.")
        with st.expander("View required CSV columns"):
            st.code(", ".join(FEATURE_COLUMNS))
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_file is not None:
            try:
                batch = pd.read_csv(uploaded_file)
                missing = [col for col in FEATURE_COLUMNS if col not in batch.columns]
                if missing:
                    st.error("The uploaded file is missing required columns:")
                    st.write(", ".join(missing))
                elif batch.empty:
                    st.warning("The uploaded CSV contains no customer records.")
                else:
                    st.write("")
                    st.markdown("#### Dataset preview")
                    st.dataframe(batch.head(8), use_container_width=True)
                    st.caption(f"{len(batch):,} customer records found.")

                    if st.button("Run batch prediction", type="primary", use_container_width=True):
                        try:
                            features = batch[FEATURE_COLUMNS].copy()
                            probabilities = positive_probability(model, features)
                            results = batch.copy()
                            results["Churn_Probability"] = probabilities
                            results["Churn_Prediction"] = ["Churn" if p >= 0.5 else "No Churn" for p in probabilities]
                            results["Risk_Level"] = [risk_category(float(p))[0] for p in probabilities]

                            for p in probabilities:
                                record_prediction(float(p), "Batch")

                            high_count = int((results["Risk_Level"] == "High").sum())
                            churn_count = int((results["Churn_Prediction"] == "Churn").sum())
                            m1, m2, m3 = st.columns(3)
                            with m1:
                                metric_card("CUSTOMERS SCORED", f"{len(results):,}", "Rows processed successfully")
                            with m2:
                                metric_card("HIGH-RISK CUSTOMERS", f"{high_count:,}", "Probability of 70% or higher")
                            with m3:
                                metric_card("CHURN CLASSIFICATIONS", f"{churn_count:,}", "Probability of 50% or higher")

                            st.write("")
                            st.markdown("#### Scored customer results")
                            st.dataframe(results, use_container_width=True, hide_index=True)
                            csv_data = results.to_csv(index=False).encode("utf-8")
                            st.download_button(
                                "⬇ Download prediction results",
                                data=csv_data,
                                file_name="telco_churn_predictions.csv",
                                mime="text/csv",
                                type="primary",
                                use_container_width=True
                            )
                        except Exception as exc:
                            st.error("Batch prediction failed. Check the data types and category values in your CSV.")
                            st.exception(exc)
            except Exception as exc:
                st.error("Could not read this CSV file.")
                st.exception(exc)

# =========================================================
# ANALYTICS
# =========================================================
elif page == "Analytics":
    page_header(
        "PREDICTION INSIGHTS",
        "Session Analytics",
        "Explore the predictions generated during the current app session."
    )

    history = pd.DataFrame(st.session_state.prediction_history)
    if history.empty:
        st.info("No prediction data is available yet. Run an individual or batch prediction first.")
    else:
        total = len(history)
        risk_counts = history["Risk"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
        pred_counts = history["Prediction"].value_counts().reindex(["No Churn", "Churn"], fill_value=0)
        c1, c2, c3 = st.columns(3)
        with c1:
            metric_card("TOTAL SCORED", f"{total:,}", "Predictions in this session")
        with c2:
            metric_card("AVERAGE PROBABILITY", f"{history['Churn Probability'].mean():.1f}%", "Across recorded predictions")
        with c3:
            metric_card("HIGH-RISK SHARE", f"{(risk_counts['High'] / total) * 100:.1f}%", "Share of high-risk records")

        chart1, chart2 = st.columns(2)
        with chart1:
            st.markdown("#### Risk level distribution")
            st.bar_chart(risk_counts, color="#2458d3")
        with chart2:
            st.markdown("#### Model classifications")
            st.bar_chart(pred_counts, color="#19a579")

        st.markdown("#### Prediction history")
        st.dataframe(history.iloc[::-1], use_container_width=True, hide_index=True)
        st.download_button(
            "Download session history",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="telco_prediction_session_history.csv",
            mime="text/csv"
        )
        if st.button("Clear session history"):
            st.session_state.prediction_history = []
            st.rerun()

# =========================================================
# MODEL EVALUATION
# =========================================================
elif page == "Model Evaluation":
    page_header(
        "MODEL VALIDATION",
        "Model Performance Evaluation",
        "Evaluate the deployed model on a labelled holdout/test dataset. Metrics are calculated from your uploaded labels."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Upload labelled test dataset</div>', unsafe_allow_html=True)
    st.write(
        "Upload a test CSV containing the same 19 model input features plus the actual target column "
        "(usually `Churn`). Do not use an unlabelled prediction-only CSV for model evaluation."
    )
    with st.expander("Required input features"):
        st.code(", ".join(FEATURE_COLUMNS))
    evaluation_file = st.file_uploader(
        "Choose labelled test CSV",
        type=["csv"],
        key="evaluation_upload"
    )
    st.markdown('</div>', unsafe_allow_html=True)

    if evaluation_file is not None:
        try:
            evaluation_data = pd.read_csv(evaluation_file)
            target_candidates = [c for c in evaluation_data.columns if c.lower() in {"churn", "target", "label"}]
            default_target = target_candidates[0] if target_candidates else evaluation_data.columns[-1]
            target_column = st.selectbox(
                "Select actual target column",
                options=list(evaluation_data.columns),
                index=list(evaluation_data.columns).index(default_target),
                key="evaluation_target_column"
            )

            missing_features = [col for col in FEATURE_COLUMNS if col not in evaluation_data.columns]
            if missing_features:
                st.error("The evaluation CSV is missing required model features:")
                st.write(", ".join(missing_features))
            elif target_column in FEATURE_COLUMNS:
                st.error("The target column cannot be one of the 19 model input features.")
            elif evaluation_data.empty:
                st.warning("The uploaded evaluation file contains no rows.")
            else:
                st.caption(f"{len(evaluation_data):,} labelled records loaded.")
                st.dataframe(evaluation_data.head(6), use_container_width=True, hide_index=True)

                if st.button("Calculate model evaluation metrics", type="primary", use_container_width=True):
                    try:
                        X_eval = evaluation_data[FEATURE_COLUMNS].copy()
                        y_true = normalize_churn_labels(evaluation_data[target_column])
                        y_pred_raw = model.predict(X_eval)
                        y_pred = normalize_churn_labels(pd.Series(y_pred_raw))
                        y_probability = positive_probability(model, X_eval)

                        accuracy = accuracy_score(y_true, y_pred)
                        precision = precision_score(y_true, y_pred, zero_division=0)
                        recall = recall_score(y_true, y_pred, zero_division=0)
                        f1 = f1_score(y_true, y_pred, zero_division=0)
                        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

                        st.write("")
                        st.markdown("### Evaluation summary")
                        k1, k2, k3, k4 = st.columns(4)
                        with k1:
                            metric_card("ACCURACY", f"{accuracy:.1%}", "Correct predictions / all records")
                        with k2:
                            metric_card("PRECISION", f"{precision:.1%}", "Positive predictions that were correct")
                        with k3:
                            metric_card("RECALL", f"{recall:.1%}", "Actual churners correctly identified")
                        with k4:
                            metric_card("F1-SCORE", f"{f1:.1%}", "Harmonic mean of precision and recall")

                        try:
                            auc = roc_auc_score(y_true, y_probability)
                            st.metric("ROC-AUC", f"{auc:.4f}")
                        except Exception:
                            auc = None
                            st.info("ROC-AUC is unavailable for this test file. Check that both target classes are present.")

                        st.markdown("### Confusion matrix")
                        cm_df = pd.DataFrame(
                            cm,
                            index=["Actual: No Churn", "Actual: Churn"],
                            columns=["Predicted: No Churn", "Predicted: Churn"]
                        )
                        st.dataframe(cm_df.style.background_gradient(cmap="Blues").format("{:.0f}"), use_container_width=True)

                        cm_a, cm_b = st.columns(2)
                        with cm_a:
                            st.markdown("#### Correct vs incorrect predictions")
                            correctness = pd.Series({
                                "Correct": int((y_true == y_pred).sum()),
                                "Incorrect": int((y_true != y_pred).sum())
                            })
                            st.bar_chart(correctness, color="#16A6A1")
                        with cm_b:
                            st.markdown("#### Classification report")
                            report = classification_report(
                                y_true, y_pred, labels=[0, 1],
                                target_names=["No Churn", "Churn"],
                                output_dict=True, zero_division=0
                            )
                            report_df = pd.DataFrame(report).transpose().round(3)
                            st.dataframe(report_df, use_container_width=True)

                        if auc is not None:
                            fpr, tpr, _ = roc_curve(y_true, y_probability)
                            roc_df = pd.DataFrame({"False Positive Rate": fpr, "True Positive Rate": tpr})
                            st.markdown("#### ROC curve data")
                            st.line_chart(
                                roc_df.set_index("False Positive Rate"),
                                y="True Positive Rate",
                                color="#3978E8"
                            )

                        st.caption(
                            "These metrics describe performance on the uploaded labelled dataset. "
                            "Use a held-out test set that was not used for model training or tuning."
                        )
                        report_download = report_df.to_csv().encode("utf-8")
                        st.download_button(
                            "Download classification report",
                            data=report_download,
                            file_name="telco_model_classification_report.csv",
                            mime="text/csv"
                        )
                    except Exception as exc:
                        st.error("Evaluation could not be completed. Verify the target labels and feature data types.")
                        st.exception(exc)
        except Exception as exc:
            st.error("Could not read the evaluation CSV.")
            st.exception(exc)

# =========================================================
# MODEL INFORMATION
# =========================================================
elif page == "Model Information":
    page_header(
        "SYSTEM DETAILS",
        "Model Information",
        "Technical information about the deployed churn prediction application."
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Prediction engine</div>', unsafe_allow_html=True)
    st.write("The application loads the serialized estimator from `model.pkl` using Joblib.")
    if model is not None:
        st.success("Model file loaded successfully.")
        if hasattr(model, "predict_proba"):
            st.write("Probability estimation: supported (`predict_proba`).")
        else:
            st.warning("The loaded object does not expose `predict_proba`; probability scoring may not work.")
        if hasattr(model, "named_steps"):
            st.write("Pipeline steps:", ", ".join(model.named_steps.keys()))
    else:
        st.error("Model file is not currently available.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Input schema</div>', unsafe_allow_html=True)
    st.write("The individual prediction form preserves the 19 feature names and values used in the original application.")
    st.dataframe(pd.DataFrame({"Feature": FEATURE_COLUMNS}), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Interpretation notes</div>', unsafe_allow_html=True)
    st.markdown(
        "- Churn classification threshold: **50%**.\n"
        "- Displayed risk bands: **Low** below 40%, **Medium** from 40% to below 70%, and **High** at 70% or above.\n"
        "- Risk bands are interface labels; they do not change the model's probability.\n"
        "- Predictions are decision support and should be reviewed by a human."
    )
    st.markdown('</div>', unsafe_allow_html=True)

# =========================================================
# FOOTER
# =========================================================
st.markdown(
    '<div class="footer">TELCO AI · Customer Churn & Retention Intelligence · '
    'Predictions are estimates and should be reviewed before business action.</div>',
    unsafe_allow_html=True
)
