
from pathlib import Path
from io import BytesIO

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.joblib"


# --------------------------------------------------
# 2. CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    .hero {
        padding: 1.8rem;
        border-radius: 14px;
        background: linear-gradient(120deg, #172554, #2563eb);
        color: white;
        margin-bottom: 1.5rem;
    }

    .hero h1 {
        color: white;
        font-size: 2.2rem;
        margin-bottom: 0.4rem;
    }

    .hero p {
        color: #dbeafe;
        margin-bottom: 0;
        font-size: 1rem;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 1rem;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    saved_model = joblib.load(MODEL_PATH)

    return (
        saved_model["model"],
        saved_model["threshold"]
    )


try:
    model, threshold = load_model()

except FileNotFoundError:
    st.error(
        "Trained model not found. "
        "Please run: python src/train_model.py"
    )
    st.stop()


# --------------------------------------------------
# 4. RISK CLASSIFICATION
# --------------------------------------------------

def classify_risk(probability):

    if probability < 0.20:
        return "Low", "🟢"

    elif probability < 0.50:
        return "Moderate", "🟠"

    else:
        return "High", "🔴"


# --------------------------------------------------
# 5. PROBABILITY GAUGE
# --------------------------------------------------

def create_gauge(probability):

    fig, ax = plt.subplots(
        figsize=(7, 3.8),
        subplot_kw={"aspect": "equal"}
    )

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.15, 1.2)
    ax.axis("off")

    # Background semicircle
    background = Wedge(
        (0, 0),
        1,
        0,
        180,
        width=0.20,
        facecolor="#e5e7eb"
    )

    ax.add_patch(background)

    # Determine gauge colour
    if probability < 0.20:
        gauge_color = "#16a34a"
    elif probability < 0.50:
        gauge_color = "#f59e0b"
    else:
        gauge_color = "#dc2626"

    # Probability arc
    if probability > 0:
        progress_arc = Wedge(
            (0, 0),
            1,
            180 - probability * 180,
            180,
            width=0.20,
            facecolor=gauge_color
        )

        ax.add_patch(progress_arc)

    # Probability text
    ax.text(
        0,
        0.35,
        f"{probability:.1%}",
        ha="center",
        va="center",
        fontsize=28,
        fontweight="bold"
    )

    ax.text(
        0,
        0.12,
        "Churn Probability",
        ha="center",
        va="center",
        fontsize=11
    )

    ax.text(
        -1.0,
        -0.08,
        "0%",
        ha="center",
        fontsize=10
    )

    ax.text(
        1.0,
        -0.08,
        "100%",
        ha="center",
        fontsize=10
    )

    plt.tight_layout()

    return fig


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("📊 Project Information")

    st.write("**Project:** Customer Churn Prediction")
    st.write("**Algorithm:** Gradient Boosting")
    st.write(f"**Classification Threshold:** {threshold:.0%}")
    st.write("**ROC-AUC:** 0.8452")

    st.divider()

    st.subheader("Risk Categories")

    st.write("🟢 Low: Below 20%")
    st.write("🟠 Moderate: 20%–49.9%")
    st.write("🔴 High: 50% and above")

    st.divider()

    st.subheader("How it works")

    st.write("1. Enter customer information.")
    st.write("2. Submit the prediction.")
    st.write("3. The model estimates churn probability.")
    st.write("4. The probability is compared with the threshold.")

    st.divider()

    st.caption(
        "Built using Python, Pandas, "
        "Scikit-learn and Streamlit."
    )


# --------------------------------------------------
# 7. APPLICATION HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>Customer Churn Prediction</h1>
    <p>
        Machine learning-powered customer retention
        and churn risk analysis.
    </p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Enter a customer's account and service details "
    "to estimate their likelihood of leaving the company."
)

st.info(
    "The model uses a Gradient Boosting classifier "
    "trained on the IBM Telco Customer Churn dataset."
)


# --------------------------------------------------
# 8. CUSTOMER INPUTS
# --------------------------------------------------

st.subheader("Customer Information")


# CUSTOMER DEMOGRAPHICS

st.markdown("### 1. Customer Demographics")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

with col2:
    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

with col3:
    partner = st.selectbox(
        "Has Partner?",
        ["Yes", "No"]
    )

col1, col2 = st.columns(2)

with col1:
    dependents = st.selectbox(
        "Has Dependents?",
        ["Yes", "No"]
    )

with col2:
    tenure = st.number_input(
        "Customer Tenure (months)",
        min_value=0,
        max_value=72,
        value=12,
        step=1,
        help="How long the customer has used the service."
    )

st.divider()


# SERVICE INFORMATION

st.markdown("### 2. Services Information")

col1, col2, col3 = st.columns(3)

with col1:
    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"],
        key="phone_service"
    )

with col2:
    if phone_service == "No":

        multiple_lines = "No phone service"

        st.selectbox(
            "Multiple Lines",
            ["No phone service"],
            disabled=True,
            key="multiple_lines_disabled"
        )

    else:

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No"],
            key="multiple_lines"
        )

with col3:
    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"],
        key="internet_service"
    )


if internet_service == "No":
    internet_options = ["No internet service"]
else:
    internet_options = ["Yes", "No"]


col1, col2 = st.columns(2)

with col1:

    if internet_service == "No":

        online_security = "No internet service"
        st.selectbox(
            "Online Security",
            internet_options,
            disabled=True,
            key="online_security_disabled"
        )

        online_backup = "No internet service"
        st.selectbox(
            "Online Backup",
            internet_options,
            disabled=True,
            key="online_backup_disabled"
        )

        device_protection = "No internet service"
        st.selectbox(
            "Device Protection",
            internet_options,
            disabled=True,
            key="device_protection_disabled"
        )

    else:

        online_security = st.selectbox(
            "Online Security",
            internet_options,
            key="online_security"
        )

        online_backup = st.selectbox(
            "Online Backup",
            internet_options,
            key="online_backup"
        )

        device_protection = st.selectbox(
            "Device Protection",
            internet_options,
            key="device_protection"
        )


with col2:

    if internet_service == "No":

        tech_support = "No internet service"
        st.selectbox(
            "Technical Support",
            internet_options,
            disabled=True,
            key="tech_support_disabled"
        )

        streaming_tv = "No internet service"
        st.selectbox(
            "Streaming TV",
            internet_options,
            disabled=True,
            key="streaming_tv_disabled"
        )

        streaming_movies = "No internet service"
        st.selectbox(
            "Streaming Movies",
            internet_options,
            disabled=True,
            key="streaming_movies_disabled"
        )

    else:

        tech_support = st.selectbox(
            "Technical Support",
            internet_options,
            key="tech_support"
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            internet_options,
            key="streaming_tv"
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            internet_options,
            key="streaming_movies"
        )


st.divider()


# ACCOUNT AND BILLING

st.markdown("### 3. Account and Billing Information")

col1, col2 = st.columns(2)

with col1:

    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

with col2:

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        max_value=200.0,
        value=70.0,
        step=1.0
    )


total_charges = st.number_input(
    "Total Charges ($)",
    min_value=0.0,
    max_value=10000.0,
    value=840.0,
    step=10.0,
    help="Total amount charged to the customer over their entire tenure."
)

st.caption(
    "Enter the actual total charges from the customer's account. "
    "This value is not automatically calculated."
)

st.divider()


# --------------------------------------------------
# 9. PREDICTION
# --------------------------------------------------

if st.button(
    "🔍 Predict Customer Churn",
    width="stretch",
    type="primary"
):

    customer = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    customer_df = pd.DataFrame([customer])

    churn_probability = model.predict_proba(
        customer_df
    )[0][1]

    prediction = (
        "Likely to Churn"
        if churn_probability >= threshold
        else "Likely to Stay"
    )

    risk_level, risk_icon = classify_risk(
        churn_probability
    )

    st.session_state["last_prediction"] = {
        "probability": churn_probability,
        "prediction": prediction,
        "risk_level": risk_level,
        "risk_icon": risk_icon,
        "customer": customer_df
    }


# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

if "last_prediction" in st.session_state:

    result = st.session_state["last_prediction"]

    churn_probability = result["probability"]
    prediction = result["prediction"]
    risk_level = result["risk_level"]
    risk_icon = result["risk_icon"]
    customer_df = result["customer"]

    st.divider()

    st.subheader("Prediction Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability:.1%}"
        )

    with col2:
        st.metric(
            "Classification Threshold",
            f"{threshold:.0%}"
        )

    with col3:
        st.metric(
            "Customer Risk Level",
            f"{risk_icon} {risk_level}"
        )

    # VISUAL GAUGE

    st.markdown("### Churn Probability Gauge")

    gauge = create_gauge(churn_probability)

    st.pyplot(gauge, width="stretch")

    plt.close(gauge)

    # PREDICTION RESULT

    if churn_probability >= threshold:

        st.error(
            "⚠️ Prediction: Likely to Churn"
        )

        st.write(
            "This customer has been identified as a potential "
            "churn risk. The company may review their account "
            "and consider suitable retention measures."
        )

    else:

        st.success(
            "✅ Prediction: Likely to Stay"
        )

        st.write(
            "This customer is predicted to remain with the "
            "service based on the information provided."
        )

    # CUSTOMER INFORMATION

    with st.expander("View Customer Information"):

        st.dataframe(
            customer_df,
            width="stretch"
        )

    # CSV REPORT

    st.markdown("### Download Prediction Report")

    report_df = customer_df.copy()

    report_df["Churn_Probability"] = round(
        churn_probability, 4
    )

    report_df["Classification_Threshold"] = threshold

    report_df["Prediction"] = prediction

    report_df["Risk_Level"] = risk_level

    csv_data = report_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction Report (CSV)",
        data=csv_data,
        file_name="customer_churn_prediction.csv",
        mime="text/csv",
        width="stretch"
    )

    st.caption(
        "Predictions are estimates from a machine learning model, "
        "not guarantees of actual customer behaviour. "
        "They should support, not replace, business decisions."
    )


# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Customer Churn Prediction | "
    "Built with Python, Pandas, Scikit-learn and Streamlit"
)
