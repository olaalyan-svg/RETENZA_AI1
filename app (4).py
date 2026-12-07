
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RETENZA AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATHS = [
    BASE_DIR / "retenza_churn_model.joblib"
]

HISTORY_FILE = BASE_DIR / "prediction_history.csv"

# ==========================================
# 2. DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #080B18;
    color: #F4F6FF;
}

[data-testid="stSidebar"] {
    background: #0D1224;
    border-right: 1px solid #202944;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F4F6FF !important;
}

p, label {
    color: #AAB4D0;
}

.brand {
    font-size: 27px;
    font-weight: 800;
    letter-spacing: 2px;
    background: linear-gradient(90deg, #A58CFF, #36D7E8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #929DBA;
    font-size: 12px;
}

.metric-card {
    background: linear-gradient(135deg, #151D38, #10172B);
    border: 1px solid #27345B;
    border-radius: 17px;
    padding: 22px;
    min-height: 130px;
}

.metric-label {
    color: #AAB4D0;
    font-size: 13px;
    margin-bottom: 12px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 800;
}

.metric-note {
    color: #42D9C8;
    font-size: 12px;
    margin-top: 8px;
}

.section-card {
    background: #11182D;
    border: 1px solid #263252;
    border-radius: 17px;
    padding: 22px;
}

div[data-testid="stButton"] button,
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #765BFF, #269EDB);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
}

div[data-testid="stButton"] button:hover,
div[data-testid="stFormSubmitButton"] button:hover {
    border: 1px solid #9D8DFF;
    color: white;
}

div[data-testid="stMetric"] {
    background: #151D38;
    padding: 15px;
    border: 1px solid #27345B;
    border-radius: 13px;
}

[data-testid="stMetricValue"] {
    color: white;
}

hr {
    border-color: #263252;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    for path in MODEL_PATHS:

        if path.exists():
            return joblib.load(path)

    return None


model = load_model()

# ==========================================
# 4. HISTORY FUNCTIONS
# ==========================================

def load_history():

    if HISTORY_FILE.exists():

        try:
            return pd.read_csv(HISTORY_FILE)

        except Exception:
            return pd.DataFrame()

    return pd.DataFrame(
        columns=[
            "Customer Name",
            "Churn Probability",
            "Risk Level",
            "Prediction Date"
        ]
    )


def save_prediction(name, probability, risk):

    history = load_history()

    new_record = pd.DataFrame([{
        "Customer Name": name,
        "Churn Probability": round(probability * 100, 2),
        "Risk Level": risk,
        "Prediction Date": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }])

    history = pd.concat(
        [history, new_record],
        ignore_index=True
    )

    history.to_csv(HISTORY_FILE, index=False)

# ==========================================
# 5. HELPER FUNCTIONS
# ==========================================

def metric_card(label, value, note):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def get_risk(probability):

    if probability >= 0.60:
        return "High"

    elif probability >= 0.30:
        return "Medium"

    return "Low"


def recommendations(probability, contract, tenure, support):

    result = []

    if probability >= 0.60:

        result.append(
            "Prioritize this customer for a retention campaign."
        )

        result.append(
            "Consider offering a personalized loyalty incentive."
        )

    if contract == "Month-to-month":

        result.append(
            "Offer a longer-term contract with suitable benefits."
        )

    if tenure <= 6:

        result.append(
            "Provide onboarding support and improve early engagement."
        )

    if support == "No":

        result.append(
            "Consider offering technical support options."
        )

    if not result:

        result.append(
            "Maintain customer engagement and monitor satisfaction."
        )

    return result


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="brand">✦ RETENZA AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Customer Intelligence Platform</p>',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard",
            "Customer Prediction",
            "Customer Analysis",
            "Prediction History",
            "Risk Analytics",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    if model is not None:
        st.success("AI Model Connected")
    else:
        st.error("AI Model Not Found")

    st.caption("RETENZA AI • Version 2.0")


# ==========================================
# 7. DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("Dashboard")

    st.markdown(
        "### Welcome to RETENZA AI"
    )

    st.markdown(
        "Understand customer behavior. Predict churn. Improve retention."
    )

    st.divider()

    history = load_history()

    total_predictions = len(history)

    high_count = 0
    medium_count = 0
    low_count = 0

    if total_predictions > 0:

        high_count = int(
            (history["Risk Level"] == "High").sum()
        )

        medium_count = int(
            (history["Risk Level"] == "Medium").sum()
        )

        low_count = int(
            (history["Risk Level"] == "Low").sum()
        )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL CUSTOMERS",
            "7,043",
            "Historical dataset"
        )

    with c2:
        metric_card(
            "TOTAL PREDICTIONS",
            f"{total_predictions:,}",
            "Saved predictions"
        )

    with c3:
        metric_card(
            "HIGH RISK",
            f"{high_count:,}",
            "Saved high-risk cases"
        )

    with c4:
        metric_card(
            "MODEL ROC-AUC",
            "84.13%",
            "Evaluation result"
        )

    st.write("")

    left, right = st.columns(2)

    with left:

        st.markdown("### Historical Customer Distribution")

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Stayed", "Churned"],
                    values=[5174, 1869],
                    hole=0.68,
                    marker=dict(
                        colors=["#35C9C1", "#8869FF"]
                    )
                )
            ]
        )

        fig.update_layout(
            paper_bgcolor="#11182D",
            plot_bgcolor="#11182D",
            font_color="#EAF0FF"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.markdown("### Model Performance")

        scores = pd.DataFrame({
            "Metric": ["Accuracy", "ROC-AUC"],
            "Score": [73.81, 84.13]
        })

        fig = px.bar(
            scores,
            x="Metric",
            y="Score",
            color="Metric",
            text="Score",
            color_discrete_sequence=[
                "#8068FF",
                "#28C8D9"
            ]
        )

        fig.update_layout(
            paper_bgcolor="#11182D",
            plot_bgcolor="#11182D",
            font_color="#EAF0FF",
            showlegend=False,
            yaxis_range=[0, 100]
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "Historical dataset statistics are separate from live prediction history."
    )

    st.markdown("### Latest Predictions")

    if total_predictions > 0:

        st.dataframe(
            history.tail(5).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No predictions have been saved yet.")


# ==========================================
# 8. CUSTOMER PREDICTION
# ==========================================

elif page == "Customer Prediction":

    st.title("Customer Prediction")

    st.markdown(
        "Enter customer information to estimate churn probability."
    )

    if model is None:

        st.error(
            "Model not found. Check your model file in Google Drive."
        )

        st.stop()

    st.divider()

    with st.form("customer_form"):

        st.markdown("### Customer Information")

        customer_name = st.text_input(
            "Customer Name",
            placeholder="Enter customer name or ID"
        )

        c1, c2, c3 = st.columns(3)

        with c1:

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

        with c2:

            senior = st.selectbox(
                "Senior Citizen",
                [0, 1]
            )

        with c3:

            partner = st.selectbox(
                "Partner",
                ["Yes", "No"]
            )

        c1, c2 = st.columns(2)

        with c1:

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"]
            )

        with c2:

            tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=100,
                value=12
            )

        st.divider()

        st.markdown("### Services")

        c1, c2 = st.columns(2)

        with c1:

            phone = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with c2:

            device = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.divider()

        st.markdown("### Contract & Billing")

        c1, c2 = st.columns(2)

        with c1:

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
            )

            paperless = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"]
            )

        with c2:

            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ]
            )

            monthly = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=1000.0,
                value=70.0
            )

        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=100000.0,
            value=float(monthly * tenure)
        )

        submitted = st.form_submit_button(
            "✦ Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        if not customer_name.strip():

            st.warning("Please enter a customer name or ID.")

        else:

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
                "DeviceProtection": device,
                "TechSupport": support,
                "StreamingTV": tv,
                "StreamingMovies": movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": total

            }])

            try:

                probability = float(
                    model.predict_proba(customer)[0][1]
                )

                risk = get_risk(probability)

                save_prediction(
                    customer_name.strip(),
                    probability,
                    risk
                )

                st.divider()

                st.markdown("## Prediction Results")

                a, b = st.columns(2)

                with a:

                    st.metric(
                        "Churn Probability",
                        f"{probability * 100:.2f}%"
                    )

                with b:

                    st.metric(
                        "Risk Classification",
                        risk.upper()
                    )

                st.progress(probability)

                if risk == "High":

                    st.error("High estimated churn risk")

                elif risk == "Medium":

                    st.warning("Medium estimated churn risk")

                else:

                    st.success("Low estimated churn risk")

                st.markdown("### AI Recommendations")

                for item in recommendations(
                    probability,
                    contract,
                    tenure,
                    support
                ):

                    st.markdown(f"- {item}")

                st.success(
                    "Prediction saved successfully in Prediction History."
                )

                st.caption(
                    "Predictions are estimates, not guarantees of future behavior."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")


# ==========================================
# 9. CUSTOMER ANALYSIS
# ==========================================

elif page == "Customer Analysis":

    st.title("Customer Analysis")

    st.markdown(
        "Explore and analyze the historical customer dataset."
    )

    uploaded = st.file_uploader(
        "Upload Telco Customer Churn CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:

            df = pd.read_csv(uploaded)

            st.success("Dataset loaded successfully!")

            c1, c2, c3 = st.columns(3)

            with c1:

                st.metric(
                    "Total Records",
                    f"{len(df):,}"
                )

            with c2:

                st.metric(
                    "Total Features",
                    len(df.columns)
                )

            with c3:

                st.metric(
                    "Missing Values",
                    int(df.isna().sum().sum())
                )

            st.markdown("### Dataset Preview")

            st.dataframe(
                df.head(20),
                use_container_width=True
            )

            if "Churn" in df.columns:

                st.markdown("### Churn Distribution")

                counts = (
                    df["Churn"]
                    .value_counts()
                    .reset_index()
                )

                counts.columns = [
                    "Churn",
                    "Customers"
                ]

                fig = px.pie(
                    counts,
                    names="Churn",
                    values="Customers",
                    hole=0.6,
                    color_discrete_sequence=[
                        "#8068FF",
                        "#32C9C1"
                    ]
                )

                fig.update_layout(
                    paper_bgcolor="#11182D",
                    font_color="#EAF0FF"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            if (
                "Contract" in df.columns
                and "Churn" in df.columns
            ):

                st.markdown("### Churn by Contract")

                fig = px.histogram(
                    df,
                    x="Contract",
                    color="Churn",
                    barmode="group",
                    color_discrete_sequence=[
                        "#8068FF",
                        "#32C9C1"
                    ]
                )

                fig.update_layout(
                    paper_bgcolor="#11182D",
                    plot_bgcolor="#11182D",
                    font_color="#EAF0FF"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.download_button(
                "Download Dataset CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="customer_dataset.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"Dataset error: {e}")

    else:

        st.info(
            "Upload the Telco Customer Churn CSV file to start analysis."
        )


# ==========================================
# 10. PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.title("Prediction History")

    st.markdown(
        "View and manage previously saved customer predictions."
    )

    history = load_history()

    st.divider()

    if history.empty:

        st.info(
            "No prediction history available. "
            "Run your first customer prediction."
        )

    else:

        total = len(history)

        high = int(
            (history["Risk Level"] == "High").sum()
        )

        medium = int(
            (history["Risk Level"] == "Medium").sum()
        )

        low = int(
            (history["Risk Level"] == "Low").sum()
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:

            st.metric("Total Predictions", total)

        with c2:

            st.metric("High Risk", high)

        with c3:

            st.metric("Medium Risk", medium)

        with c4:

            st.metric("Low Risk", low)

        st.markdown("### Search Customer")

        search = st.text_input(
            "Search by customer name or ID"
        )

        filtered = history.copy()

        if search:

            filtered = filtered[
                filtered["Customer Name"]
                .astype(str)
                .str.contains(search, case=False, na=False)
            ]

        st.markdown("### Prediction Records")

        st.dataframe(
            filtered.sort_values(
                "Prediction Date",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        csv_data = history.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Download Prediction History",
            data=csv_data,
            file_name="retenza_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "History is stored in prediction_history.csv."
        )


# ==========================================
# 11. RISK ANALYTICS
# ==========================================

elif page == "Risk Analytics":

    st.title("Risk Analytics")

    st.markdown(
        "Analyze customer risk levels based on saved predictions."
    )

    history = load_history()

    if history.empty:

        st.info(
            "No saved predictions available for analysis."
        )

    else:

        risk_counts = (
            history["Risk Level"]
            .value_counts()
            .reindex(
                ["High", "Medium", "Low"],
                fill_value=0
            )
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Level",
            "Customers"
        ]

        left, right = st.columns(2)

        with left:

            st.markdown("### Risk Distribution")

            fig = px.pie(
                risk_counts,
                names="Risk Level",
                values="Customers",
                hole=0.65,
                color="Risk Level",
                color_discrete_map={
                    "High": "#FF5B70",
                    "Medium": "#FFB84D",
                    "Low": "#32C9A8"
                }
            )

            fig.update_layout(
                paper_bgcolor="#11182D",
                font_color="#EAF0FF"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.markdown("### Customers by Risk")

            fig = px.bar(
                risk_counts,
                x="Risk Level",
                y="Customers",
                color="Risk Level",
                text="Customers",
                color_discrete_map={
                    "High": "#FF5B70",
                    "Medium": "#FFB84D",
                    "Low": "#32C9A8"
                }
            )

            fig.update_layout(
                paper_bgcolor="#11182D",
                plot_bgcolor="#11182D",
                font_color="#EAF0FF",
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.markdown("### Average Churn Probability")

        average = history[
            "Churn Probability"
        ].mean()

        st.metric(
            "Average Churn Probability",
            f"{average:.2f}%"
        )

        st.markdown("### Risk Summary")

        st.dataframe(
            risk_counts,
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# 12. ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("About RETENZA AI")

    st.markdown("""
    <div class="section-card">

    <h2>✦ RETENZA AI</h2>

    <p>
    An AI-powered customer intelligence platform designed
    to estimate customer churn risk and support business
    retention decisions.
    </p>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("### Core Features")

        st.markdown("""
        - Customer churn prediction
        - Risk classification
        - AI-based recommendations
        - Customer data analysis
        - Prediction history
        - Risk analytics
        - CSV report export
        """)

    with c2:

        st.markdown("### Technologies")

        st.markdown("""
        - Python
        - Pandas
        - NumPy
        - Scikit-learn
        - Streamlit
        - Plotly
        - Joblib
        """)

    st.divider()

    st.markdown("### Model Information")

    st.write("""
    Algorithm: Logistic Regression

    Dataset: Telco Customer Churn

    Accuracy: 73.81%

    ROC-AUC: 84.13%
    """)

    st.info(
        "RETENZA AI uses machine learning to support customer "
        "retention decisions. Predictions are estimates and "
        "should be reviewed alongside other business information."
    )

    st.caption(
        "RETENZA AI | Turning Data Into Better Decisions"
    )
