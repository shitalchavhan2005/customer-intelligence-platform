import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #F5F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stSidebar"] * {
    color: #F9FAFB;
}

.dashboard-title {
    font-size: 32px;
    font-weight: 800;
    color: #111827;
    margin-bottom: 0px;
}

.dashboard-subtitle {
    color: #64748B;
    font-size: 14px;
    margin-bottom: 25px;
}

.kpi-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E5E7EB;
    box-shadow: 0px 3px 12px rgba(0,0,0,0.04);
}

.kpi-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #111827;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

.section-title {
    color: #111827;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 15px;
}

.info-box {
    background: #EFF6FF;
    padding: 15px;
    border-left: 4px solid #2563EB;
    border-radius: 8px;
    color: #1E3A8A;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MODEL AND DATA
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/churn_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("data/cleaned_customer_data.csv")

@st.cache_resource
def load_segment_model():
    return joblib.load("models/segment_model.pkl")

try:
    model = load_model()
    df = load_data()
    segment_model = load_segment_model()

except FileNotFoundError:
    st.error(
        "Model or dataset missing. "
        "Run the model training script first."
    )
    st.stop()


# ==========================================
# 4. VALIDATE DATA
# ==========================================

if "Churn" not in df.columns:
    st.error("Churn target column is missing.")
    st.stop()

if not set(df["Churn"].dropna().unique()).issubset(
    {"Yes", "No"}
):
    st.error("Unexpected values in the Churn column.")
    st.stop()

X = df.drop(columns=["Churn"])

try:
    probabilities = model.predict_proba(X)[:, 1]
except Exception as error:
    st.error(f"Prediction failed: {error}")
    st.stop()

df = df.copy()

df["Churn_Probability"] = probabilities

# Initial illustrative risk thresholds
df["Risk_Level"] = np.select(
    [
        df["Churn_Probability"] <= 0.35,
        df["Churn_Probability"] <= 0.65
    ],
    ["Low", "Medium"],
    default="High"
)

df["Predicted_Churn"] = (
    df["Churn_Probability"] >= 0.50
).astype(int)


# ==========================================
# 5. SIDEBAR
# ==========================================

st.sidebar.markdown(
    "## 🧠 Customer Intelligence"
)

st.sidebar.caption("AI Analytics Platform")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Churn Analytics",
        "Risk Analysis",
        "Customer Explorer",
        "New Customer Prediction",
        "Customer Segmentation",
        "Model Information"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Filters")

selected_risks = st.sidebar.multiselect(
    "Customer Risk",
    ["Low", "Medium", "High"],
    default=["Low", "Medium", "High"]
)

contract_options = (
    sorted(df["Contract"].dropna().unique().tolist())
    if "Contract" in df.columns else []
)

selected_contracts = st.sidebar.multiselect(
    "Contract Type",
    contract_options,
    default=contract_options
)

filtered_df = df[
    df["Risk_Level"].isin(selected_risks)
].copy()

if "Contract" in df.columns:
    filtered_df = filtered_df[
        filtered_df["Contract"].isin(selected_contracts)
    ]

st.sidebar.divider()

st.sidebar.caption(
    "Built with Python | Scikit-learn | Streamlit"
)


# ==========================================
# 6. HEADER
# ==========================================

st.markdown(
    '<div class="dashboard-title">'
    'Customer Intelligence Platform'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'AI-Powered Customer Churn Prediction & Analytics'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    "Historical dataset analysis • Model-based churn estimates"
)

st.divider()


# ==========================================
# 7. OVERVIEW PAGE
# ==========================================

if page == "Overview":

    st.markdown(
        '<div class="section-title">'
        'Business Overview'
        '</div>',
        unsafe_allow_html=True
    )

    total = len(filtered_df)

    churned = (
        filtered_df["Churn"] == "Yes"
    ).sum()

    churn_rate = (
        churned / total * 100 if total else 0
    )

    high_risk = (
        filtered_df["Risk_Level"] == "High"
    ).sum()

    avg_risk = (
        filtered_df["Churn_Probability"].mean() * 100
        if total else 0
    )

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    kpis = [
        (c1, "👥", "Total Customers", f"{total:,}"),
        (c2, "📉", "Actual Churn Rate", f"{churn_rate:.2f}%"),
        (c3, "⚠️", "High Risk Customers", f"{high_risk:,}"),
        (c4, "🎯", "Average Predicted Risk", f"{avg_risk:.2f}%")
    ]

    for col, emoji, label, value in kpis:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{emoji} {label}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("")
    st.divider()

    # CHARTS

    st.markdown("### Customer Insights")

    col1, col2 = st.columns(2)

    with col1:

        churn_counts = (
            filtered_df["Churn"]
            .value_counts()
            .rename_axis("Churn")
            .reset_index(name="Customers")
        )

        fig = px.pie(
            churn_counts,
            names="Churn",
            values="Customers",
            hole=0.55,
            title="Actual Churn Distribution",
            color="Churn",
            color_discrete_map={
                "Yes": "#EF4444",
                "No": "#2563EB"
            }
        )

        fig.update_layout(
            template="plotly_white",
            legend_title_text="Churn Status"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        risk_counts = (
            filtered_df["Risk_Level"]
            .value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
            .rename_axis("Risk")
            .reset_index(name="Customers")
        )

        fig = px.bar(
            risk_counts,
            x="Risk",
            y="Customers",
            color="Risk",
            title="Predicted Customer Risk",
            color_discrete_map={
                "Low": "#16A34A",
                "Medium": "#F59E0B",
                "High": "#EF4444"
            }
        )

        fig.update_layout(
            template="plotly_white",
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Actual churn represents historical outcomes. "
        "Predicted risk represents estimates from the ML model."
    )


# ==========================================
# 8. CHURN ANALYTICS PAGE
# ==========================================

elif page == "Churn Analytics":

    st.markdown("### 📊 Churn Analytics")

    if "Contract" in filtered_df.columns:

        contract_data = (
            filtered_df.groupby("Contract")["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index(name="Churn Rate")
        )

        fig = px.bar(
            contract_data,
            x="Contract",
            y="Churn Rate",
            color="Churn Rate",
            title="Churn Rate by Contract Type",
            color_continuous_scale="Blues"
        )

        fig.update_layout(template="plotly_white")

        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        if "tenure" in filtered_df.columns:

            fig = px.histogram(
                filtered_df,
                x="tenure",
                color="Churn",
                title="Customer Tenure Distribution",
                barmode="overlay",
                opacity=0.75
            )

            fig.update_layout(template="plotly_white")

            st.plotly_chart(fig, use_container_width=True)

    with col2:

        if "MonthlyCharges" in filtered_df.columns:

            fig = px.box(
                filtered_df,
                x="Churn",
                y="MonthlyCharges",
                color="Churn",
                title="Monthly Charges by Churn Status"
            )

            fig.update_layout(template="plotly_white")

            st.plotly_chart(fig, use_container_width=True)


# ==========================================
# 9. RISK ANALYSIS PAGE
# ==========================================

elif page == "Risk Analysis":

    st.markdown("### ⚠️ Customer Risk Analysis")

    risk_summary = (
        filtered_df["Risk_Level"]
        .value_counts()
        .reindex(["Low", "Medium", "High"], fill_value=0)
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Low Risk", int(risk_summary["Low"]))
    col2.metric("Medium Risk", int(risk_summary["Medium"]))
    col3.metric("High Risk", int(risk_summary["High"]))

    if "tenure" in filtered_df.columns and \
       "MonthlyCharges" in filtered_df.columns:

        fig = px.scatter(
            filtered_df,
            x="tenure",
            y="MonthlyCharges",
            color="Risk_Level",
            size="Churn_Probability",
            hover_data=["Churn_Probability"],
            title="Customer Risk Map",
            color_discrete_map={
                "Low": "#16A34A",
                "Medium": "#F59E0B",
                "High": "#EF4444"
            }
        )

        fig.update_layout(template="plotly_white")

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Highest predicted risk customers")

    high_risk_df = filtered_df[
        filtered_df["Risk_Level"] == "High"
    ].sort_values(
        "Churn_Probability",
        ascending=False
    ).head(20)

    st.dataframe(
        high_risk_df.drop(columns=["Churn"]),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# 10. CUSTOMER EXPLORER PAGE
# ==========================================

elif page == "Customer Explorer":

    st.markdown("### 👥 Customer Explorer")

    search = st.text_input(
        "Search customer by record number",
        placeholder="Example: 100"
    )

    display_df = filtered_df.copy()

    display_df.insert(
        0,
        "Customer Record",
        display_df.index + 1
    )

    if search.strip():

        if not search.strip().isdigit():
            st.warning("Enter a valid numeric record number.")
            display_df = display_df.iloc[0:0]
        else:
            display_df = display_df[
                display_df["Customer Record"] ==
                int(search.strip())
            ]

    st.write(f"Customers found: {len(display_df)}")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    csv = display_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Customer Data",
        data=csv,
        file_name="customer_predictions.csv",
        mime="text/csv"
    )

# ==========================================
# 11. NEW CUSTOMER PREDICTION
# ==========================================

elif page == "New Customer Prediction":

    st.markdown("### 🔮 New Customer Churn Prediction")

    st.write(
        "Enter customer information below to estimate "
        "their probability of leaving the company."
    )

    st.info(
        "Complete the customer details and click "
        "Predict Customer Churn."
    )

    # Customer input form
    with st.form("customer_prediction_form"):

        st.markdown("#### 👤 Personal Information")

        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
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

        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

        st.divider()

        st.markdown("#### 📱 Service Information")

        col1, col2 = st.columns(2)

        with col1:
            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"]
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"]
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"]
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"]
            )

        with col2:
            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"]
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"]
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"]
            )

        st.divider()

        st.markdown("#### 💳 Contract and Billing")

        col1, col2 = st.columns(2)

        with col1:
            contract = st.selectbox(
                "Contract Type",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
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
                max_value=1000.0,
                value=70.0,
                step=1.0
            )

        st.divider()

        st.markdown("#### 📊 Customer Account Information")

        col1, col2 = st.columns(2)

        with col1:
            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=120,
                value=12,
                step=1
            )

        with col2:
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=840.0,
                step=10.0
            )

        submitted = st.form_submit_button(
            "🔮 Predict Customer Churn",
            use_container_width=True
        )

    # ======================================
    # MAKE PREDICTION
    # ======================================

    if submitted:

        # Create input with exact training column names
        customer_data = pd.DataFrame([{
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
        }])

        try:

            # Predict probability
            probability = model.predict_proba(
                customer_data
            )[0][1]

            # Determine risk category
            if probability <= 0.35:
                risk = "Low"
                color = "success"

            elif probability <= 0.65:
                risk = "Medium"
                color = "warning"

            else:
                risk = "High"
                color = "error"

            prediction = (
                "Likely to Churn"
                if probability >= 0.50
                else "Less Likely to Churn"
            )

            st.divider()

            st.markdown("### 🎯 Prediction Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

            col2.metric(
                "Risk Category",
                risk
            )

            col3.metric(
                "Model Prediction",
                prediction
            )

            # Probability progress bar
            st.markdown("#### Churn Probability Score")

            st.progress(float(probability))

            st.write(
                f"Estimated probability: "
                f"{probability * 100:.2f}%"
            )

            if risk == "Low":
                st.success(
                    "Low estimated churn risk based on "
                    "the model's prediction."
                )

            elif risk == "Medium":
                st.warning(
                    "Medium estimated churn risk. "
                    "This customer may need further attention."
                )

            else:
                st.error(
                    "High estimated churn risk. "
                    "Consider reviewing this customer's "
                    "service experience."
                )

            # Show submitted customer details
            with st.expander("View Customer Information"):
                st.dataframe(
                    customer_data,
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as error:

            st.error(
                f"Prediction could not be completed: {error}"
            )


# ==========================================
# 12. MODEL INFORMATION PAGE
# ==========================================




elif page == "Model Information":

    st.markdown("### 🤖 Machine Learning Model")

    try:
        with open(
            "models/best_model_info.json",
            "r"
        ) as file:
            model_info = json.load(file)

        st.success(
            f"Selected Model: {model_info['best_model']}"
        )

        st.write(
            "Selection Metric:",
            model_info["selection_metric"]
        )

    except FileNotFoundError:

        st.warning(
            "Model information file was not found."
        )

    try:
        metrics = pd.read_csv(
            "models/model_comparison.csv"
        )

        st.markdown("#### Model Comparison")

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]

        available = [
            col for col in metric_columns
            if col in metrics.columns
        ]

        if available:

            chart_data = metrics.melt(
                id_vars="Model",
                value_vars=available,
                var_name="Metric",
                value_name="Score"
            )

            fig = px.bar(
                chart_data,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                title="Model Performance Comparison",
                range_y=[0, 1]
            )

            fig.update_layout(template="plotly_white")

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    except FileNotFoundError:

        st.warning(
            "Model comparison results are unavailable."
        )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center style='color:#64748B;'>"
    "Customer Intelligence Platform | "
    "Built with Python, Scikit-learn, "
    "Pandas, Plotly and Streamlit"
    "</center>",
    unsafe_allow_html=True
)
