
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}
.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #183153;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.markdown(
    '<div class="main-title">📊 Customer Churn Prediction & Analytics</div>',
    unsafe_allow_html=True
)

st.write(
    "Analyze customer behavior, understand churn patterns, "
    "and predict customers who may leave the company."
)

st.divider()

# --------------------------------------------------
# SAMPLE DATASET
# --------------------------------------------------

@st.cache_data
def create_dataset():

    np.random.seed(42)

    n = 1200

    data = pd.DataFrame({
        "CustomerID": range(1001, 1001 + n),
        "Age": np.random.randint(18, 70, n),
        "Tenure": np.random.randint(1, 72, n),
        "MonthlyCharges": np.random.randint(20, 120, n),
        "TotalCharges": np.random.randint(100, 8000, n),
        "Contract": np.random.choice(
            ["Month-to-month", "One year", "Two year"],
            n,
            p=[0.55, 0.25, 0.20]
        ),
        "InternetService": np.random.choice(
            ["Fiber optic", "DSL", "No internet"],
            n
        ),
        "PaymentMethod": np.random.choice(
            ["Electronic check", "Credit card", "Bank transfer"],
            n
        )
    })

    churn_probability = (
        0.15
        + (data["Contract"] == "Month-to-month") * 0.35
        + (data["Tenure"] < 12) * 0.20
        + (data["MonthlyCharges"] > 85) * 0.10
        - (data["Contract"] == "Two year") * 0.20
    )

    churn_probability = np.clip(
        churn_probability, 0.02, 0.90
    )

    data["Churn"] = np.random.binomial(
        1, churn_probability
    )

    return data


df = create_dataset()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Dashboard Controls")

st.sidebar.write("Customer Churn Analytics")

st.sidebar.divider()

st.sidebar.subheader("Data Source")

uploaded_file = st.sidebar.file_uploader(
    "Upload your own CSV dataset (optional)",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        uploaded_df = pd.read_csv(uploaded_file)

        required_columns = [
            "CustomerID", "Age", "Tenure",
            "MonthlyCharges", "TotalCharges",
            "Contract", "InternetService",
            "PaymentMethod", "Churn"
        ]

        if all(col in uploaded_df.columns for col in required_columns):

            df = uploaded_df[required_columns].copy()

            df["Churn"] = df["Churn"].replace({
                "Yes": 1, "No": 0
            })

            df["Churn"] = pd.to_numeric(
                df["Churn"], errors="coerce"
            )

            df = df.dropna(subset=required_columns)

            if not df.empty and df["Churn"].isin([0, 1]).all():
                st.sidebar.success("CSV dataset loaded!")
            else:
                st.sidebar.error(
                    "Churn must contain Yes/No or 1/0 values."
                )
                df = create_dataset()

        else:
            st.sidebar.error(
                "CSV must contain the required columns."
            )
            df = create_dataset()

    except Exception as e:

        st.sidebar.error(f"Unable to read CSV: {e}")
        df = create_dataset()

else:

    st.sidebar.info("Using sample customer dataset.")

# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

df = df.copy()

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df["Churn"] = pd.to_numeric(
    df["Churn"], errors="coerce"
)

df = df.dropna()

df = df[df["Churn"].isin([0, 1])]

if df.empty:
    st.error("No valid customer records found.")
    st.stop()

df["Churn"] = df["Churn"].astype(int)

# --------------------------------------------------
# KEY PERFORMANCE INDICATORS
# --------------------------------------------------

total_customers = len(df)

churned_customers = int(
    (df["Churn"] == 1).sum()
)

retained_customers = int(
    (df["Churn"] == 0).sum()
)

churn_rate = (
    churned_customers / total_customers
) * 100

avg_monthly_charges = df["MonthlyCharges"].mean()

st.subheader("📌 Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")

col2.metric("Churned Customers", f"{churned_customers:,}")

col3.metric("Retention Rate", f"{100 - churn_rate:.1f}%")

col4.metric("Churn Rate", f"{churn_rate:.1f}%")

st.divider()

# --------------------------------------------------
# DATASET OVERVIEW
# --------------------------------------------------

st.subheader("📁 Customer Dataset")

with st.expander("View customer records"):

    st.dataframe(
        df,
        use_container_width=True
    )

    st.write("Dataset Shape:", df.shape)

    st.write("Missing Values:")

    st.dataframe(
        df.isnull().sum().rename("Missing Values")
    )

# --------------------------------------------------
# DATA VISUALIZATION
# --------------------------------------------------

st.subheader("📈 Customer Churn Analysis")

col1, col2 = st.columns(2)

with col1:

    st.markdown("**Churn Distribution**")

    churn_counts = df["Churn"].value_counts().sort_index()

    fig, ax = plt.subplots()

    ax.bar(
        ["Retained", "Churned"],
        [
            churn_counts.get(0, 0),
            churn_counts.get(1, 0)
        ]
    )

    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Churn Distribution")

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.markdown("**Churn by Contract Type**")

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"]
    )

    fig, ax = plt.subplots()

    contract_churn.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title("Churn by Contract")
    ax.set_ylabel("Number of Customers")
    ax.set_xlabel("Contract Type")
    ax.legend(["Retained", "Churned"])

    plt.xticks(rotation=20)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------------------------
# TENURE ANALYSIS
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    st.markdown("**Customer Tenure Distribution**")

    fig, ax = plt.subplots()

    ax.hist(
        df["Tenure"],
        bins=20
    )

    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Tenure")

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.markdown("**Monthly Charges by Churn Status**")

    fig, ax = plt.subplots()

    for churn_value, label in [(0, "Retained"), (1, "Churned")]:

        values = df.loc[
            df["Churn"] == churn_value,
            "MonthlyCharges"
        ]

        if not values.empty:
            ax.hist(
                values,
                bins=20,
                alpha=0.5,
                label=label
            )

    ax.set_xlabel("Monthly Charges")
    ax.set_ylabel("Number of Customers")
    ax.legend()
    ax.set_title("Monthly Charges Comparison")

    st.pyplot(fig)
    plt.close(fig)

st.divider()

# --------------------------------------------------
# MACHINE LEARNING
# --------------------------------------------------

st.subheader("🤖 Machine Learning Model")

st.write(
    "A Random Forest Classifier learns customer patterns "
    "and predicts possible churn."
)

feature_columns = [
    "Age",
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod"
]

X = df[feature_columns].copy()
y = df["Churn"]

if y.nunique() < 2 or len(df) < 10:

    st.error(
        "The dataset needs at least 10 records and both churn classes."
    )
    st.stop()

# Encode categorical columns

encoders = {}

for column in [
    "Contract",
    "InternetService",
    "PaymentMethod"
]:

    encoder = LabelEncoder()

    X[column] = encoder.fit_transform(
        X[column].astype(str)
    )

    encoders[column] = encoder

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train model

model = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# Predictions

y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

col1, col2 = st.columns(2)

col1.metric(
    "Model Accuracy",
    f"{accuracy * 100:.2f}%"
)

col2.metric(
    "Training Records",
    len(X_train)
)

# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

st.markdown("### 📊 Model Evaluation")

col1, col2 = st.columns(2)

with col1:

    st.write("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    fig, ax = plt.subplots()

    ax.imshow(cm)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Retained", "Churned"])
    ax.set_yticklabels(["Retained", "Churned"])

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, cm[i, j],
                ha="center",
                va="center"
            )

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.write("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Retained", "Churned"],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

st.subheader("⭐ Important Churn Factors")

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

fig, ax = plt.subplots()

ax.barh(
    importance["Feature"],
    importance["Importance"]
)

ax.set_xlabel("Importance")
ax.set_title("Feature Importance")

ax.invert_yaxis()

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)

st.dataframe(
    importance,
    use_container_width=True
)

st.divider()

# --------------------------------------------------
# INDIVIDUAL CUSTOMER PREDICTION
# --------------------------------------------------

st.subheader("🔮 Predict Customer Churn")

st.write(
    "Enter customer details to estimate the likelihood of churn."
)

col1, col2, col3 = st.columns(3)

with col1:

    age = st.number_input(
        "Customer Age",
        min_value=18,
        max_value=100,
        value=30
    )

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=120,
        value=12
    )

with col2:

    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        max_value=10000.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        max_value=100000.0,
        value=840.0
    )

with col3:

    contract = st.selectbox(
        "Contract Type",
        encoders["Contract"].classes_.tolist()
    )

    internet = st.selectbox(
        "Internet Service",
        encoders["InternetService"].classes_.tolist()
    )

    payment = st.selectbox(
        "Payment Method",
        encoders["PaymentMethod"].classes_.tolist()
    )

if st.button(
    "🔍 Predict Customer Churn",
    use_container_width=True
):

    customer = pd.DataFrame([{
        "Age": age,
        "Tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Contract": encoders["Contract"].transform([contract])[0],
        "InternetService": encoders["InternetService"].transform([internet])[0],
        "PaymentMethod": encoders["PaymentMethod"].transform([payment])[0]
    }])

    prediction = model.predict(customer)[0]

    probability = model.predict_proba(customer)[0][1] * 100

    if prediction == 1:

        st.error(
            f"⚠️ High churn risk: Model predicts this customer may leave. "
            f"Estimated churn probability: {probability:.2f}%"
        )

        st.info(
            "Business suggestion: Consider customer feedback, "
            "service improvements and suitable retention offers."
        )

    else:

        st.success(
            f"✅ Low churn risk: Model predicts this customer will stay. "
            f"Estimated churn probability: {probability:.2f}%"
        )

# --------------------------------------------------
# BUSINESS INSIGHTS
# --------------------------------------------------

st.divider()

st.subheader("💡 Business Insights")

contract_rates = (
    df.groupby("Contract")["Churn"].mean() * 100
).sort_values(ascending=False)

if not contract_rates.empty:

    highest_contract = contract_rates.index[0]

    st.write(
        f"- Highest churn rate by contract type: **{highest_contract}** "
        f"({contract_rates.iloc[0]:.1f}%)."
    )

short_tenure = df[df["Tenure"] < 12]

if not short_tenure.empty:

    short_tenure_rate = short_tenure["Churn"].mean() * 100

    st.write(
        f"- Churn rate among customers with less than 12 months tenure: "
        f"**{short_tenure_rate:.1f}%**."
    )

st.write(
    "- Use the model's predictions to identify customers who may need "
    "retention support. Validate predictions before taking business action."
)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Customer Churn Prediction & Analytics | "
    "Built with Python, Streamlit and Machine Learning"
)
