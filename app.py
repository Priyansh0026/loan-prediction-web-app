from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Loan Prediction Web Application",
    page_icon=":material/account_balance:",
    layout="centered",
)

BASE_DIR = Path(__file__).resolve().parent

NUMERICAL_COLS = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Total Income",
    "TotalIncomeLog",
    "Income_Per_Dependent",
]

CATEGORICAL_COLS = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Credit_History",
    "Property_Area",
]

MODEL_COMPARISON = pd.DataFrame(
    {
        "Model": [
            "Logistic Regression",
            "SVM (RBF)",
            "Naive Bayes",
            "Random Forest",
            "KNN (k=5)",
            "Decision Tree",
        ],
        "Accuracy (%)": [86.18, 84.55, 84.55, 83.74, 78.05, 73.17],
        "Precision (%)": [84.00, 82.35, 83.67, 85.71, 78.43, 85.14],
        "Recall (%)": [98.82, 98.82, 96.47, 91.76, 94.12, 74.12],
        "F1 Score (%)": [90.80, 89.84, 89.62, 88.64, 85.56, 79.25],
    }
)


def _train_fallback_artifacts():
    """Rebuild preprocessing and Logistic Regression pipeline if pickle versions differ in cloud."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df = pd.read_csv(BASE_DIR / "Train.csv").drop(columns=["Loan_ID"])
    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].median())
    for col in ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History"]:
        df[col] = df[col].fillna(df[col].mode()[0])

    df["Dependents"] = df["Dependents"].replace("3+", 3.0).astype(float)
    df["Credit_History"] = df["Credit_History"].astype(float)
    df["Total Income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["TotalIncomeLog"] = np.log1p(df["Total Income"])
    df["Income_Per_Dependent"] = df["Total Income"] / (df["Dependents"] + 1.0)

    x = df.drop(columns=["Loan_Status"])
    y = df["Loan_Status"]
    x_train, _, y_train, _ = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    x_train_num = scaler.fit_transform(x_train[NUMERICAL_COLS])
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    x_train_cat = encoder.fit_transform(x_train[CATEGORICAL_COLS])
    x_train_proc = np.concatenate([x_train_num, x_train_cat], axis=1)

    model = LogisticRegression(max_iter=1000)
    model.fit(x_train_proc, y_train)
    return model, encoder, scaler


@st.cache_resource
def load_artifacts():
    try:
        with open(BASE_DIR / "loan_prediction_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open(BASE_DIR / "loan_encoder.pkl", "rb") as f:
            encoder = pickle.load(f)
        with open(BASE_DIR / "loan_scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        return model, encoder, scaler
    except Exception:
        return _train_fallback_artifacts()


@st.cache_data(ttl="1h")
def load_dataset():
    csv_path = BASE_DIR / "Train.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return None


def prepare_features(
    gender: str,
    married: str,
    dependents_label: str,
    education: str,
    self_employed: str,
    applicant_income: float,
    coapplicant_income: float,
    loan_amount: float,
    loan_term: float,
    credit_history_label: str,
    property_area: str,
):
    dependents_val = 3.0 if dependents_label == "3+" else float(dependents_label)
    credit_history_val = 1.0 if credit_history_label.startswith("1") else 0.0
    total_income = float(applicant_income) + float(coapplicant_income)
    total_income_log = float(np.log1p(total_income))
    income_per_dependent = total_income / (dependents_val + 1.0)

    df_input = pd.DataFrame(
        [
            {
                "Gender": gender,
                "Married": married,
                "Dependents": dependents_val,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": float(applicant_income),
                "CoapplicantIncome": float(coapplicant_income),
                "LoanAmount": float(loan_amount),
                "Loan_Amount_Term": float(loan_term),
                "Credit_History": credit_history_val,
                "Property_Area": property_area,
                "Total Income": total_income,
                "TotalIncomeLog": total_income_log,
                "Income_Per_Dependent": income_per_dependent,
            }
        ]
    )
    return df_input


model, encoder, scaler = load_artifacts()
train_df = load_dataset()

st.title(":material/account_balance: Loan Prediction Web Application")
st.caption("Predict loan eligibility using Machine Learning — Logistic Regression pipeline (Priyansh Jain | TCA2471027)")

tab_predict, tab_insights = st.tabs(
    [":material/fact_check: Loan predictor", ":material/analytics: Model comparison & dataset"]
)

with tab_predict:
    with st.container(border=True):
        st.subheader(":material/person: Applicant details")
        col1, col2 = st.columns(2)
        with col1:
            gender = st.segmented_control(
                "Gender",
                options=["Male", "Female"],
                default="Male",
            ) or "Male"
            married = st.segmented_control(
                "Marital status",
                options=["Yes", "No"],
                default="Yes",
            ) or "Yes"
            education = st.segmented_control(
                "Education",
                options=["Graduate", "Not Graduate"],
                default="Graduate",
            ) or "Graduate"
        with col2:
            dependents_label = st.segmented_control(
                "Dependents",
                options=["0", "1", "2", "3+"],
                default="1",
            ) or "1"
            self_employed = st.segmented_control(
                "Self employed",
                options=["No", "Yes"],
                default="No",
            ) or "No"
            property_area = st.segmented_control(
                "Property area",
                options=["Urban", "Semiurban", "Rural"],
                default="Urban",
            ) or "Urban"

    with st.container(border=True):
        st.subheader(":material/payments: Financial & loan inputs")
        c1, c2 = st.columns(2)
        with c1:
            applicant_income = st.number_input(
                "Applicant income (monthly)",
                min_value=0,
                max_value=100000,
                value=5000,
                step=250,
            )
            coapplicant_income = st.number_input(
                "Co-applicant income (monthly)",
                min_value=0,
                max_value=100000,
                value=2000,
                step=250,
            )
            credit_history_label = st.selectbox(
                "Credit history",
                options=["1 — Meets guidelines (Good)", "0 — Does not meet guidelines"],
                index=0,
            )
        with c2:
            loan_amount = st.number_input(
                "Requested loan amount (in thousands)",
                min_value=9,
                max_value=1000,
                value=150,
                step=10,
            )
            loan_term = st.selectbox(
                "Loan repayment term (months)",
                options=[360, 240, 180, 120, 84, 60, 36, 12],
                index=0,
            )

    prepared_df = prepare_features(
        gender=gender,
        married=married,
        dependents_label=dependents_label,
        education=education,
        self_employed=self_employed,
        applicant_income=applicant_income,
        coapplicant_income=coapplicant_income,
        loan_amount=loan_amount,
        loan_term=loan_term,
        credit_history_label=credit_history_label,
        property_area=property_area,
    )

    with st.container(border=True):
        st.subheader(":material/tune: Engineered & current inputs")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Income", f"{prepared_df['Total Income'].iloc[0]:,.0f}")
        m2.metric("TotalIncomeLog (log1p)", f"{prepared_df['TotalIncomeLog'].iloc[0]:.4f}")
        m3.metric("Income / Dependent", f"{prepared_df['Income_Per_Dependent'].iloc[0]:,.1f}")

        summary_display = pd.DataFrame(
            [
                {
                    "Gender": gender,
                    "Married": married,
                    "Dep.": dependents_label,
                    "Education": education,
                    "Self Emp.": self_employed,
                    "Credit": "1" if credit_history_label.startswith("1") else "0",
                    "Area": property_area,
                    "Loan": int(loan_amount),
                    "Term": int(loan_term),
                }
            ]
        )
        st.dataframe(summary_display, hide_index=True, width="stretch")

    predict_clicked = st.button(
        "Predict loan status",
        type="primary",
        icon=":material/model_training:",
        width="stretch",
    )

    if "has_predicted" not in st.session_state:
        st.session_state["has_predicted"] = True

    if predict_clicked:
        st.session_state["has_predicted"] = True

    if st.session_state["has_predicted"]:
        x_scaled = scaler.transform(prepared_df[NUMERICAL_COLS])
        x_encoded = encoder.transform(prepared_df[CATEGORICAL_COLS])
        x_final = np.concatenate([x_scaled, x_encoded], axis=1)

        pred = model.predict(x_final)[0]
        proba = model.predict_proba(x_final)[0]
        classes = list(model.classes_)
        p_approve = float(proba[classes.index("Y")] * 100.0)
        p_reject = float(proba[classes.index("N")] * 100.0)

        with st.container(border=True):
            st.subheader(":material/verified: Prediction result")
            if pred == "Y":
                st.success(
                    "Loan Status: Approved (Y) — Applicant profile aligns with historical approval criteria.",
                    icon=":material/check_circle:",
                )
            else:
                st.error(
                    "Loan Status: Not Approved (N) — Applicant profile carries elevated rejection risk.",
                    icon=":material/cancel:",
                )

            r1, r2 = st.columns(2)
            r1.metric("Approval probability (Y)", f"{p_approve:.2f}%")
            r2.metric("Rejection probability (N)", f"{p_reject:.2f}%")
            st.progress(min(max(int(round(p_approve)), 0), 100), text=f"Estimated approval confidence: {p_approve:.1f}%")
            st.caption(
                "Advisory note: Predictions are generated by the Logistic Regression model trained on 491 records "
                "and are intended for educational analysis, not automated lending decisions."
            )

with tab_insights:
    with st.container(border=True):
        st.subheader(":material/leaderboard: Classifier comparison (held-out test set: 123 records)")
        st.dataframe(MODEL_COMPARISON, hide_index=True, width="stretch")
        st.bar_chart(
            MODEL_COMPARISON.set_index("Model")[["Accuracy (%)", "F1 Score (%)"]],
            width="stretch",
        )

    if train_df is not None:
        with st.container(border=True):
            st.subheader(":material/dataset: Training dataset overview (Train.csv)")
            d1, d2, d3 = st.columns(3)
            d1.metric("Total records", f"{len(train_df)}")
            d2.metric("Approved (Y)", f"{(train_df['Loan_Status'] == 'Y').sum()}")
            d3.metric("Not Approved (N)", f"{(train_df['Loan_Status'] == 'N').sum()}")
            st.dataframe(train_df.head(10), hide_index=True, width="stretch")
