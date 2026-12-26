# Loan Prediction Web Application Using Machine Learning

Interactive Streamlit web application built by **Priyansh Jain (TCA2471027)** as part of the Data Analytics internship at **ELiteTech Intern**.

## Project Files
- `Loan-Prediction.ipynb` — Exploratory data analysis, feature engineering (`Total Income`, `TotalIncomeLog`, `Income_Per_Dependent`), model comparison (6 classifiers), and pickle export.
- `Train.csv` — Historical loan application dataset (614 records, 13 columns).
- `loan_prediction_model.pkl` — Trained `LogisticRegression` model (86.18% test accuracy).
- `loan_encoder.pkl` — Fitted `OneHotEncoder` for categorical features.
- `loan_scaler.pkl` — Fitted `StandardScaler` for numerical features.
- `app.py` — Streamlit web application for real-time advisory loan prediction and model comparison.
- `requirements.txt` — Python dependencies.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
