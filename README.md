# E-Commerce Customer Churn Predictor

An end-to-end machine learning classification pipeline and interactive Streamlit web application that predicts 30-day customer churn risk so retention teams can proactively intervene with targeted offers.

## Business Problem
Acquiring new e-commerce customers costs significantly more than retaining existing ones. This project identifies high-risk shoppers before cancellation using behavioral, satisfaction, and recency signals.

## Feature Engineering & Pipeline
- **Engineered Features:** `Cashback_Per_Tenure` (`CashbackAmount / (Tenure + 1)`) and `Recency_Tenure_Ratio` (`DaySinceLastOrder / (Tenure + 1)`)
- **Preprocessing:** Scikit-learn `ColumnTransformer` with median/mode imputation, `StandardScaler` for numerical features, and `OneHotEncoder(handle_unknown="ignore")` for categorical features
- **Class Imbalance Handling:** Stratified train-test split and `scale_pos_weight` tuning in XGBoost

## Model Evaluation (Test Set)

| Model | ROC-AUC | Recall |
| :--- | :---: | :---: |
| Logistic Regression (Baseline) | 0.9013 | 0.8296 |
| **XGBoost Classifier (Final)** | **0.9415** | **0.8444** |

## Run Locally
pip install -r requirements.txt
python train.py
streamlit run app.py
