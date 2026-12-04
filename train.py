import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# 1. Load Data
df = pd.read_csv("data/ecommerce_churn.csv")

# 2. Feature Engineering (tailored to your dataset columns)
df["Cashback_Per_Tenure"] = df["CashbackAmount"] / (df["Tenure"].fillna(0) + 1)
df["Recency_Tenure_Ratio"] = df["DaySinceLastOrder"].fillna(0) / (df["Tenure"].fillna(0) + 1)

X = df.drop(columns=["Churn"])
y = df["Churn"]

num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

# 3. Stratified Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 4. Preprocessing Pipeline
num_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", num_transformer, num_cols),
    ("cat", cat_transformer, cat_cols),
])

# 5. Baseline Model (Logistic Regression)
baseline = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
])
baseline.fit(X_train, y_train)
base_probs = baseline.predict_proba(X_test)[:, 1]
base_preds = baseline.predict(X_test)
print(f"Baseline Logistic Regression -> ROC-AUC: {roc_auc_score(y_test, base_probs):.4f} | Recall: {recall_score(y_test, base_preds):.4f}")

# 6. Final Model (XGBoost)
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        scale_pos_weight=pos_weight,
        random_state=42,
        eval_metric="logloss",
    )),
])
xgb_pipeline.fit(X_train, y_train)
xgb_probs = xgb_pipeline.predict_proba(X_test)[:, 1]
xgb_preds = xgb_pipeline.predict(X_test)
print(f"XGBoost Model                -> ROC-AUC: {roc_auc_score(y_test, xgb_probs):.4f} | Recall: {recall_score(y_test, xgb_preds):.4f}")

# 7. Save Pipeline & Feature Defaults
joblib.dump(
    {"pipeline": xgb_pipeline, "defaults": X_train.mode().iloc[0].to_dict()},
    "models/xgb_churn_model.pkl",
)
print("Saved model pipeline to models/xgb_churn_model.pkl")