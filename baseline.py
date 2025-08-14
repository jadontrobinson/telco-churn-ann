import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

CSV = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
#reads dataset, drops customerid (irrelevant), converts totalcharges to numbers 
# -- some blank causing it to be object, make ALL churn values lowercase yes/no
df = pd.read_csv(CSV)
df = df.drop(columns=["customerID"], errors="ignore")
df.columns = df.columns.str.strip()
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df["Churn"] = df["Churn"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).astype(int)

# split features and target (churn)
X = df.drop(columns=["Churn"])
y = df["Churn"]
#split training set so it cant memorize values
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
#split temp set to peek at 15% during validation, and do final test to other 15%
X_val,   X_test, y_val,   y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

#splits into columns of numbers and categories
num_cols = X_train.select_dtypes(include=["int64","float64"]).columns.tolist()
cat_cols = X_train.select_dtypes(include=["object","bool","category"]).columns.tolist()

#scales so numbers arent overvalued, also converts categories into 1s and 0s for readability
pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
])
#400 tries, allow value amount fairness
model = Pipeline([
    ("pre", pre),
    ("clf", LogisticRegression(max_iter=400, class_weight="balanced"))
])
#preprocess then train (70%)
model.fit(X_train, y_train)

#final test probability
proba = model.predict_proba(X_test)[:,1]
# > 0.5 = true, else false
pred  = (proba >= 0.5).astype(int)

print("\n=== LOGREG BASELINE (Test) ===")
print("ROC-AUC:", roc_auc_score(y_test, proba))
print(classification_report(y_test, pred, digits=4))
