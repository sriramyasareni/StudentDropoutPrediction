"""Re-creates the notebook pipeline headlessly and writes dropout_predictor.pkl.

Usage:  python train.py path/to/student_dropout.csv
Only needed if you don't already have the pickle from the notebook, or if the
pickle won't load because of a library version mismatch.
"""
import pickle, sys
import numpy as np, pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CAP_COLS = ["gpa_sem1", "gpa_sem2", "attendance_pct", "family_income_inr", "failed_courses"]

csv = sys.argv[1] if len(sys.argv) > 1 else "student_dropout.csv"
df = pd.read_csv(csv)

# Section 4: missing values (mean if |skew| <= 0.5 else median; mode for categoricals)
for c in df.select_dtypes(include=np.number).columns:
    if df[c].isnull().any():
        df[c] = df[c].fillna(df[c].median() if abs(df[c].skew()) > 0.5 else df[c].mean())
for c in df.select_dtypes(include="object").columns:
    if df[c].isnull().any():
        df[c] = df[c].fillna(df[c].mode()[0])

# Section 6: IQR capping (fences saved so inference can reuse them)
fences = {}
for c in CAP_COLS:
    q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
    iqr = q3 - q1
    fences[c] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))
    df[c] = df[c].clip(*fences[c])

# Section 12: encoding (LabelEncoder == alphabetical order)
df = df.drop(columns=["student_id"], errors="ignore")
for c in ["gender", "marital_status"]:
    df[c] = df[c].astype(str).map({v: i for i, v in enumerate(sorted(df[c].astype(str).unique()))})

X = df.drop(columns=["dropout"])
y = df["dropout"].clip(0, 1).round().astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler().fit(X_tr)  # kept for schema parity; CatBoost uses unscaled data

model = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.05,
                           l2_leaf_reg=3, random_state=42, verbose=0)
model.fit(X_tr, y_tr)
pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]
score = {"Accuracy": accuracy_score(y_te, pred),
         "F1 Score": f1_score(y_te, pred, average="weighted"),
         "ROC-AUC": roc_auc_score(y_te, proba)}
print(score)

with open("dropout_predictor.pkl", "wb") as f:
    pickle.dump({"model": model, "scaler": scaler, "features": list(X.columns),
                 "best_name": "CatBoost", "score": score, "fences": fences}, f)
print("Saved dropout_predictor.pkl")
