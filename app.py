import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Dropout Predictor", page_icon="🎓", layout="wide")

MODEL_PATH = Path(__file__).parent / "dropout_predictor.pkl"

# LabelEncoder in the notebook encodes alphabetically
GENDER = {"Female": 0, "Male": 1}
MARITAL = {"Divorced": 0, "Married": 1, "Single": 2, "Widowed": 3}


@st.cache_resource
def load_bundle():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


if not MODEL_PATH.exists():
    st.error("`dropout_predictor.pkl` not found next to app.py. Copy it from your notebook "
             "run, or create it with `python train.py student_dropout.csv`.")
    st.stop()

bundle = load_bundle()
model, features = bundle["model"], bundle["features"]
fences = bundle.get("fences", {})

st.title("🎓 Student Dropout Prediction")
st.caption(f"Model: **{bundle.get('best_name', 'CatBoost')}**  ·  "
           f"F1 {bundle.get('score', {}).get('F1 Score', float('nan')):.3f}  ·  "
           f"ROC-AUC {bundle.get('score', {}).get('ROC-AUC', float('nan')):.3f}")


def predict(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    for c, (lo, hi) in fences.items():  # same IQR capping used in training
        if c in rows:
            rows[c] = rows[c].clip(lo, hi)
    X = rows[features]  # CatBoost was trained on unscaled features
    proba = model.predict_proba(X)[:, 1]
    out = rows.copy()
    out["dropout_probability"] = proba
    out["risk_level"] = pd.cut(proba, [-0.01, 0.33, 0.66, 1.0], labels=["Low", "Medium", "High"])
    return out


tab1, tab2 = st.tabs(["Single student", "Batch (CSV)"])

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Profile")
        age = st.number_input("Age at enrollment", 15, 70, 22)
        gender = st.selectbox("Gender", list(GENDER))
        marital = st.selectbox("Marital status", list(MARITAL))
        income = st.number_input("Family income (INR / year)", 0, 5_000_000, 250_000, step=10_000)
        scholarship = st.selectbox("Scholarship holder", [0, 1], format_func=lambda v: "Yes" if v else "No")
        debtor = st.selectbox("Debtor", [0, 1], format_func=lambda v: "Yes" if v else "No")
        fees = st.selectbox("Tuition fees up to date", [1, 0], format_func=lambda v: "Yes" if v else "No")
    with c2:
        st.subheader("Semester 1")
        s1_enr = st.number_input("Units enrolled (sem 1)", 0, 30, 5)
        s1_app = st.number_input("Units approved (sem 1)", 0, 30, 3)
        gpa1 = st.slider("GPA (sem 1)", 0.0, 20.0, 12.0, 0.1)
    with c3:
        st.subheader("Semester 2 & behaviour")
        s2_enr = st.number_input("Units enrolled (sem 2)", 0, 30, 5)
        s2_app = st.number_input("Units approved (sem 2)", 0, 30, 3)
        gpa2 = st.slider("GPA (sem 2)", 0.0, 20.0, 12.0, 0.1)
        attendance = st.slider("Attendance %", 0.0, 100.0, 75.0, 0.5)
        failed = st.number_input("Failed courses", 0, 15, 2)

    if st.button("Predict dropout risk", type="primary"):
        row = pd.DataFrame([{
            "age_at_enrollment": age, "gender": GENDER[gender], "marital_status": MARITAL[marital],
            "scholarship_holder": scholarship, "debtor": debtor, "tuition_fees_up_to_date": fees,
            "curricular_units_sem1_enrolled": s1_enr, "curricular_units_sem1_approved": s1_app,
            "curricular_units_sem2_enrolled": s2_enr, "curricular_units_sem2_approved": s2_app,
            "gpa_sem1": gpa1, "gpa_sem2": gpa2, "family_income_inr": income,
            "attendance_pct": attendance, "failed_courses": failed}])
        res = predict(row).iloc[0]
        p = float(res["dropout_probability"])
        m1, m2 = st.columns(2)
        m1.metric("Dropout probability", f"{p:.1%}")
        m2.metric("Risk level", str(res["risk_level"]))
        st.progress(min(max(p, 0.0), 1.0))
        if p >= 0.66:
            st.error("High risk: consider early academic / financial counselling.")
        elif p >= 0.33:
            st.warning("Moderate risk: worth monitoring.")
        else:
            st.success("Low risk.")

with tab2:
    st.write("Upload a CSV with these columns (gender/marital_status as text, e.g. `Female`, `Single`):")
    st.code(", ".join(features))
    up = st.file_uploader("CSV file", type="csv")
    if up:
        raw = pd.read_csv(up)
        data = raw.copy()
        data["gender"] = data["gender"].map(GENDER)
        data["marital_status"] = data["marital_status"].map(MARITAL)
        missing = [c for c in features if c not in data]
        if missing:
            st.error(f"Missing columns: {missing}")
        elif data[features].isnull().any().any():
            st.error("Some rows have empty/unrecognised values (check gender & marital_status spelling).")
        else:
            out = predict(data)
            out["gender"], out["marital_status"] = raw["gender"], raw["marital_status"]
            st.dataframe(out, use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")
