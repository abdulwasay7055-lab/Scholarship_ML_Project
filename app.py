import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Scholarship Eligibility Predictor Pro", page_icon="🎓", layout="wide")

# --- 1. DATASET & RANDOM FOREST MODEL TRAINING ---
@st.cache_resource
def load_and_train_model():
    np.random.seed(42)
    n_samples = 1000

    cgpa = np.round(np.random.uniform(2.0, 4.0, n_samples), 2)
    monthly_income = np.random.randint(15000, 250000, n_samples)
    electricity_bill = np.random.randint(1500, 35000, n_samples)
    family_size = np.random.randint(2, 12, n_samples)
    housing = np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4])  # 0 = Owned, 1 = Rented

    # Realistic Pakistani Scholarship Eligibility Ground Truth (Merit + Need Signals)
    score = (
        ((cgpa / 4.0) * 45)
        + np.where(monthly_income <= 60000, 25, np.where(monthly_income <= 120000, 12, 0))
        + np.where(electricity_bill <= 8000, 12, 0)
        + (housing * 10)
        + np.where(family_size >= 6, 8, 0)
    )
    eligible = (score >= 62).astype(int)

    df = pd.DataFrame({
        "cgpa": cgpa,
        "monthly_income": monthly_income,
        "electricity_bill": electricity_bill,
        "family_size": family_size,
        "housing": housing,
        "eligible": eligible
    })

    X = df[["cgpa", "monthly_income", "electricity_bill", "family_size", "housing"]]
    y = df["eligible"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train)) * 100
    test_acc = accuracy_score(y_test, model.predict(X_test)) * 100

    return model, train_acc, test_acc

model, train_acc, test_acc = load_and_train_model()

# --- 2. SIDEBAR (MODEL INFO FOR VIVA / DEMO) ---
with st.sidebar:
    st.header("⚙️ Model Diagnostics")
    st.write("**Algorithm:** Random Forest Classifier")
    st.write("**Trees (`n_estimators`):** 150")
    st.metric("Train Accuracy", f"{train_acc:.2f}%")
    st.metric("Test Accuracy", f"{test_acc:.2f}%")
    st.caption("Supports both Merit-Based (Honhaar style) & Need-Based (HEC/PEEF style) tracks.")

# --- 3. MAIN HEADER & MODE SELECTOR ---
st.title("🎓 Scholarship Eligibility Predictor Pro")
st.write("Pakistani University Students ke liye **Merit-Based** aur **Need-Based** Scholarship Analyzer")

mode = st.radio(
    "Select Evaluation Mode:",
    [
        "Dual Mode (Compare Merit & Need Both)",
        "Merit-Based Only (e.g., Honhaar)",
        "Need-Based Only (e.g., HEC / PEEF)"
    ],
    horizontal=True
)

st.divider()

# --- 4. STUDENT INPUTS ---
col1, col2 = st.columns(2)
with col1:
    student_name = st.text_input("Student Name", value="Muhammad Abdul Wasay")
    university = st.selectbox(
        "University",
        [
            "The Islamia University of Bahawalpur (IUB)",
            "University of the Punjab (PU)",
            "UET Lahore",
            "COMSATS University",
            "NUST",
            "Bahauddin Zakariya University (BZU)",
            "Other Public Sector University"
        ]
    )
    cgpa = st.number_input("Current CGPA (out of 4.00)", min_value=0.00, max_value=4.00, value=3.71, step=0.01)
    domicile = st.selectbox("Punjab / Valid Domicile?", ["Yes", "No"])

with col2:
    monthly_income = st.number_input("Monthly Family Income (PKR)", min_value=0, value=55000, step=5000)
    electricity_bill = st.number_input("Avg. Monthly Electricity Bill (PKR)", min_value=0, value=6500, step=500)
    family_size = st.number_input("Total Family Members", min_value=1, max_value=20, value=6)
    housing = st.selectbox("Housing Status", ["Rented", "Owned"])

merit_pct = (cgpa / 4.0) * 100

# --- 5. PREDICTION & POLICY ENGINE ---
if st.button("Predict Eligibility", type="primary", use_container_width=True):
    if domicile != "Yes":
        st.error("❌ **Not Eligible:** Valid Domicile is mandatory for both Merit and Need-Based scholarships.")
        st.stop()

    # Live Random Forest Model Prediction
    housing_encoded = 1 if housing == "Rented" else 0
    user_features = pd.DataFrame([{
        "cgpa": cgpa,
        "monthly_income": monthly_income,
        "electricity_bill": electricity_bill,
        "family_size": family_size,
        "housing": housing_encoded
    }])
    ml_base_prob = model.predict_proba(user_features)[0][1] * 100

    # Track 1: Merit-Based Logic (Honhaar Style: Rs. 350k Income Gate + High CGPA Weight)
    if monthly_income >= 350000 or merit_pct < 70.0:
        merit_eligible = False
        merit_chance = 0.0
        merit_reason = "Income 350,000 se zyada ya CGPA percentage 70% se kam hai."
    else:
        merit_eligible = True
        merit_raw = ((merit_pct - 65) / 35) * 100
        merit_chance = np.clip((0.85 * merit_raw) + (0.15 * ml_base_prob), 10.0, 99.0)
        merit_reason = f"CGPA Percentage: {merit_pct:.2f}% (Income Gate Passed)"

    # Track 2: Need-Based Logic (HEC/PEEF Style: Min 2.50 CGPA + Household Financial Need)
    if cgpa < 2.50 or monthly_income > 120000:
        need_eligible = False
        need_chance = 0.0
        need_reason = "CGPA 2.50 se kam ya Monthly Income Rs. 120,000 se zyada hai."
    else:
        need_eligible = True
        need_points = 0
        if monthly_income <= 35000:
            need_points += 40
        elif monthly_income <= 60000:
            need_points += 28
        elif monthly_income <= 90000:
            need_points += 15

        if electricity_bill <= 5000:
            need_points += 20
        elif electricity_bill <= 10000:
            need_points += 10

        if housing == "Rented":
            need_points += 15
        if family_size >= 6:
            need_points += 10

        need_points += (cgpa / 4.0) * 15
        need_chance = np.clip((0.75 * need_points) + (0.25 * ml_base_prob), 10.0, 99.0)
        need_reason = f"Financial Need Index: {need_points:.0f}/100 (Min CGPA Passed)"

    # --- 6. RESULTS DISPLAY ---
    st.subheader(f"📊 Eligibility Report for {student_name} ({university})")
    st.caption(f"Base Random Forest Model Confidence: **{ml_base_prob:.1f}%**")

    def show_merit_card():
        st.markdown("### 🏅 Merit-Based Track")
        if merit_eligible:
            st.metric("Selection Probability", f"{merit_chance:.1f}%")
            st.progress(int(merit_chance))
            st.caption(f"✅ {merit_reason}")
        else:
            st.error(f"❌ Not Eligible: {merit_reason}")

    def show_need_card():
        st.markdown("### 🤝 Need-Based Track")
        if need_eligible:
            st.metric("Selection Probability", f"{need_chance:.1f}%")
            st.progress(int(need_chance))
            st.caption(f"✅ {need_reason}")
        else:
            st.error(f"❌ Not Eligible: {need_reason}")

    if "Dual Mode" in mode:
        c_left, c_right = st.columns(2)
        with c_left:
            show_merit_card()
        with c_right:
            show_need_card()

        st.divider()
        if not merit_eligible and not need_eligible:
            st.warning("⚠️ Filhal dono tracks ke basic criteria pooray nahi ho rahay.")
        elif merit_chance > need_chance:
            st.success(f"💡 **Best Match: Merit-Based Scholarship** ({merit_chance:.1f}% vs {need_chance:.1f}%) — Academic record zyada strong hai.")
        else:
            st.success(f"💡 **Best Match: Need-Based Scholarship** ({need_chance:.1f}% vs {merit_chance:.1f}%) — Financial need indicators zyada strong hain.")
    elif "Merit-Based" in mode:
        show_merit_card()
    else:
        show_need_card()