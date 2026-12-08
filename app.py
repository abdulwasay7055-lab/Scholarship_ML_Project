import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Scholarship Eligibility Predictor Pro", page_icon="🎓", layout="wide")

# Exact 18 ML Features used by Random Forest
FEATURE_COLS = [
    "domicile",
    "area_rural",
    "matric_pct",
    "inter_pct",
    "bise_board",
    "cgpa",
    "semester",
    "failed_courses",
    "monthly_income",
    "occupation_score",
    "earning_members",
    "family_size",
    "housing_code",
    "property_marla",
    "agri_land_acres",
    "electricity_bill",
    "gas_bill",
    "hardship_code",
]

# --- 1. DATASET GENERATION & RANDOM FOREST TRAINING (18 FEATURES) ---
@st.cache_resource
def load_and_train_model():
    np.random.seed(42)
    n = 1500

    domicile = np.random.choice([1, 0], size=n, p=[0.92, 0.08])
    area_rural = np.random.choice([1, 0], size=n, p=[0.45, 0.55])
    matric_pct = np.round(np.random.uniform(55.0, 98.0, n), 1)
    inter_pct = np.round(np.random.uniform(55.0, 96.0, n), 1)
    bise_board = np.random.choice([1, 0], size=n, p=[0.85, 0.15])  # 1 = BISE, 0 = O/A Levels
    cgpa = np.round(np.random.uniform(2.00, 4.00, n), 2)
    semester = np.random.randint(1, 9, n)
    failed_courses = np.random.choice([0, 1, 2, 3], size=n, p=[0.72, 0.18, 0.07, 0.03])

    monthly_income = np.random.randint(15000, 300000, n)
    # 3 = Labor/Farmer, 2 = Private Job, 1 = Govt Servant, 0 = Business
    occupation_score = np.random.choice([3, 2, 1, 0], size=n, p=[0.30, 0.35, 0.20, 0.15])
    earning_members = np.random.randint(1, 5, n)
    family_size = np.random.randint(3, 13, n)
    # 2 = Rented, 1 = Shared/Kacha, 0 = Owned
    housing_code = np.random.choice([2, 1, 0], size=n, p=[0.35, 0.20, 0.45])
    property_marla = np.random.choice([0, 3, 5, 7, 10, 15, 20], size=n, p=[0.30, 0.20, 0.20, 0.12, 0.08, 0.06, 0.04])
    agri_land_acres = np.random.choice([0, 1, 2, 5, 10, 15], size=n, p=[0.65, 0.12, 0.10, 0.07, 0.04, 0.02])
    electricity_bill = np.random.randint(1500, 35000, n)
    gas_bill = np.random.randint(800, 15000, n)
    # 0 = None, 1 = Medical Expense, 2 = Single Parent / Orphan
    hardship_code = np.random.choice([0, 1, 2], size=n, p=[0.70, 0.18, 0.12])

    # Combined Merit + Need Ground Truth Signal
    merit_signal = ((cgpa / 4.0) * 30) + ((inter_pct / 100.0) * 12) + ((matric_pct / 100.0) * 8) - (failed_courses * 5)
    need_signal = (
        np.where(monthly_income <= 55000, 18, np.where(monthly_income <= 110000, 9, 0))
        + (occupation_score * 3)
        + (housing_code * 4)
        + np.where(property_marla <= 5, 6, 0)
        + np.where(agri_land_acres == 0, 5, 0)
        + np.where(electricity_bill <= 7500, 5, 0)
        + np.where(gas_bill <= 3500, 3, 0)
        + np.where((family_size / earning_members) >= 4, 5, 0)
        + (hardship_code * 5)
        + (area_rural * 3)
    )

    total_score = merit_signal + need_signal
    eligible = np.where((domicile == 1) & (cgpa >= 2.30) & (total_score >= 58), 1, 0)

    df = pd.DataFrame({
        "domicile": domicile,
        "area_rural": area_rural,
        "matric_pct": matric_pct,
        "inter_pct": inter_pct,
        "bise_board": bise_board,
        "cgpa": cgpa,
        "semester": semester,
        "failed_courses": failed_courses,
        "monthly_income": monthly_income,
        "occupation_score": occupation_score,
        "earning_members": earning_members,
        "family_size": family_size,
        "housing_code": housing_code,
        "property_marla": property_marla,
        "agri_land_acres": agri_land_acres,
        "electricity_bill": electricity_bill,
        "gas_bill": gas_bill,
        "hardship_code": hardship_code,
        "eligible": eligible,
    })

    X = df[FEATURE_COLS]
    y = df["eligible"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train)) * 100
    test_acc = accuracy_score(y_test, model.predict(X_test)) * 100

    return model, train_acc, test_acc

model, train_acc, test_acc = load_and_train_model()

# --- 2. SIDEBAR DIAGNOSTICS ---
with st.sidebar:
    st.header("⚙️ Model Diagnostics")
    st.write("**Algorithm:** Random Forest Classifier")
    st.write(f"**Active ML Features:** {len(FEATURE_COLS)} Features")
    st.write("**Total UI Inputs:** 20 Fields")
    st.metric("Train Accuracy", f"{train_acc:.2f}%")
    st.metric("Test Accuracy", f"{test_acc:.2f}%")
    st.caption("Evaluates both Merit-Based (Honhaar) & Need-Based (HEC/PEEF) criteria.")

# --- 3. HEADER & MODE SELECTOR ---
st.title("🎓 Scholarship Eligibility Predictor Pro")
st.write("20-Feature Multi-Criteria Analyzer for **Merit-Based** & **Need-Based** Pakistani Scholarships")

mode = st.radio(
    "Select Evaluation Mode:",
    [
        "Dual Mode (Compare Merit & Need Both)",
        "Merit-Based Only (e.g., Honhaar)",
        "Need-Based Only (e.g., HEC / PEEF)",
    ],
    horizontal=True,
)

st.divider()

# --- 4. ORGANIZED 20-FEATURE INPUT SECTIONS ---
st.subheader("1️⃣ Personal & Regional Details (4 Fields)")
c1, c2, c3, c4 = st.columns(4)
student_name = c1.text_input("1. Student Name", value="Muhammad Abdul Wasay")
university = c2.selectbox(
    "2. University",
    [
        "The Islamia University of Bahawalpur (IUB)",
        "University of the Punjab (PU)",
        "UET Lahore",
        "COMSATS University",
        "NUST",
        "Bahauddin Zakariya University (BZU)",
        "Other Public Sector University",
    ],
)
domicile_txt = c3.selectbox("3. Punjab Domicile?", ["Yes", "No"])
area_txt = c4.selectbox("4. Residential Area", ["Urban", "Rural"])

st.subheader("2️⃣ Academic & Merit Record (6 Features)")
a1, a2, a3 = st.columns(3)
matric_pct = a1.number_input("5. 10th / Matric Marks (%)", 40.0, 100.0, 88.5, step=0.5)
inter_pct = a2.number_input("6. 12th / Inter Marks (%)", 40.0, 100.0, 84.0, step=0.5)
board_txt = a3.selectbox("7. Education Board / Division", ["BISE (Govt Board)", "Federal Board", "O/A Levels / Private"])

a4, a5, a6 = st.columns(3)
cgpa = a4.number_input("8. Current CGPA (out of 4.00)", 0.00, 4.00, 3.71, step=0.01)
semester = a5.number_input("9. Current Semester", 1, 8, 4)
failed_courses = a6.number_input("10. Failed / Repeated Courses", 0, 10, 0)

st.subheader("3️⃣ Family Property, Household & Need Factors (10 Features)")
n1, n2, n3, n4 = st.columns(4)
monthly_income = n1.number_input("11. Monthly Family Income (PKR)", 0, 1000000, 55000, step=5000)
occupation_txt = n2.selectbox(
    "12. Father / Guardian Occupation",
    ["Daily Wager / Labor", "Small Farmer", "Private Sector Job", "Government Servant", "Business / Self-Employed"],
)
earning_members = n3.number_input("13. Earning Members", 1, 10, 1)
family_size = n4.number_input("14. Total Family Members", 1, 20, 6)

n5, n6, n7 = st.columns(3)
housing_txt = n5.selectbox("15. Housing Status", ["Rented", "Shared / Kacha House", "Family Owned"])
property_marla = n6.number_input("16. Residential Property (Marla)", 0.0, 100.0, 5.0, step=1.0)
agri_land_acres = n7.number_input("17. Agricultural Land (Acres)", 0.0, 100.0, 0.0, step=0.5)

n8, n9, n10 = st.columns(3)
electricity_bill = n8.number_input("18. Avg. Electricity Bill (PKR)", 0, 100000, 6000, step=500)
gas_bill = n9.number_input("19. Avg. Gas / Fuel Bill (PKR)", 0, 50000, 2500, step=500)
hardship_txt = n10.selectbox(
    "20. Special Hardship Category",
    ["None", "Chronic Medical Expense in Family", "Single Parent / Orphan"],
)

# --- 5. ENCODE INPUTS & PREDICT ---
if st.button("Predict Scholarship Eligibility", type="primary", use_container_width=True):
    if domicile_txt != "Yes":
        st.error("❌ **Not Eligible:** Valid Domicile is mandatory for both Merit and Need-Based scholarships.")
        st.stop()

    occupation_map = {
        "Daily Wager / Labor": 3,
        "Small Farmer": 3,
        "Private Sector Job": 2,
        "Government Servant": 1,
        "Business / Self-Employed": 0,
    }
    housing_map = {"Rented": 2, "Shared / Kacha House": 1, "Family Owned": 0}
    hardship_map = {"None": 0, "Chronic Medical Expense in Family": 1, "Single Parent / Orphan": 2}

    input_row = {
        "domicile": 1 if domicile_txt == "Yes" else 0,
        "area_rural": 1 if area_txt == "Rural" else 0,
        "matric_pct": matric_pct,
        "inter_pct": inter_pct,
        "bise_board": 0 if "O/A" in board_txt else 1,
        "cgpa": cgpa,
        "semester": semester,
        "failed_courses": failed_courses,
        "monthly_income": monthly_income,
        "occupation_score": occupation_map[occupation_txt],
        "earning_members": earning_members,
        "family_size": family_size,
        "housing_code": housing_map[housing_txt],
        "property_marla": property_marla,
        "agri_land_acres": agri_land_acres,
        "electricity_bill": electricity_bill,
        "gas_bill": gas_bill,
        "hardship_code": hardship_map[hardship_txt],
    }

    user_df = pd.DataFrame([input_row])[FEATURE_COLS]
    ml_base_prob = model.predict_proba(user_df)[0][1] * 100

    # --- MERIT-BASED TRACK (Uses 10th, 12th, CGPA, Failed Courses + Income Cap) ---
    cgpa_pct = (cgpa / 4.0) * 100
    composite_merit = (0.15 * matric_pct) + (0.25 * inter_pct) + (0.60 * cgpa_pct) - (failed_courses * 4)

    if monthly_income >= 350000 or cgpa_pct < 70.0:
        merit_eligible = False
        merit_chance = 0.0
        merit_reason = "Income 350k se zyada ya CGPA percentage 70% se kam hai."
    else:
        merit_eligible = True
        merit_norm = np.clip(((composite_merit - 60) / 40) * 100, 0, 100)
        merit_chance = np.clip((0.80 * merit_norm) + (0.20 * ml_base_prob), 10.0, 99.0)
        merit_reason = f"Composite Merit (10th+12th+CGPA): {composite_merit:.1f}% | Failed Courses: {failed_courses}"

    # --- NEED-BASED TRACK (Uses Property, Agri Land, Occupation, Dependency Ratio, Bills, Hardship) ---
    dependency_ratio = family_size / max(1, earning_members)
    if cgpa < 2.50 or monthly_income > 120000 or property_marla > 15 or agri_land_acres > 5:
        need_eligible = False
        need_chance = 0.0
        need_reason = "CGPA < 2.50 ya Income/Property/Agri-Land Need-Based limit se zyada hai."
    else:
        need_eligible = True
        need_pts = 0
        # Income & Occupation (max 35)
        need_pts += 22 if monthly_income <= 40000 else (14 if monthly_income <= 75000 else 6)
        need_pts += occupation_map[occupation_txt] * 4
        # Property & Land (max 25)
        need_pts += 15 if property_marla == 0 else (9 if property_marla <= 5 else 3)
        need_pts += 10 if agri_land_acres == 0 else 3
        # Housing, Bills & Dependency (max 25)
        need_pts += housing_map[housing_txt] * 5
        need_pts += 6 if (electricity_bill + gas_bill) <= 9000 else 2
        need_pts += 7 if dependency_ratio >= 4 else 3
        # Special Hardship & Rural (max 15)
        need_pts += hardship_map[hardship_txt] * 5
        need_pts += 3 if area_txt == "Rural" else 0

        need_chance = np.clip((0.75 * min(100, need_pts)) + (0.25 * ml_base_prob), 10.0, 99.0)
        need_reason = f"Need Index: {min(100, need_pts)}/100 | Dependency Ratio: {dependency_ratio:.1f}:1 | Property: {property_marla} Marla"

    # --- DISPLAY RESULTS ---
    st.divider()
    st.subheader(f"📊 20-Feature Evaluation Report — {student_name}")
    st.caption(f"University: **{university}** | Random Forest Base Confidence (18 Features): **{ml_base_prob:.1f}%**")

    # Scrutiny / Anomaly Check
    if monthly_income <= 40000 and (electricity_bill >= 20000 or property_marla >= 15):
        st.warning("⚠️ **Verification Red Flag:** Declared income bohat kam hai lekin electricity bill ya property size zyada hai—physical verification mein objection lag sakta hai.")

    def render_merit():
        st.markdown("### 🏅 Merit-Based Track")
        if merit_eligible:
            st.metric("Selection Probability", f"{merit_chance:.1f}%")
            st.progress(int(merit_chance))
            st.caption(f"✅ {merit_reason}")
        else:
            st.error(f"❌ Not Eligible: {merit_reason}")

    def render_need():
        st.markdown("### 🤝 Need-Based Track")
        if need_eligible:
            st.metric("Selection Probability", f"{need_chance:.1f}%")
            st.progress(int(need_chance))
            st.caption(f"✅ {need_reason}")
        else:
            st.error(f"❌ Not Eligible: {need_reason}")

    if "Dual Mode" in mode:
        col_m, col_n = st.columns(2)
        with col_m:
            render_merit()
        with col_n:
            render_need()

        st.divider()
        if not merit_eligible and not need_eligible:
            st.warning("⚠️ Filhal dono tracks ke eligibility rules pooray nahi ho rahay.")
        elif merit_chance >= need_chance:
            st.success(f"💡 **Best Recommended Track: Merit-Based Scholarship** ({merit_chance:.1f}% vs {need_chance:.1f}%)")
        else:
            st.success(f"💡 **Best Recommended Track: Need-Based Scholarship** ({need_chance:.1f}% vs {merit_chance:.1f}%)")
    elif "Merit-Based" in mode:
        render_merit()
    else:
        render_need()

    # Feature Importance Chart for Viva Presentation
    with st.expander("📈 View Random Forest Feature Importance (All 18 ML Features)"):
        imp_df = pd.DataFrame({
            "Feature": FEATURE_COLS,
            "Importance": model.feature_importances_,
        }).sort_values(by="Importance", ascending=False)
        st.bar_chart(imp_df.set_index("Feature"))