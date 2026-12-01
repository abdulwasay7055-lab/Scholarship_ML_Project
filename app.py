import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Scholarship Eligibility Predictor Pro",
    page_icon="🎓",
    layout="wide",
)


# 2. MODEL & DATASET SETUP
@st.cache_resource
def load_trained_model():
    f_names = [
        "Parent Income",
        "Entry Test Rank",
        "College",
        "10th Marks",
        "12th Marks",
        "12th Division",
        "Province",
        "Nationality",
        "House Status",
        "Monthly Rent",
        "Income Source",
        "Family System",
        "Total Siblings",
        "Studying Siblings",
        "Electricity Bill",
        "Property Owned",
        "Father Status",
        "Vehicle Owned",
    ]

    np.random.seed(42)
    sample_size = 1500

    income = np.random.randint(20000, 180000, sample_size)
    rank = np.random.randint(1, 500, sample_size)
    college = np.random.randint(0, 10, sample_size)
    m10 = np.random.randint(50, 100, sample_size)
    m12 = np.random.randint(50, 100, sample_size)
    div = np.random.randint(0, 3, sample_size)
    prov = np.random.randint(0, 5, sample_size)
    nat = np.random.randint(0, 2, sample_size)

    # New Socio-Economic & Household Features
    # House Status: 0 = Own, 1 = Rented, 2 = Govt / Employer Quarters
    house_status = np.random.choice([0, 1, 2], sample_size, p=[0.55, 0.35, 0.10])
    monthly_rent = np.where(
        house_status == 1, np.random.randint(10000, 50000, sample_size), 0
    )
    # Income Source: 0 = Self-Employed/Daily Wage, 1 = Private Job, 2 = Govt Job, 3 = Business, 4 = Agriculture/Pension
    income_source = np.random.randint(0, 5, sample_size)
    # Family System: 0 = Nuclear, 1 = Joint Family
    family_system = np.random.choice([0, 1], sample_size, p=[0.6, 0.4])
    total_siblings = np.random.randint(0, 8, sample_size)
    studying_siblings = np.array(
        [np.random.randint(0, s + 1) for s in total_siblings]
    )
    electricity_bill = np.random.randint(1500, 35000, sample_size)
    # Property Owned: 0 = None, 1 = Small Residential Plot, 2 = Agricultural Land, 3 = Commercial / Multiple
    property_owned = np.random.choice(
        [0, 1, 2, 3], sample_size, p=[0.50, 0.25, 0.15, 0.10]
    )
    # Father Status: 0 = Alive, 1 = Deceased
    father_status = np.random.choice([0, 1], sample_size, p=[0.90, 0.10])
    # Vehicle Owned: 0 = None, 1 = Motorcycle, 2 = Car
    vehicle_owned = np.random.choice([0, 1, 2], sample_size, p=[0.40, 0.45, 0.15])

    eligible = []
    for i in range(sample_size):
        score = 0

        # Academic Merit Score
        if m12[i] >= 85:
            score += 22
        elif m12[i] >= 75:
            score += 15
        elif m12[i] >= 65:
            score += 8

        if m10[i] >= 85:
            score += 10
        elif m10[i] >= 75:
            score += 6

        if rank[i] <= 100:
            score += 13
        elif rank[i] <= 250:
            score += 7

        # Disposable Income after Rent & Utility Burden
        disposable_income = (
            income[i] - monthly_rent[i] - (electricity_bill[i] * 1.5)
        )
        if disposable_income <= 35000:
            score += 25
        elif disposable_income <= 65000:
            score += 16
        elif disposable_income <= 95000:
            score += 7

        # Household & Asset Verification
        if house_status[i] == 1:  # Rented
            score += 7
        if income_source[i] in [0, 4]:  # Self-Employed / Agriculture / Pension
            score += 6
        elif income_source[i] == 1:  # Private Job
            score += 3
        if family_system[i] == 1:  # Joint Family
            score += 4
        if studying_siblings[i] >= 3:
            score += 8
        elif studying_siblings[i] == 2:
            score += 5
        elif studying_siblings[i] == 1:
            score += 2

        if property_owned[i] == 0:  # None
            score += 6
        elif property_owned[i] == 1:  # Small Residential Plot
            score += 2
        elif property_owned[i] == 3:  # Commercial / Multiple
            score -= 12

        if father_status[i] == 1:  # Deceased
            score += 10

        if vehicle_owned[i] == 2:  # Car
            score -= 12
        elif vehicle_owned[i] == 0:  # None
            score += 3

        eligible.append(1 if score >= 55 else 0)

    df_sample = pd.DataFrame({
        "Parent Income": income,
        "Entry Test Rank": rank,
        "College": college,
        "10th Marks": m10,
        "12th Marks": m12,
        "12th Division": div,
        "Province": prov,
        "Nationality": nat,
        "House Status": house_status,
        "Monthly Rent": monthly_rent,
        "Income Source": income_source,
        "Family System": family_system,
        "Total Siblings": total_siblings,
        "Studying Siblings": studying_siblings,
        "Electricity Bill": electricity_bill,
        "Property Owned": property_owned,
        "Father Status": father_status,
        "Vehicle Owned": vehicle_owned,
        "Eligible": eligible,
    })

    X = df_sample[f_names]
    y = df_sample["Eligible"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestClassifier(n_estimators=150, random_state=42)
    model.fit(X_scaled, y)
    return model, scaler, f_names


model, scaler, feature_names = load_trained_model()

# 3. SIDEBAR INPUTS
st.sidebar.header("🎓 Academic & Basic Info")
universities_list = [
    "The Islamia University of Bahawalpur (IUB)",
    "University of Agriculture Faisalabad (UAF)",
    "University of the Punjab (PU)",
    "National University of Sciences & Technology (NUST)",
    "COMSATS University Islamabad",
    "Quaid-i-Azam University (QAU)",
    "UET Lahore",
    "Bahauddin Zakariya University (BZU)",
    "GCU Lahore",
    "Other",
]
college_opt = st.sidebar.selectbox("College / University", universities_list)
division_opt = st.sidebar.selectbox("12th Division", ["1st", "2nd", "3rd"])
marks_10th = st.sidebar.number_input(
    "10th Marks (%)", min_value=0, max_value=100, value=93
)
marks_12th = st.sidebar.number_input(
    "12th Marks (%)", min_value=0, max_value=100, value=91
)
entry_rank = st.sidebar.number_input(
    "Entry Test Rank/Score", min_value=1, max_value=1000, value=50
)
nationality_opt = st.sidebar.selectbox(
    "Nationality", ["Pakistani", "Foreigner"]
)
province_opt = st.sidebar.selectbox(
    "Province",
    ["Punjab", "Sindh", "KPK", "Balochistan", "Gilgit-Baltistan / AJK"],
)

st.sidebar.divider()
st.sidebar.header("🏠 Household & Financial Info")
income_opt = st.sidebar.number_input(
    "Parent Monthly Income (Rs)", min_value=0, value=55000, step=5000
)
income_source_opt = st.sidebar.selectbox(
    "Source of Income",
    [
        "Self-Employed / Daily Wage",
        "Private Job",
        "Govt Job",
        "Business",
        "Agriculture / Pension",
    ],
)
father_status_opt = st.sidebar.selectbox(
    "Father / Guardian Status", ["Alive", "Deceased"]
)
house_status_opt = st.sidebar.selectbox(
    "House Status (Ghar)", ["Own", "Rented", "Govt / Employer Quarters"]
)
monthly_rent_opt = st.sidebar.number_input(
    "Monthly House Rent (Rs)",
    min_value=0,
    value=15000 if house_status_opt == "Rented" else 0,
    step=1000,
    disabled=(house_status_opt == "Own"),
)
electricity_bill_opt = st.sidebar.number_input(
    "Avg Monthly Electricity Bill (Rs)", min_value=500, value=6500, step=500
)
family_system_opt = st.sidebar.selectbox(
    "Family System", ["Nuclear", "Joint Family"]
)
total_siblings_opt = st.sidebar.number_input(
    "Total Siblings", min_value=0, max_value=15, value=3
)
studying_siblings_opt = st.sidebar.number_input(
    "Studying Siblings",
    min_value=0,
    max_value=int(total_siblings_opt),
    value=min(2, int(total_siblings_opt)),
)
property_owned_opt = st.sidebar.selectbox(
    "Property Owned",
    [
        "None",
        "Small Residential Plot",
        "Agricultural Land",
        "Commercial / Multiple",
    ],
)
vehicle_owned_opt = st.sidebar.selectbox(
    "Vehicle Owned", ["None", "Motorcycle", "Car"]
)

predict_btn = st.sidebar.button("Predict Eligibility", type="primary")

# MAPPINGS
division_map = {"1st": 0, "2nd": 1, "3rd": 2}
college_map = {uni: i for i, uni in enumerate(universities_list)}
nationality_map = {"Pakistani": 0, "Foreigner": 1}
province_map = {
    "Punjab": 0,
    "Sindh": 1,
    "KPK": 2,
    "Balochistan": 3,
    "Gilgit-Baltistan / AJK": 4,
}
house_map = {"Own": 0, "Rented": 1, "Govt / Employer Quarters": 2}
income_source_map = {
    "Self-Employed / Daily Wage": 0,
    "Private Job": 1,
    "Govt Job": 2,
    "Business": 3,
    "Agriculture / Pension": 4,
}
family_map = {"Nuclear": 0, "Joint Family": 1}
property_map = {
    "None": 0,
    "Small Residential Plot": 1,
    "Agricultural Land": 2,
    "Commercial / Multiple": 3,
}
father_map = {"Alive": 0, "Deceased": 1}
vehicle_map = {"None": 0, "Motorcycle": 1, "Car": 2}

# 4. MAIN DASHBOARD DISPLAY
st.title("🎓 Scholarship Eligibility Predictor Pro")

actual_rent = 0 if house_status_opt == "Own" else monthly_rent_opt

input_values = [
    income_opt,
    entry_rank,
    college_map[college_opt],
    marks_10th,
    marks_12th,
    division_map[division_opt],
    province_map[province_opt],
    nationality_map[nationality_opt],
    house_map[house_status_opt],
    actual_rent,
    income_source_map[income_source_opt],
    family_map[family_system_opt],
    total_siblings_opt,
    studying_siblings_opt,
    electricity_bill_opt,
    property_map[property_owned_opt],
    father_map[father_status_opt],
    vehicle_map[vehicle_owned_opt],
]
input_df = pd.DataFrame([input_values], columns=feature_names)

scaled_input = scaler.transform(input_df)
prob = float(model.predict_proba(scaled_input)[0][1] * 100)

status = (
    "Eligible (Full/Partial Aid)" if prob >= 50 else "Not Eligible / Low Chance"
)
bg_color = "#1b4332" if prob >= 50 else "#4a0e17"

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("🎯 Prediction Results")
    st.markdown(
        f"<div style='background-color: {bg_color}; padding: 20px; border-radius: 10px; margin-bottom: 15px;'><h2 style='color: white; margin: 0;'>Match: {prob:.2f}% Probability</h2></div>",
        unsafe_allow_html=True,
    )
    st.caption("Status Category")
    st.markdown(f"### **{status}**")

    net_disp = income_opt - actual_rent - electricity_bill_opt
    st.metric(
        label="Estimated Net Household Income (After Rent & Electricity)",
        value=f"Rs {max(0, net_disp):,}",
    )

with col2:
    st.subheader("📈 Decision Drivers (Feature Importances)")
    importances = model.feature_importances_ * 100
    importance_df = pd.DataFrame(
        {"Feature": feature_names, "Importance": importances}
    ).sort_values(by="Importance", ascending=True)

    fig = px.bar(
        importance_df,
        x="Importance",
        y="Feature",
        orientation="h",
        text=importance_df["Importance"].apply(lambda x: f"{x:.1f}%"),
        color="Importance",
        color_continuous_scale="Blues",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Importance (%)",
        yaxis_title="Feature",
        margin=dict(l=0, r=30, t=10, b=0),
        height=480,
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")

st.divider()

col_act, col_exp = st.columns([1, 1])

with col_act:
    st.subheader("💡 Actionable Recommendations & Document Checklist")
    tips = [
        "• Maintain strong academic performance in 12th Marks and Entry Test.",
    ]
    if house_status_opt == "Rented":
        tips.append("• Attach attested Rent Agreement & monthly rent receipts.")
    if father_status_opt == "Deceased":
        tips.append("• Attach Father's Death Certificate for orphan priority quota.")
    if studying_siblings_opt >= 2:
        tips.append(
            f"• Attach current fee vouchers of {studying_siblings_opt} studying siblings."
        )
    if electricity_bill_opt > 15000:
        tips.append(
            "• High monthly electricity bill (> Rs 15,000) reduces need-based aid score."
        )
    if income_source_opt == "Self-Employed / Daily Wage":
        tips.append("• Prepare an income affidavit / bank statement for verification.")

    st.info("\n".join(tips))

with col_exp:
    st.subheader("📄 Export Assessment")

    report_df = pd.DataFrame([{
        "University": college_opt,
        "Nationality": nationality_opt,
        "Province": province_opt,
        "10th Marks (%)": marks_10th,
        "12th Marks (%)": marks_12th,
        "12th Division": division_opt,
        "Entry Test Rank": entry_rank,
        "Parent Income (Rs)": income_opt,
        "Income Source": income_source_opt,
        "Father Status": father_status_opt,
        "House Status": house_status_opt,
        "Monthly Rent (Rs)": actual_rent,
        "Electricity Bill (Rs)": electricity_bill_opt,
        "Family System": family_system_opt,
        "Total Siblings": total_siblings_opt,
        "Studying Siblings": studying_siblings_opt,
        "Property Owned": property_owned_opt,
        "Vehicle Owned": vehicle_owned_opt,
        "Match Probability (%)": round(prob, 2),
        "Status": status,
    }])

    csv_data = report_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Complete Report (CSV)",
        data=csv_data,
        file_name="scholarship_report.csv",
        mime="text/csv",
        type="primary",
    )