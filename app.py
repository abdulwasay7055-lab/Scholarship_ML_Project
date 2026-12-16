import io
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import ExifTags, Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Scholarship Eligibility Predictor Pro", page_icon="🎓", layout="wide")

FEATURE_NAMES = [
    "cgpa", "matric_pct", "inter_pct", "board_type", "attendance_pct",
    "failed_subjects", "research_or_projects", "extracurricular_score",
    "monthly_income", "electricity_bill", "gas_bill", "family_size",
    "studying_siblings", "earning_members", "house_status", "house_area_marla",
    "agri_land_acres", "owns_car", "residency_area", "father_occupation",
    "is_orphan", "has_disability", "other_scholarship", "distance_from_campus_km",
    "assets_score",
]

@st.cache_resource
def load_and_train_models():
    rng = np.random.default_rng(42)
    n = 1500
    data = pd.DataFrame({
        "cgpa": np.round(rng.uniform(2.0, 4.0, n), 2),
        "matric_pct": np.round(rng.uniform(55.0, 98.0, n), 1),
        "inter_pct": np.round(rng.uniform(55.0, 97.0, n), 1),
        "board_type": rng.choice([0, 1], n, p=[0.75, 0.25]),
        "attendance_pct": np.round(rng.uniform(60.0, 100.0, n), 1),
        "failed_subjects": rng.choice([0, 1, 2, 3], n, p=[0.78, 0.14, 0.05, 0.03]),
        "research_or_projects": rng.integers(0, 6, n),
        "extracurricular_score": rng.integers(1, 11, n),
        "monthly_income": rng.integers(15000, 220000, n),
        "electricity_bill": rng.integers(1500, 38000, n),
        "gas_bill": rng.integers(500, 12000, n),
        "family_size": rng.integers(2, 13, n),
        "studying_siblings": rng.integers(0, 6, n),
        "earning_members": rng.integers(1, 4, n),
        "house_status": rng.choice([0, 1, 2], n, p=[0.35, 0.30, 0.35]),
        "house_area_marla": rng.choice([3, 5, 7, 10, 15, 20], n),
        "agri_land_acres": np.round(rng.choice([0.0, 0.0, 0.0, 1.5, 3.0, 6.0, 12.0], n), 1),
        "owns_car": rng.choice([0, 1], n, p=[0.80, 0.20]),
        "residency_area": rng.choice([0, 1, 2], n, p=[0.35, 0.30, 0.35]),
        "father_occupation": rng.choice([0, 1, 2, 3], n, p=[0.18, 0.27, 0.32, 0.23]),
        "is_orphan": rng.choice([0, 1], n, p=[0.90, 0.10]),
        "has_disability": rng.choice([0, 1], n, p=[0.94, 0.06]),
        "other_scholarship": rng.choice([0, 1], n, p=[0.85, 0.15]),
        "distance_from_campus_km": rng.integers(1, 120, n),
        "assets_score": rng.integers(1, 11, n),
    })

    merit_score = (
        (data["cgpa"] >= 3.30).astype(int) * 35 + (data["cgpa"] - 2.0) * 15
        + (data["inter_pct"] >= 75.0).astype(int) * 15 + (data["matric_pct"] >= 75.0).astype(int) * 10
        + (data["attendance_pct"] >= 80.0).astype(int) * 8 - (data["failed_subjects"] * 25)
        - (data["other_scholarship"] * 12) + (data["research_or_projects"] * 2) + rng.normal(0, 4.5, n)
    )
    y_merit = (merit_score >= 62).astype(int)

    per_capita = data["monthly_income"] / data["family_size"]
    need_score = (
        (data["cgpa"] >= 2.50).astype(int) * 20 + (data["monthly_income"] <= 65000).astype(int) * 28
        + (per_capita <= 11000).astype(int) * 15 + (data["electricity_bill"] <= 9500).astype(int) * 14
        + (data["house_status"] == 0).astype(int) * 10 + (data["studying_siblings"] >= 2).astype(int) * 8
        + (data["is_orphan"] * 18) + (data["has_disability"] * 15) - (data["owns_car"] * 22)
        - (data["agri_land_acres"] >= 5.0).astype(int) * 18 - (data["failed_subjects"] * 18)
        - (data["other_scholarship"] * 15) + rng.normal(0, 4.5, n)
    )
    y_need = (need_score >= 58).astype(int)

    X = data[FEATURE_NAMES]
    X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(X, y_merit, test_size=0.20, random_state=42)
    merit_clf = RandomForestClassifier(n_estimators=150, random_state=42).fit(X_tr_m, y_tr_m)

    X_tr_n, X_te_n, y_tr_n, y_te_n = train_test_split(X, y_need, test_size=0.20, random_state=42)
    need_clf = RandomForestClassifier(n_estimators=150, random_state=42).fit(X_tr_n, y_tr_n)

    metrics = {
        "m_tr": accuracy_score(y_tr_m, merit_clf.predict(X_tr_m)) * 100,
        "m_te": accuracy_score(y_te_m, merit_clf.predict(X_te_m)) * 100,
        "n_tr": accuracy_score(y_tr_n, need_clf.predict(X_tr_n)) * 100,
        "n_te": accuracy_score(y_te_n, need_clf.predict(X_te_n)) * 100,
    }
    return data, merit_clf, need_clf, metrics
# END OF PART A
def verify_uploaded_document(uploaded_file, doc_category="general"):
    findings, score = [], 0
    file_bytes = uploaded_file.getvalue()
    size_kb = len(file_bytes) / 1024.0
    if size_kb < 12:
        return "Rejected (Corrupt/Empty)", 10, ["File size < 12 KB."]
    score += 20
    findings.append(f"File Integrity OK ({size_kb:.1f} KB)")

    if uploaded_file.name.lower().endswith(".pdf"):
        raw = file_bytes.decode("latin-1", errors="ignore")
        if raw.startswith("%PDF-"):
            score += 35
            findings.append("Valid PDF binary header verified.")
        bad = [t for t in ["Canva", "Photoshop", "Illustrator", "Corel"] if t.lower() in raw.lower()]
        if bad:
            findings.append(f"Editing tool signature found: {', '.join(bad)}")
        else:
            score += 25
            findings.append("No editing software signature in PDF metadata.")
        findings.append("Upload JPG/PNG scan for live QR/Barcode & stamp pixel verification.")
        return ("Verified (PDF)" if score >= 70 else "Flagged for Manual Review"), score, findings

    try:
        pil_img = Image.open(io.BytesIO(file_bytes))
        w, h = pil_img.size
        exif_sw = ""
        if pil_img.getexif():
            for tid, val in pil_img.getexif().items():
                if ExifTags.TAGS.get(tid, tid) == "Software":
                    exif_sw = str(val)
        if any(t in exif_sw.lower() for t in ["photoshop", "canva", "gimp", "picsart"]):
            findings.append(f"Warning: Photo editor metadata detected ({exif_sw}).")
        else:
            score += 15
            findings.append("Metadata Audit: Clean (no Photoshop/Canva tags).")

        img_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        if w >= 400 and h >= 400 and sharpness >= 45.0:
            score += 20
            findings.append(f"Sharpness & Resolution OK ({w}x{h}px, score={sharpness:.1f}).")
        else:
            findings.append(f"Low resolution or blurry image ({w}x{h}px, score={sharpness:.1f}).")

        code_ok = False
        qr_data, qr_pts, _ = cv2.QRCodeDetector().detectAndDecode(img_bgr)
        if qr_pts is not None and qr_data:
            code_ok = True
            score += 30
            findings.append(f"QR Code Decoded: `{qr_data[:45]}`")

        if not code_ok and hasattr(cv2, "barcode"):
            ok, info, _, _ = cv2.barcode.BarcodeDetector().detectAndDecode(img_bgr)
            if ok and info:
                valid = [c for c in info if c]
                if valid:
                    code_ok = True
                    score += 30
                    findings.append(f"1D Barcode Decoded: `{valid[0]}`")

        if not code_ok:
            findings.append("No scannable QR/Barcode found (AI-generated or cropped document risk).")

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        stamp_mask = cv2.inRange(hsv, np.array([95, 50, 50]), np.array([155, 255, 255]))
        stamp_pct = (np.count_nonzero(stamp_mask) / stamp_mask.size) * 100
        if doc_category in ["transcript", "salary", "land"]:
            if 0.15 <= stamp_pct <= 18.0:
                score += 15
                findings.append(f"Official Blue/Purple Stamp Detected ({stamp_pct:.2f}% area).")
            else:
                findings.append("Official colored stamp region not detected.")
        elif code_ok:
            score += 15

        score = min(score, 100)
        status = "Authentic / Verified" if score >= 70 else ("Flagged for Manual Review" if score >= 45 else "High Risk / Likely Fake")
        return status, score, findings
    except Exception as e:
        return "Verification Error", 0, [f"Image scan error: {e}"]
# END OF PART B
df_dataset, merit_clf, need_clf, metrics = load_and_train_models()

st.title("🎓 Scholarship Eligibility Predictor Pro")
st.caption("Dual-Track Random Forest Classifier (25 Features) • Conditional Document & Barcode/QR Authenticity Verification")

tab_eval, tab_whatif, tab_bulk, tab_perf = st.tabs([
    "📋 Student Eligibility & Document Audit",
    "🎚️ What-If Simulator",
    "📂 Admin Bulk CSV Merit List",
    "📊 Model Performance & Dataset",
])

with tab_eval:
    t_col, n_col = st.columns([1.3, 1.7])
    track = t_col.selectbox("Select Scholarship Evaluation Track", ["Merit-Based (Honhaar Track)", "Need-Based (PEEF / HEC Track)"], key="main_track")
    student_name = n_col.text_input("Applicant Full Name", value="Muhammad Abdul Wasay", key="main_name")

    st.markdown("### 1️⃣ Academic, Personal & Socioeconomic Profile (25 Features)")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Academic Metrics**")
        cgpa = st.number_input("Current CGPA (out of 4.00)", 0.0, 4.0, 3.71, 0.01)
        matric_pct = st.number_input("Matric (10th) %", 40.0, 100.0, 88.5, 0.5)
        inter_pct = st.number_input("Inter (12th) %", 40.0, 100.0, 84.0, 0.5)
        board_type = 1 if st.selectbox("Previous Board", ["BISE / Local", "Federal / Cambridge"]) == "Federal / Cambridge" else 0
        attendance_pct = st.slider("Class Attendance (%)", 50.0, 100.0, 92.0, 0.5)
        failed_subjects = st.number_input("Failed Subjects", 0, 10, 0, 1)
        research_or_projects = st.number_input("Projects / Publications", 0, 20, 3, 1)
        extracurricular_score = st.slider("Extracurricular Score (1-10)", 1, 10, 7)

    with c2:
        st.markdown("**Financial & Utility Metrics**")
        monthly_income = st.number_input("Monthly Income (PKR)", 5000, 500000, 48000, 1000)
        electricity_bill = st.number_input("Avg. Electricity Bill (PKR)", 500, 100000, 6200, 500)
        gas_bill = st.number_input("Avg. Gas Bill (PKR)", 0, 50000, 2100, 200)
        occ_list = [
            "Unemployed / Retired",
            "Daily Wage / Labor",
            "Private Sector Job",
            "Govt Service",
            "Business / Self-Employed",
        ]
        selected_occ = st.selectbox("Guardian Occupation", occ_list, index=2)
        father_occupation = min(occ_list.index(selected_occ), 3)
        other_scholarship = 1 if st.checkbox("Receiving Another Scholarship?") else 0
        assets_score = st.slider("Household Asset Index (1-10)", 1, 10, 4)

    with c3:
        st.markdown("**Household & Personal Background**")
        family_size = st.number_input("Total Family Members", 1, 20, 6, 1)
        studying_siblings = st.number_input("Studying Siblings", 0, 10, 2, 1)
        earning_members = st.number_input("Earning Members", 0, 8, 1, 1)
        h_list = ["Rented House", "Joint / Family House", "Own House"]
        house_status = h_list.index(st.selectbox("Residential Status", h_list))
        house_area_marla = st.number_input("House Area (Marla)", 1, 100, 5, 1)
        agri_land_acres = st.number_input("Agricultural Land (Acres)", 0.0, 100.0, 0.0, 0.5)
        owns_car = 1 if st.checkbox("Family Owns a Car?") else 0
        r_list = ["Rural", "Semi-Urban", "Urban"]
        residency_area = r_list.index(st.selectbox("Residency Area", r_list, index=2))
        distance_from_campus_km = st.number_input("Distance from Campus (km)", 1, 500, 12, 1)
        is_orphan = 1 if st.checkbox("Orphan Student") else 0
        has_disability = 1 if st.checkbox("Person with Disability (PWD)") else 0

    st.markdown("---")
    st.markdown("### 2️⃣ Mandatory Document Upload & Authenticity Verification")
    st.info("Scans uploaded files for QR Codes, 1D Barcodes, Official Stamps, Sharpness & Editing Metadata.")

    exts = ["jpg", "jpeg", "png", "pdf"]
    uploaded_docs = {}
    is_merit = track.startswith("Merit")

    st.markdown("**Identity Documents (Required for Both Scholarships)**")
    id1, id2, id3, id4 = st.columns(4)
    uploaded_docs["Student CNIC / B-Form (Front)"] = (id1.file_uploader("Student CNIC Front", type=exts, key="id_s_front"), "cnic")
    uploaded_docs["Student CNIC / B-Form (Back)"] = (id2.file_uploader("Student CNIC Back", type=exts, key="id_s_back"), "cnic")
    uploaded_docs["Father / Guardian CNIC (Front)"] = (id3.file_uploader("Guardian CNIC Front", type=exts, key="id_g_front"), "cnic")
    uploaded_docs["Father / Guardian CNIC (Back)"] = (id4.file_uploader("Guardian CNIC Back", type=exts, key="id_g_back"), "cnic")

    bill_other_name = False
    if is_merit:
        st.markdown("**Academic Documents (Merit-Based Track)**")
        m_col1, m_col2, m_col3 = st.columns(3)
        uploaded_docs["10th (Matric) Result Card"] = (m_col1.file_uploader("Upload 10th Result Card", type=exts, key="m_10th"), "transcript")
        uploaded_docs["12th (Inter) Result Card"] = (m_col2.file_uploader("Upload 12th Result Card", type=exts, key="m_12th"), "transcript")
        uploaded_docs["University Transcript"] = (m_col3.file_uploader("Upload Uni Transcript", type=exts, key="m_uni"), "transcript")
    else:
        st.markdown("**Financial, Utility & Asset Documents (Need-Based Track)**")
        bill_other_name = st.checkbox(
            "Utility Bill is NOT in Father/Guardian's Name (Rented House / Joint Family / Relative Meter)",
            value=(house_status in [0, 1]),
            key="n_bill_other",
        )
        need_specs = [
            ("Father Income Certificate / Slip", "Father Income Proof", "n_inc", "salary"),
            ("Electricity Bill Photo", "Electricity Bill Photo", "n_elec", "bill"),
            ("Gas Bill Photo", "Gas Bill Photo", "n_gas", "bill"),
        ]
        if bill_other_name:
            need_specs.append(("Rent Agreement / NADRA FRC / Affidavit", "Upload Rent Agreement / FRC", "n_rent_frc", "land"))
        if selected_occ == "Business / Self-Employed":
            need_specs.append(("Business Proof (NTN / Bank Statement / Reg.)", "Upload Business Proof", "n_biz", "business"))
        if (agri_land_acres > 0.0) or (house_status == 2):
            need_specs.append(("Own Land / Property Fard", "Upload Land / Property Doc", "n_land", "land"))

        n_cols = st.columns(len(need_specs))
        for idx, (doc_title, btn_label, w_key, doc_cat) in enumerate(need_specs):
            uploaded_docs[doc_title] = (n_cols[idx].file_uploader(btn_label, type=exts, key=w_key), doc_cat)

    if st.button("🚀 Evaluate Eligibility & Verify Documents", type="primary", use_container_width=True):
        row = pd.DataFrame([{
            "cgpa": cgpa, "matric_pct": matric_pct, "inter_pct": inter_pct, "board_type": board_type,
            "attendance_pct": attendance_pct, "failed_subjects": failed_subjects,
            "research_or_projects": research_or_projects, "extracurricular_score": extracurricular_score,
            "monthly_income": monthly_income, "electricity_bill": electricity_bill, "gas_bill": gas_bill,
            "family_size": family_size, "studying_siblings": studying_siblings, "earning_members": earning_members,
            "house_status": house_status, "house_area_marla": house_area_marla, "agri_land_acres": agri_land_acres,
            "owns_car": owns_car, "residency_area": residency_area, "father_occupation": father_occupation,
            "is_orphan": is_orphan, "has_disability": has_disability, "other_scholarship": other_scholarship,
            "distance_from_campus_km": distance_from_campus_km, "assets_score": assets_score,
        }])[FEATURE_NAMES]

        clf = merit_clf if is_merit else need_clf
        pred = clf.predict(row)[0]
        prob = clf.predict_proba(row)[0][1] * 100

        st.markdown("---")
        st.markdown(f"## 🎯 Evaluation Report for **{student_name}**")
        st.write(f"**Track:** {track} | **Evaluated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        m1, m2, m3 = st.columns(3)
        m1.success("✅ **ML Prediction: ELIGIBLE**") if pred == 1 else m1.error("❌ **ML Prediction: NOT ELIGIBLE**")
        m2.metric("Random Forest Match Probability", f"{prob:.2f}%")
        m3.metric("Per-Capita Monthly Income", f"PKR {monthly_income / max(family_size, 1):,.0f}")

        if not is_merit and bill_other_name:
            st.info("ℹ️ **Meter Ownership Rule:** Utility bills are registered under Landlord/Relative name — cross-verification via **Rent Agreement / NADRA FRC** enabled.")

        st.markdown("### 🛡️ Document Authenticity & Barcode/QR Audit")
        missing_any, fake_risk = False, False
        for label, (f_obj, cat) in uploaded_docs.items():
            if f_obj is None:
                missing_any = True
                st.warning(f"**{label}:** Not uploaded yet.")
            else:
                status, d_score, notes = verify_uploaded_document(f_obj, cat)
                if "High Risk" in status or "Rejected" in status:
                    fake_risk = True
                    st.error(f"**{label}** — `{status}` (Trust Score: {d_score}/100)")
                elif "Flagged" in status:
                    st.warning(f"**{label}** — `{status}` (Trust Score: {d_score}/100)")
                else:
                    st.success(f"**{label}** — `{status}` (Trust Score: {d_score}/100)")
                with st.expander(f"Forensic Scan Details: {label}"):
                    for n_txt in notes:
                        st.write(f"- {n_txt}")

        if pred == 1 and (missing_any or fake_risk):
            st.warning("⚠️ **Administrative Hold:** Candidate meets ML criteria, but final approval requires all verified documents.")

        st.markdown("### 📌 Top 6 Decision Factors (25-Feature Random Forest)")
        imp = pd.Series(clf.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False).head(6)
        st.bar_chart(imp)

with tab_whatif:
    st.markdown("### 🎚️ Real-Time Eligibility Sensitivity Simulator")
    s_track = st.radio("Simulator Track", ["Merit-Based (Honhaar Track)", "Need-Based (PEEF / HEC Track)"], horizontal=True, key="sim_track_radio")
    sc1, sc2, sc3 = st.columns(3)
    s_cgpa = sc1.slider("Simulated CGPA", 2.00, 4.00, 3.50, 0.05)
    s_inter = sc1.slider("Simulated Inter %", 50.0, 98.0, 82.0, 1.0)
    s_inc = sc2.slider("Simulated Income (PKR)", 10000, 200000, 50000, 5000)
    s_bill = sc2.slider("Simulated Electricity Bill (PKR)", 1000, 35000, 6500, 500)
    s_fam = sc3.slider("Simulated Family Size", 2, 12, 6, 1)
    s_car = 1 if sc3.selectbox("Owns Car?", ["No", "Yes"], key="sim_car_select") == "Yes" else 0

    s_df = pd.DataFrame([{
        "cgpa": s_cgpa, "matric_pct": 85.0, "inter_pct": s_inter, "board_type": 0, "attendance_pct": 90.0,
        "failed_subjects": 0, "research_or_projects": 2, "extracurricular_score": 6, "monthly_income": s_inc,
        "electricity_bill": s_bill, "gas_bill": 2000, "family_size": s_fam, "studying_siblings": 2,
        "earning_members": 1, "house_status": 0, "house_area_marla": 5, "agri_land_acres": 0.0,
        "owns_car": s_car, "residency_area": 1, "father_occupation": 2, "is_orphan": 0,
        "has_disability": 0, "other_scholarship": 0, "distance_from_campus_km": 15, "assets_score": 4,
    }])[FEATURE_NAMES]
    s_clf = merit_clf if s_track.startswith("Merit") else need_clf
    st.metric("Simulated Selection Probability", f"{s_clf.predict_proba(s_df)[0][1] * 100:.2f}%")

with tab_bulk:
    st.markdown("### 📂 Admin Bulk CSV Merit List Generator")
    st.download_button("⬇️ Download Sample 25-Feature CSV", df_dataset.head(10).to_csv(index=False).encode("utf-8"), "sample_students.csv", "text/csv")
    b_track = st.selectbox("Bulk Track", ["Merit-Based (Honhaar Track)", "Need-Based (PEEF / HEC Track)"], key="bulk_track_select")
    b_file = st.file_uploader("Upload Applicants CSV", type=["csv"], key="bulk_csv_uploader")
    if b_file:
        b_df = pd.read_csv(b_file)
        if all(c in b_df.columns for c in FEATURE_NAMES):
            b_clf = merit_clf if b_track.startswith("Merit") else need_clf
            b_df["Match_Probability_%"] = np.round(b_clf.predict_proba(b_df[FEATURE_NAMES])[:, 1] * 100, 2)
            b_df["Status"] = np.where(b_clf.predict(b_df[FEATURE_NAMES]) == 1, "Eligible", "Not Eligible")
            st.dataframe(b_df.sort_values(by="Match_Probability_%", ascending=False), use_container_width=True)
        else:
            st.error("CSV is missing required 25 feature columns.")

with tab_perf:
    st.markdown("### 📊 Random Forest Evaluation Metrics")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Merit Train Accuracy", f"{metrics['m_tr']:.2f}%")
    p2.metric("Merit Test Accuracy", f"{metrics['m_te']:.2f}%")
    p3.metric("Need Train Accuracy", f"{metrics['n_tr']:.2f}%")
    p4.metric("Need Test Accuracy", f"{metrics['n_te']:.2f}%")
    st.dataframe(df_dataset.head(15), use_container_width=True)
# END OF PART C