"""Real-time loan applicant scoring app.  Run:  streamlit run app.py"""
import uuid
from datetime import datetime

import streamlit as st

from credit_model import CreditScorer, assess
from report import build_pdf, contribution_figure

st.set_page_config(page_title="Credit Risk Scoring", page_icon="🏦", layout="wide")


@st.cache_resource(show_spinner="Loading model (trains on first run, about a minute)...")
def get_scorer() -> CreditScorer:
    return CreditScorer()


scorer = get_scorer()

# ---------------- Sidebar: institution policy ----------------
st.sidebar.header("Lending policy")
approve_cut = st.sidebar.slider("Auto-approve below PD", 1, 15, 5, format="%d%%") / 100
decline_cut = st.sidebar.slider("Decline at or above PD", 5, 50, 15, format="%d%%") / 100
if decline_cut <= approve_cut:
    st.sidebar.error("Decline cutoff must be higher than the approve cutoff.")
    st.stop()
st.sidebar.caption("Between the two cutoffs, applications go to manual review.")

# ---------------- Application form ----------------
st.title("🏦 Loan Application Risk Assessment")
st.caption("Enter applicant details to get an instant risk score and a decision report.")

with st.form("application"):
    st.subheader("Applicant")
    c1, c2, c3 = st.columns(3)
    name = c1.text_input("Full name (optional)")
    age = c2.number_input("Age", 16, 100, 35)
    annual_income = c3.number_input("Annual income ($)", 0.0, 5_000_000.0, 65_000.0, 1_000.0)

    c1, c2, c3, c4 = st.columns(4)
    employment_type = c1.selectbox("Employment type", ["salaried", "self_employed", "contract"])
    employment_years = c2.number_input("Years in current job", 0.0, 50.0, 4.0, 0.5)
    home_ownership = c3.selectbox("Housing", ["rent", "mortgage", "own"])
    monthly_debt = c4.number_input("Monthly debt payments ($)", 0.0, 100_000.0, 900.0, 50.0)

    st.subheader("Loan request")
    c1, c2, c3 = st.columns(3)
    loan_amount = c1.number_input("Loan amount ($)", 500.0, 500_000.0, 15_000.0, 500.0)
    loan_term = c2.selectbox("Term (months)", [24, 36, 48, 60], index=1)
    loan_purpose = c3.selectbox(
        "Purpose", ["debt_consolidation", "home_improvement", "auto", "education", "other"])

    st.subheader("Credit profile")
    c1, c2, c3, c4 = st.columns(4)
    history_years = c1.number_input("Credit history (years)", 0.0, 60.0, 7.0, 0.5)
    open_accounts = c2.number_input("Open accounts", 0, 50, 5)
    utilization = c3.slider("Credit utilization", 0, 100, 35, format="%d%%") / 100
    delinquencies = c4.number_input("Delinquencies (last 2 yrs)", 0, 20, 0)
    prior_default = st.checkbox("Applicant has a prior default on record")

    submitted = st.form_submit_button("Assess application", type="primary")

if submitted:
    if age < 18:
        st.error("Applicant must be at least 18 years old.")
    elif annual_income <= 0:
        st.error("Annual income must be greater than zero.")
    else:
        st.session_state["applicant"] = {
            "application_id": uuid.uuid4().hex[:8].upper(),
            "submitted_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "name": name, "age": age, "annual_income": annual_income,
            "employment_type": employment_type, "employment_years": employment_years,
            "home_ownership": home_ownership, "monthly_debt_payments": monthly_debt,
            "loan_amount": loan_amount, "loan_term_months": loan_term,
            "loan_purpose": loan_purpose, "credit_history_years": history_years,
            "open_accounts": int(open_accounts), "credit_utilization": utilization,
            "delinquencies_2y": int(delinquencies), "prior_default": int(prior_default),
        }

# ---------------- Results (re-computed so policy sliders update live) ----------------
if "applicant" in st.session_state:
    a = assess(scorer, st.session_state["applicant"], approve_cut, decline_cut)
    color = {"APPROVE": "green", "MANUAL REVIEW": "orange", "DECLINE": "red"}[a["decision"]]

    st.divider()
    st.header(f"Recommendation: :{color}[{a['decision']}]")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Credit score (300-850)", a["score"])
    m2.metric("Probability of default", f"{a['prob']:.1%}")
    t = a["terms"]
    m3.metric("Indicative rate (APR)", f"{t['rate']:.2f}%" if t else "n/a")
    m4.metric("Est. monthly payment", f"${t['payment']:,.0f}" if t else "n/a")

    left, right = st.columns(2)
    with left:
        st.subheader("Factors increasing risk")
        for r in a["risk_factors"] or ["None identified"]:
            st.write(f"- {r}")
        st.subheader("Factors reducing risk")
        for r in a["protective"] or ["None identified"]:
            st.write(f"- {r}")
        if a["flags"]:
            st.subheader("Policy referral triggers")
            for f in a["flags"]:
                st.warning(f)
    with right:
        st.subheader("Why this score (SHAP)")
        st.pyplot(contribution_figure(a["contrib"]))

    st.download_button("📄 Download decision report (PDF)", data=build_pdf(a),
                       file_name=f"credit_decision_{a['applicant']['application_id']}.pdf",
                       mime="application/pdf", type="primary")
