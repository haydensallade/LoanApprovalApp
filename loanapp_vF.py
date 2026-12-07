# -*- coding: utf-8 -*-
# =========================================================
# BUS 458H Final - Loan Approval Streamlit App
# Names: Hayden Sallade  |  Who did what: Hayden Sallade (all work)
# Loads the trained decision tree (loan_approval_model.pkl), scores one applicant,
# applies our cutoff, and recommends a lender.
# =========================================================

import pickle
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# SETTINGS - change these to match YOUR notebook
# ---------------------------------------------------------
MODEL_FILE = "loan_approval_model.pkl"   # must match the file name in GitHub exactly (case-sensitive)
CUTOFF = 0.5                  # <-- REPLACE with your chosen cutoff from section 4.4
ROUTING_METHOD = "bands"      # "bands" = use BAND_HI / BAND_LO below
                              # "simulate" = score as each lender, pick highest expected payout
BAND_HI = 0.6784                # <-- REPLACE: approval probability at or above this -> Lender B
BAND_LO = 0.6601                # <-- REPLACE: at or above this (but below BAND_HI) -> Lender A
PAYOUTS = {"A": 250, "B": 350, "C": 150}

# ---------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------
st.set_page_config(page_title="Loan Approval Predictor", page_icon="💳", layout="wide")
st.title("💳 Loan Approval Predictor & Lender Routing")
st.markdown("**BUS 458H: Data to Decisions** · Hayden Sallade")
st.markdown(
    "Enter an applicant's information to estimate the probability of loan approval "
    "and see which lending partner the application should be routed to."
)
st.divider()


# ---------------------------------------------------------
# LOAD MODEL (cached so it only loads once)
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)


model = load_model()

# ---------------------------------------------------------
# INPUT FORM - only the variables the model was trained on
# Ranges below come from the training data; adjust them to your describe() output
# ---------------------------------------------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### Credit & Loan")
    fico = st.slider("FICO score", min_value=385, max_value=850, value=634, step=1)
    requested = st.number_input(
        "Requested loan amount ($)", min_value=5000, max_value=125000, value=44000, step=1000
    )
    reason = st.selectbox(
        "Reason for the loan",
        ["cover_an_unexpected_cost", "credit_card_refinancing", "debt_conslidation",
         "home_improvement", "major_purchase", "other"],
    )

with col2:
    st.markdown("#### Income & Housing")
    income = st.number_input(
        "Monthly gross income ($)", min_value=0, max_value=14000, value=5150, step=100
    )
    housing = st.number_input(
        "Monthly housing payment ($)", min_value=300, max_value=3300, value=1650, step=50
    )
    bankrupt = st.radio("Ever bankrupt or foreclosed?", ["No", "Yes"], horizontal=True)

with col3:
    st.markdown("#### Employment")
    emp_status = st.selectbox("Employment status", ["full_time", "part_time", "unemployed"])
    emp_sector = st.selectbox(
        "Employment sector",
        ["Unknown", "communication_services", "consumer_discretionary", "consumer_staples",
         "energy", "financials", "health_care", "industrials", "information_technology",
         "materials", "real_estate", "utilities"],
    )

# ---------------------------------------------------------
# BUILD ONE-ROW DATAFRAME AND MATCH THE TRAINING COLUMNS
# ---------------------------------------------------------
def fico_group(score):
    """Same FICO bands as the training data (only used if the model includes Fico_Score_group)."""
    if score < 580:
        return "poor"
    if score < 670:
        return "fair"
    if score <= 740:
        return "good"
    if score <= 800:
        return "very_good"
    return "excellent"


applicant = pd.DataFrame([{
    "Fico_Score_group": fico_group(fico),
    "Reason": reason,
    "Requested_Loan_Amount": requested,
    "FICO_score": fico,
    "Employment_Status": emp_status,
    "Employment_Sector": emp_sector,
    "Monthly_Gross_Income": income,
    "Monthly_Housing_Payment": housing,
    "Ever_Bankrupt_or_Foreclose": 1 if bankrupt == "Yes" else 0,
}])

# Create dummy variables the same way as in training, then line the columns up
# with exactly what the model saw (missing dummy columns are filled with 0)
X_input = pd.get_dummies(applicant)
X_input = X_input.reindex(columns=model.feature_names_in_, fill_value=0)

st.divider()

# ---------------------------------------------------------
# PREDICT, APPLY CUTOFF, ROUTE TO A LENDER
# ---------------------------------------------------------
lender_cols = [c for c in model.feature_names_in_ if c.startswith("Lender_")]

def prob_by_lender(X_row):
    """Approval probability if the applicant were sent to each lender (model uses Lender)."""
    probs = {}
    for lender_opt in ["A", "B", "C"]:
        X_sim = X_row.copy()
        for L in ["A", "B", "C"]:
            col = f"Lender_{L}"
            if col in X_sim.columns:
                X_sim[col] = 1 if lender_opt == L else 0
        probs[lender_opt] = model.predict_proba(X_sim)[0, 1]
    return probs


if st.button("Evaluate application", type="primary"):

    if lender_cols and ROUTING_METHOD == "simulate":
        # Score the applicant as if sent to each lender, pick the highest expected payout
        probs = prob_by_lender(X_input)
        exp_payouts = {L: probs[L] * PAYOUTS[L] for L in probs}
        best = max(exp_payouts, key=exp_payouts.get)
        prob = probs[best]
        lender = best if prob >= CUTOFF else None

        st.markdown("##### Approval probability by lender")
        st.dataframe(pd.DataFrame({
            "Lender": list(probs.keys()),
            "Approval probability": [f"{p:.1%}" for p in probs.values()],
            "Expected payout": [f"${v:.0f}" for v in exp_payouts.values()],
        }), hide_index=True)
    else:
        # Route by probability bands
        if lender_cols:
            # Model uses Lender: use the applicant's average approval probability across
            # the three lenders as one lender-neutral score (matches the notebook band cell)
            prob = sum(prob_by_lender(X_input).values()) / 3
        else:
            prob = model.predict_proba(X_input)[0, 1]   # probability of Approved = 1

        if prob < CUTOFF:
            lender = None
        elif prob >= BAND_HI:
            lender = "B"
        elif prob >= BAND_LO:
            lender = "A"
        else:
            lender = "C"

    m1, m2, m3 = st.columns(3)
    m1.metric("Approval probability", f"{prob:.1%}")
    m2.metric("Cutoff used", f"{CUTOFF:.0%}")
    m3.metric("Recommended lender", lender if lender else "None")

    if lender is None:
        st.error("🛑 Below the approval cutoff - do not route this application to a lender.")
    else:
        st.success(
            f"✅ Likely approval - route to **Lender {lender}** "
            f"(payout ${PAYOUTS[lender]} if approved; expected payout ${prob * PAYOUTS[lender]:.0f})."
        )
