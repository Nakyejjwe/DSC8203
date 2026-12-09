"""
Streamlit prototype: drug adverse-event report triage (DSC8203, Part C, Q4)
Run from the project folder:   streamlit run streamlit_app.py
Needs these files in the same folder: <ACCESS_NOS>_recommended_model.pkl and <ACCESS_NOS>_clean.csv
"""
import pickle
import numpy as np
import pandas as pd
import streamlit as st

ACCESS_NOS = "B40341_B35396"          # same value as in the notebooks

st.set_page_config(page_title="Drug safety report triage", page_icon="💊", layout="centered")


@st.cache_resource
def load_model():
    with open(f"{ACCESS_NOS}_recommended_model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_options():
    """Menu options and the base rate come from the clean training data (no personal data in it)."""
    try:
        df = pd.read_csv(f"{ACCESS_NOS}_clean.csv", dtype={"route_group": str, "country_group": str})
        return {"routes": sorted(df["route_group"].dropna().astype(str).unique()),
                "countries": sorted(df["country_group"].dropna().astype(str).unique()),
                "base_rate": float(df["serious"].mean())}
    except Exception:
        return {"routes": ["Unknown"], "countries": ["Unknown"], "base_rate": 0.76}


REPORTERS = ["Physician", "Pharmacist", "Other health professional", "Consumer", "Unknown"]


def build_features(inp, med):
    """Same feature steps as the Part B notebook (function prep)."""
    n_drugs = max(int(inp["n_drugs"]), 1)
    log_nd = np.log(n_drugs) - np.log(3)
    age = inp["age"] if inp["age_known"] else med["age"]
    weight = inp["weight"] if inp["weight_known"] else med["weight"]
    age10 = (age - 45) / 10
    row = {"n_drugs": n_drugs, "log_ndrugs": log_nd, "n_reactions": inp["n_reactions"],
           "reactions_per_drug": inp["n_reactions"] / n_drugs, "polypharmacy": int(n_drugs >= 5),
           "age10": age10, "weight10": (weight - 70) / 10,
           "age_missing": int(not inp["age_known"]), "weight_missing": int(not inp["weight_known"]),
           "year_c": inp["year"] - 2021, "ndrugs_x_age": log_nd * age10,
           "patient_sex": inp["sex"], "reporter_type": inp["reporter"],
           "route_group": inp["route"], "country_group": inp["country"]}
    return pd.DataFrame([row])


st.title("💊 Drug safety report triage")
st.caption("Decision-support prototype for a hospital pharmacovigilance officer. DSC8203 Data Science Lifecycle project.")

try:
    rec = load_model()
except FileNotFoundError:
    st.error(f"Model file {ACCESS_NOS}_recommended_model.pkl not found. Run the Part B notebook first and keep this app in the same folder.")
    st.stop()
opts = load_options()

# ---------------- 1. User inputs ----------------
st.header("1. Enter the report details")
c1, c2 = st.columns(2)
with c1:
    n_drugs = st.number_input("Number of drugs listed on the report", min_value=1, max_value=60, value=3)
    n_reactions = st.number_input("Number of reactions listed", min_value=1, max_value=60, value=2)
    sex = st.selectbox("Patient sex", ["Female", "Male", "Unknown"])
    reporter = st.selectbox("Who reported it?", REPORTERS)
    year = st.number_input("Report year", min_value=2018, max_value=2035, value=2024)
with c2:
    age_known = st.checkbox("Patient age is known", value=True)
    age = st.slider("Patient age (years)", 0, 100, 40, disabled=not age_known)
    weight_known = st.checkbox("Patient weight is known", value=False)
    weight = st.slider("Patient weight (kg)", 3, 200, 65, disabled=not weight_known)
    route = st.selectbox("Route of administration (code)", opts["routes"])
    country = st.selectbox("Country where it occurred", opts["countries"])

inputs = {"n_drugs": n_drugs, "n_reactions": n_reactions, "sex": sex, "reporter": reporter, "year": year,
          "age_known": age_known, "age": age, "weight_known": weight_known, "weight": weight,
          "route": route, "country": country}

# ---------------- 2. Prediction output ----------------
st.header("2. Prediction")
if st.button("Predict seriousness", type="primary"):
    X = build_features(inputs, rec["medians"])[rec["num"] + rec["cat"]]
    prob = float(rec["model"].predict_proba(X)[:, 1][0])
    base = opts["base_rate"]
    st.metric("Predicted probability that this report is serious", f"{prob:.0%}",
              delta=f"{(prob - base) * 100:+.0f} points vs the typical report ({base:.0%})")
    st.progress(min(max(prob, 0.0), 1.0))

    # ---------------- 3. Recommendation panel ----------------
    st.header("3. Recommendation")
    if prob >= base + 0.10:
        st.error("🔴 HIGH PRIORITY: review this report first. It looks more serious than the typical report.")
        advice = ["Assign to a pharmacist or clinician for review today.",
                  "Check the full drug list for interactions and known high-risk drugs.",
                  "Request missing details (dose, indication, outcome) from the reporter."]
    elif prob <= base - 0.10:
        st.success("🟢 LOW PRIORITY: routine queue. It looks less serious than the typical report.")
        advice = ["Review in the normal weekly batch.", "Keep it on file; escalate if new information arrives."]
    else:
        st.warning("🟡 MEDIUM PRIORITY: review in the standard queue.")
        advice = ["Review within the standard time frame.", "Escalate if the reporter adds severe outcomes."]
    for a in advice:
        st.write("• " + a)
    if not age_known or not weight_known:
        st.info("Age or weight is missing. Predictions are less reliable when patient details are missing; try to obtain them.")
    st.caption("This tool supports, and never replaces, clinical and pharmacological judgement. "
               "Scores reflect patterns in voluntary reports (US FDA data, 12 drugs), not proven causes, and must be validated locally before routine use.")

with st.expander("About this model"):
    st.write(f"Model used: **{rec['name']}**. It was trained on voluntary adverse-event reports (openFDA) and tested on drugs it had never seen. "
             "Inputs are limited to non-identifying report characteristics. See the project report for performance, limits and the monitoring plan.")
