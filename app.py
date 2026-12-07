"""Framingham MI / fatal CHD app: cohort explorer + risk estimator."""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from features import engineer  # must be importable so joblib can load the pipelines

st.set_page_config(page_title="Framingham MI risk", layout="wide")

URL = ("https://raw.githubusercontent.com/LUCE-Blockchain/Databases-for-teaching/"
       "refs/heads/main/Framingham%20Dataset.csv")
FEATURES_C = ["CIGPDAY", "AGE", "SEX", "SYSBP", "DIABP", "BPMEDS",
              "TOTCHOL", "GLUCOSE", "DIABETES", "BMI"]


@st.cache_data
def load_cohort():
    """Same cohort as the notebook: Period 1, PREVCHD == 0, complete for feature set C."""
    raw = pd.read_csv(URL)
    d = raw[(raw["PERIOD"] == 1) & (raw["PREVCHD"] == 0)].copy()
    d = d.dropna(subset=FEATURES_C + ["MI_FCHD"]).reset_index(drop=True)
    d["Sex"] = d["SEX"].map({1: "Men", 2: "Women"})
    d["Outcome"] = d["MI_FCHD"].map({0: "No MI/fatal CHD", 1: "MI/fatal CHD"})
    return d


@st.cache_resource
def load_models():
    with open("model_info.json") as f:
        info = json.load(f)
    models = {"A": joblib.load("model_A.joblib"), "C": joblib.load("model_C.joblib")}
    return models, info


cohort = load_cohort()
models, info = load_models()
defaults = info["defaults_for_inputs_without_slider"]

st.title("Predicting MI or fatal CHD: Framingham Heart Study")
st.caption("Exploring cardiovascular risk factors through data analysis and machine learning-based risk estimation.")

tab_explore, tab_risk, tab_about = st.tabs(["Explore the cohort", "Risk estimator", "About"])

# ---------------------------------------------------------------- explorer
with tab_explore:
    c1, c2 = st.columns(2)
    marker = c1.selectbox("Marker", ["AGE", "SYSBP", "DIABP", "TOTCHOL", "GLUCOSE", "BMI", "CIGPDAY"],
                          index=1)
    sex = c2.radio("Sex", ["Both", "Men", "Women"], horizontal=True)
    data = cohort if sex == "Both" else cohort[cohort["Sex"] == sex]

    m1, m2, m3 = st.columns(3)
    m1.metric("Participants", f"{len(data):,}")
    m2.metric("Events", f"{int(data['MI_FCHD'].sum()):,}")
    m3.metric("Event rate", f"{100 * data['MI_FCHD'].mean():.1f}%")

    left, right = st.columns(2)
    fig1 = px.histogram(data, x=marker, color="Outcome", barmode="overlay",
                        histnorm="probability density", opacity=0.6, nbins=40,
                        title=f"{marker} by outcome")
    left.plotly_chart(fig1, width="stretch")

    q = pd.qcut(data[marker], 4, duplicates="drop")
    rate = (data.groupby(q, observed=True)["MI_FCHD"].agg(["mean", "count"]).reset_index())
    rate[marker] = rate[marker].astype(str)
    rate["Event rate (%)"] = (100 * rate["mean"]).round(1)
    fig2 = px.bar(rate, x=marker, y="Event rate (%)", hover_data=["count"],
                  title=f"Event rate by {marker} quartile")
    right.plotly_chart(fig2, width="stretch")

# ---------------------------------------------------------------- risk
with tab_risk:
    st.write("Enter baseline values. Each model returns the estimated probability of "
             "hospitalised MI or fatal CHD within the 24-year follow-up.")
    a, b, c = st.columns(3)
    with a:
        age = st.slider("Age (years)", 32, 81, int(defaults["AGE"]))
        sex_in = st.radio("Sex", ["Male", "Female"], horizontal=True)
        cig = st.slider("Cigarettes per day", 0, 90, int(defaults["CIGPDAY"]))
        bmi = st.slider("BMI (kg/m²)", 14.4, 56.8, float(defaults["BMI"]))
    with b:
        sysbp = st.slider("Systolic BP (mmHg)", 83, 295, int(defaults["SYSBP"]))
        diabp = st.slider("Diastolic BP (mmHg)", 30, 150, int(defaults["DIABP"]))
        bpmeds = st.radio("Antihypertensive medication", ["No", "Yes"], horizontal=True)
    with c:
        chol = st.slider("Total cholesterol (mg/dL)", 107, 696, int(defaults["TOTCHOL"]))
        gluc = st.slider("Glucose (mg/dL)", 39, 478, int(defaults["GLUCOSE"]))
        diab = st.radio("Diabetes", ["No", "Yes"], horizontal=True)

    if diabp >= sysbp:
        st.warning("Diastolic pressure should be lower than systolic pressure.")

    row = pd.DataFrame([{
        "CIGPDAY": cig, "AGE": age, "SEX": 1 if sex_in == "Male" else 2,
        "SYSBP": sysbp, "DIABP": diabp, "BPMEDS": int(bpmeds == "Yes"),
        "TOTCHOL": chol, "GLUCOSE": gluc, "DIABETES": int(diab == "Yes"), "BMI": bmi}])

    r1, r2 = st.columns(2)
    for col, key, label in [(r1, "A", "Model A: smoking, age, sex"),
                            (r2, "C", "Model C: + blood pressure, cholesterol, glucose, BMI")]:
        cols = info[f"model_{key}"]["columns"]
        thr = info[f"model_{key}"]["threshold"]
        risk = float(models[key].predict_proba(row[cols])[0, 1])
        with col:
            st.subheader(label)
            st.metric("Estimated risk", f"{100 * risk:.1f}%")
            st.write(f"Decision threshold {thr:.2f}: "
                     + ("**flagged as higher risk**" if risk >= thr else "**not flagged**"))
    st.caption("Models were trained with class weighting, so the percentages are relative risk "
               "scores rather than calibrated absolute probabilities.")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
**Research question.** How much do blood pressure, cholesterol, glucose and BMI improve the
prediction of MI or fatal CHD beyond cigarettes per day, and does this differ by sex?

**Cohort.** Framingham baseline exam (Period 1), no prevalent CHD, complete for all model C
variables (N = {len(cohort):,}; event rate {100 * cohort['MI_FCHD'].mean():.1f}%).

**Models.** Tuned logistic regression pipelines (feature engineering, scaling, classifier);
thresholds chosen on out-of-fold training predictions.

**Limitations.** One baseline exam, binary 24-year outcome, total cholesterol only,
1950s cohort. Test ROC-AUC was about 0.68 (model A) and 0.74 (model C).
""")
