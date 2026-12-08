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
               "scores rather than calibrated absolute probabilities.")"""Framingham MI / fatal CHD app: cohort explorer, risk estimator, results and about page."""
import json
import math

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from features import engineer  # must be importable so joblib can load the pipelines

# ------------------------------------------------------------------ EDIT THESE
COURSE = "[course name and code]"
GITHUB_URL = "https://github.com/[your-username]/framingham-app"
TEAM = [("Natalie", "data foundation and sex analysis"),
        ("Cas", "modelling"),
        ("Mishti", "outliers, descriptive analysis and this app")]
# --------------------------------------------------------------------------

st.set_page_config(page_title="Framingham MI risk", layout="wide")

URL = ("https://raw.githubusercontent.com/LUCE-Blockchain/Databases-for-teaching/"
       "refs/heads/main/Framingham%20Dataset.csv")
FEATURES_C = ["CIGPDAY", "AGE", "SEX", "SYSBP", "DIABP", "BPMEDS",
              "TOTCHOL", "GLUCOSE", "DIABETES", "BMI"]

DISCLAIMER = (
    "**Educational demonstration only.** This app was built for a university course. "
    "Its estimates come from models trained on a 1950s cohort and are not medical advice, "
    "a diagnosis or a risk assessment for any real person. Being flagged as higher risk "
    "does not mean someone will have a heart attack, and not being flagged does not mean "
    "they will not. For any health question, consult a healthcare professional.")


@st.cache_data
def load_cohort():
    """Same cohort as the notebook: Period 1, PREVCHD == 0, complete for feature set C."""
    raw = pd.read_csv(URL)
    d = raw[(raw["PERIOD"] == 1) & (raw["PREVCHD"] == 0)].copy()
    n_before = len(d)
    d = d.dropna(subset=FEATURES_C + ["MI_FCHD"]).reset_index(drop=True)
    d["Sex"] = d["SEX"].map({1: "Men", 2: "Women"})
    d["Outcome"] = d["MI_FCHD"].map({0: "No MI/fatal CHD", 1: "MI/fatal CHD"})
    return d, n_before


@st.cache_resource
def load_models():
    with open("model_info.json") as f:
        info = json.load(f)
    models = {"A": joblib.load("model_A.joblib"), "C": joblib.load("model_C.joblib")}
    return models, info


def load_results():
    """Test-set AUCs with bootstrap CIs, exported from the notebook (None if not there yet)."""
    try:
        with open("results_by_sex.json") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def to_probability(score, prevalence):
    """Undo the class-weight distortion: balanced weights act like a 50% prevalence, so the
    odds are rescaled by prevalence / (1 - prevalence) to match the real event rate."""
    odds = score / (1 - score) * prevalence / (1 - prevalence)
    return odds / (1 + odds)


def slider_range(col, decimals=0):
    """1st to 99th percentile of the cohort, so sliders stay within typical values."""
    lo, hi = cohort[col].quantile([0.01, 0.99])
    if decimals == 0:
        return int(math.floor(lo)), int(math.ceil(hi))
    return round(float(lo), decimals), round(float(hi), decimals)


cohort, n_before = load_cohort()
models, info = load_models()
results = load_results()
defaults = info["defaults_for_inputs_without_slider"]
prevalence = results["train_prevalence"] if results else float(cohort["MI_FCHD"].mean())

st.title("Predicting MI or fatal CHD: Framingham Heart Study")
st.caption("Educational prototype for a course project. Not a clinical tool.")

tab_explore, tab_risk, tab_results, tab_about = st.tabs(
    ["Explore the cohort", "Risk estimator", "Results", "About"])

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
    st.warning(DISCLAIMER)
    st.write("Enter baseline values. Each model estimates the probability of hospitalised MI or "
             f"fatal CHD within the 24-year follow-up. Estimates are rescaled so that the average "
             f"matches the cohort's event rate ({100 * prevalence:.1f}%), and they are approximate.")
    st.caption("Slider ranges cover the 1st to 99th percentile of the cohort; values outside "
               "this range are rare in the data and would be unreliable.")

    a, b, c = st.columns(3)
    with a:
        lo, hi = slider_range("AGE")
        age = st.slider("Age (years)", lo, hi, int(defaults["AGE"]))
        sex_in = st.radio("Sex", ["Male", "Female"], horizontal=True)
        lo, hi = slider_range("CIGPDAY")
        cig = st.slider("Cigarettes per day", lo, hi, int(defaults["CIGPDAY"]))
        lo, hi = slider_range("BMI", 1)
        bmi = st.slider("BMI (kg/m²)", lo, hi, float(defaults["BMI"]), step=0.1)
    with b:
        lo, hi = slider_range("SYSBP")
        sysbp = st.slider("Systolic BP (mmHg)", lo, hi, int(defaults["SYSBP"]))
        lo, hi = slider_range("DIABP")
        diabp = st.slider("Diastolic BP (mmHg)", lo, hi, int(defaults["DIABP"]))
        bpmeds = st.radio("Antihypertensive medication", ["No", "Yes"], horizontal=True)
    with c:
        lo, hi = slider_range("TOTCHOL")
        chol = st.slider("Total cholesterol (mg/dL)", lo, hi, int(defaults["TOTCHOL"]))
        lo, hi = slider_range("GLUCOSE")
        gluc = st.slider("Glucose (mg/dL)", lo, hi, int(defaults["GLUCOSE"]))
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
        score = float(models[key].predict_proba(row[cols])[0, 1])
        with col:
            st.subheader(label)
            st.metric("Estimated 24-year risk", f"{100 * to_probability(score, prevalence):.1f}%")
            st.write("Screening flag: "
                     + ("**flagged as higher risk**" if score >= thr else "**not flagged**"))
    st.caption("The flag uses a cut-off chosen on the training data to catch about 75% of "
               "events, at the cost of many false alarms. It is a statistical classification, "
               "not clinical advice.")

# ---------------------------------------------------------------- results
with tab_results:
    st.header("Do the clinical markers add predictive value beyond smoking?")
    if results is None:
        st.info("Results file `results_by_sex.json` not found. Export it from the modelling "
                "notebook and add it to the repository.")
    else:
        groups = ["Overall", "Men", "Women"]
        o = results["Overall"]
        st.markdown(
            f"On the held-out test set (n = {o['n']}, {o['events']} events), model A "
            f"(smoking, age, sex) reached an ROC-AUC of {o['A']['est']:.2f} "
            f"(95% CI {o['A']['lo']:.2f} to {o['A']['hi']:.2f}). Adding blood pressure, "
            f"cholesterol, glucose and BMI (model C) raised it to {o['C']['est']:.2f} "
            f"({o['C']['lo']:.2f} to {o['C']['hi']:.2f}), a gain of {o['gain']['est']:.2f} "
            f"({o['gain']['lo']:.2f} to {o['gain']['hi']:.2f}).")

        fmt = lambda d: f"{d['est']:.2f} ({d['lo']:.2f} to {d['hi']:.2f})"
        table = pd.DataFrame({
            "Group": groups,
            "Test n (events)": [f"{results[g]['n']} ({results[g]['events']})" for g in groups],
            "AUC model A": [fmt(results[g]["A"]) for g in groups],
            "AUC model C": [fmt(results[g]["C"]) for g in groups],
            "Gain C minus A": [fmt(results[g]["gain"]) for g in groups]})
        st.table(table.set_index("Group"))

        fig = go.Figure()
        for key, name in [("A", "Model A"), ("C", "Model C")]:
            est = [results[g][key]["est"] for g in groups]
            fig.add_bar(name=name, x=groups, y=est, error_y=dict(
                type="data", symmetric=False,
                array=[results[g][key]["hi"] - results[g][key]["est"] for g in groups],
                arrayminus=[results[g][key]["est"] - results[g][key]["lo"] for g in groups]))
        fig.add_hline(y=0.5, line_dash="dash", annotation_text="chance (0.5)")
        fig.update_layout(title="Test-set ROC-AUC with 95% bootstrap CI", yaxis_title="ROC-AUC",
                          yaxis_range=[0, 1], barmode="group")
        st.plotly_chart(fig, width="stretch")

        excl = [g for g in ["Men", "Women"] if results[g]["gain"]["lo"] > 0]
        st.markdown("**Does the gain differ by sex?** "
                    + ("The 95% interval for the gain excludes zero in "
                       + " and ".join(excl) + " only. " if len(excl) == 1 else
                       "The 95% interval for the gain excludes zero in both groups. "
                       if len(excl) == 2 else
                       "The 95% interval for the gain includes zero in both groups. ")
                    + "Intervals are wide because the test set holds few events, especially "
                      "in women, and overlapping intervals are not a formal test of a sex "
                      "difference. The interaction test is reported in the project notebook.")

    st.subheader("Limitations")
    st.markdown(f"""
- **One baseline exam.** Markers were measured once, and the outcome covers 24 years of follow-up without time-to-event modelling.
- **Complete cases only.** The cohort keeps {len(cohort):,} of {n_before:,} eligible participants; missingness (notably glucose) may not be random.
- **Few events in women.** Sex-specific estimates are imprecise, as the wide intervals show.
- **Total cholesterol only.** HDL and LDL were measured in Period 3 only, so the lipid profile is incomplete.
- **Association, not causation.** The models predict; they do not show that changing a marker changes risk.
- **A 1950s cohort.** Treatment, smoking patterns and risk profiles have changed since.
""")

# ---------------------------------------------------------------- about
with tab_about:
    st.markdown("#### Research question")
    st.write("How much do blood pressure, cholesterol, glucose and BMI improve the prediction "
             "of MI or fatal CHD beyond cigarettes per day, and does this differ by sex?")

    st.markdown("#### Cohort")
    st.write(f"Framingham baseline exam (Period 1), no prevalent CHD, complete for all model C "
             f"variables (N = {len(cohort):,}; event rate {100 * cohort['MI_FCHD'].mean():.1f}%).")

    st.markdown("#### Models")
    st.write("Tuned logistic regression pipelines (feature engineering, scaling, classifier). "
             "Screening cut-offs were chosen on out-of-fold training predictions, and all "
             "performance figures come from a held-out test set.")

    st.markdown("#### Data source and licence")
    st.write("Framingham Heart Study teaching dataset (NHLBI, No. N01-HC-25195), provided with "
             "permission from the National Heart, Lung, and Blood Institute for teaching "
             "purposes. The data are used here for coursework only and should be treated with care.")

    st.markdown("#### Team and course")
    st.write(f"Built for {COURSE}.")
    for name, role in TEAM:
        st.write(f"- **{name}**: {role}")
    st.markdown(f"Code: [{GITHUB_URL}]({GITHUB_URL})")

    st.markdown("#### Disclaimer")
    st.warning(DISCLAIMER)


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
