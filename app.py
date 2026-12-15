import warnings
from collections import UserList
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as ct
import streamlit as st

st.set_page_config(page_title="AutiCare | Adult ASD Screening", page_icon="🧩", layout="centered")

# Lets a model saved with scikit-learn 1.6.1 load on 1.7.x
if not hasattr(ct, "_RemainderColsList"):
    class _RemainderColsList(UserList):
        pass
    _RemainderColsList.__module__ = ct.__name__
    _RemainderColsList.__qualname__ = "_RemainderColsList"
    ct._RemainderColsList = _RemainderColsList

BASE = Path(__file__).parent
NAVY, TEAL, CORAL, GREY = "#16324F", "#2A9D8F", "#E76F51", "#6B7280"
COLORS = alt.Scale(domain=["Non-ASD", "ASD"], range=[TEAL, CORAL])
A_COLS = [f"A{i}_Score" for i in range(1, 11)]
STEPS = ["Overview", "Personal info", "Questionnaire", "Result"]

QUESTIONS = [
    "I often notice small sounds when others do not.",
    "I usually concentrate more on the whole picture, rather than the small details.",
    "I find it easy to do more than one thing at once.",
    "If there is an interruption, I can switch back to what I was doing very quickly.",
    "I find it easy to 'read between the lines' when someone is talking to me.",
    "I know how to tell if someone listening to me is getting bored.",
    "When I'm reading a story, I find it difficult to work out the characters' intentions.",
    "I like to collect information about categories of things (e.g. types of cars, birds, trains, plants).",
    "I find it easy to work out what someone is thinking or feeling just by looking at their face.",
    "I find it difficult to work out people's intentions.",
]
OPTIONS = ["Definitely agree", "Slightly agree", "Slightly disagree", "Definitely disagree"]
AGREE_SCORES = {1, 7, 8, 10}  # official AQ-10 key: these items score 1 when the answer is "agree"; the rest score 1 on "disagree"

st.markdown(
    f"""
<style>
.block-container {{max-width: 1000px; padding-top: 2rem;}}
#MainMenu, footer {{visibility: hidden;}}
.brand {{display:flex; align-items:center; gap:.6rem; margin-bottom:.2rem;}}
.brand h1 {{font-size:1.7rem; margin:0; padding:0; color:{NAVY};}}
.brand span {{font-size:1.8rem;}}
.sub {{color:{GREY}; margin-bottom:1.2rem;}}
.stepper {{display:flex; gap:.5rem; margin:.5rem 0 1.5rem;}}
.step {{flex:1; padding:.55rem .4rem; border-radius:10px; text-align:center; font-size:.85rem;
        background:#EEF2F6; color:{GREY}; font-weight:500;}}
.step.on {{background:{NAVY}; color:#fff;}}
.step.done {{background:#D8EFEC; color:#1B6F65;}}
.kpi {{background:#fff; border:1px solid #E5E7EB; border-radius:12px; padding:1rem 1.1rem;
       box-shadow:0 1px 2px rgba(16,24,40,.05);}}
.kpi .l {{color:{GREY}; font-size:.78rem; text-transform:uppercase; letter-spacing:.05em;}}
.kpi .v {{color:{NAVY}; font-size:1.8rem; font-weight:700; line-height:1.2;}}
.kpi .s {{color:{GREY}; font-size:.8rem;}}
.verdict {{border-radius:14px; padding:1.3rem 1.5rem; margin-bottom:1rem; color:#fff;}}
.verdict.pos {{background:linear-gradient(135deg,#C8472B,{CORAL});}}
.verdict.neg {{background:linear-gradient(135deg,#1B6F65,{TEAL});}}
.verdict h2 {{margin:0; color:#fff; font-size:1.5rem; padding:0;}}
.verdict p {{margin:.3rem 0 0; opacity:.95;}}
button[kind="primary"] {{background:{NAVY}; border-color:{NAVY};}}
button[kind="primary"]:hover {{background:#0F2338; border-color:#0F2338;}}
.note {{color:{GREY}; font-size:.8rem;}}
.sec {{color:{NAVY}; font-weight:600; margin:1.2rem 0 .3rem; font-size:1.05rem;}}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- loaders ----------
@st.cache_resource
def load_model():
    warnings.filterwarnings("ignore", message="Trying to unpickle")
    return joblib.load(BASE / "auticare_final_model2.joblib")


def clean_dataset(raw):
    df = raw.copy()
    df.columns = [c.strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}
    target = next((low[k] for k in ("class/asd", "class", "asd", "target") if k in low), None)
    if target is None:
        return None
    df["Diagnosis"] = (
        df[target].astype(str).str.strip().str.upper().map({"YES": "ASD", "1": "ASD", "NO": "Non-ASD", "0": "Non-ASD"})
    )
    df = df.dropna(subset=["Diagnosis"])
    if "gender" in df:
        df["Gender"] = df["gender"].astype(str).str.lower().map({"m": "Male", "f": "Female"})
    if "jaundice" in df:
        df["Jaundice"] = df["jaundice"].astype(str).str.lower().map({"yes": "Yes", "no": "No"})
    fam = next((c for c in df.columns if c.lower() in ("austim", "autism")), None)
    if fam:
        df["Family history"] = df[fam].astype(str).str.lower().map({"yes": "Yes", "no": "No"})
    ctry = next((c for c in df.columns if c.lower() in ("contry_of_res", "country_of_res")), None)
    if ctry:
        df["Country"] = df[ctry]
    if all(c in df for c in A_COLS):
        df["AQ-10 score"] = df[A_COLS].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    if "age" in df:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
    return df


@st.cache_data
def read_csv_path(path):
    return clean_dataset(pd.read_csv(path))


def find_dataset():
    for p in [BASE / "data.csv", *sorted(BASE.glob("*.csv"))]:
        if p.name.lower().startswith(("contoh", "sample", "hasil", "result")):
            continue
        if p.exists():
            d = read_csv_path(p)
            if d is not None:
                return d
    return None


model = load_model()


def complete_features(df):
    df = df.copy()
    df["aq10_total_score"] = df[A_COLS].sum(axis=1)
    if "result" not in df:
        df["result"] = df["aq10_total_score"]
    if "age_group" not in df:
        df["age_group"] = pd.cut(df["age"], [0, 11, 17, 59, 200],
                                 labels=["Child", "Adolescent", "Adult", "Senior"]).astype(object)
    return df[list(model.feature_names_in_)]


# ---------- state / navigation ----------
st.session_state.setdefault("step", 0)
st.session_state.setdefault("profile", {})
st.session_state.setdefault("answers", [None] * 10)


def go(n):
    st.session_state.step = n


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def style(chart, h=280):
    return (chart.properties(height=h)
            .configure_axis(labelColor=GREY, titleColor=GREY, grid=True, gridColor="#EEF0F3", domain=False)
            .configure_view(strokeWidth=0)
            .configure_legend(orient="bottom", title=None, labelColor=GREY))


st.markdown('<div class="brand"><span>🧩</span><h1>AutiCare</h1></div>'
            '<div class="sub">Adult Autism Spectrum Disorder (ASD) screening based on the AQ-10 questionnaire</div>',
            unsafe_allow_html=True)
cur = st.session_state.step
st.markdown('<div class="stepper">' + "".join(
    f'<div class="step {"on" if i == cur else "done" if i < cur else ""}">{i + 1}. {s}</div>'
    for i, s in enumerate(STEPS)) + "</div>", unsafe_allow_html=True)

# ================= STEP 0: OVERVIEW =================
if cur == 0:
    df = find_dataset()
    if df is None:
        st.info("Dataset not found in the app folder. Upload the training CSV to see the overview "
                "(or add it to the repository as `data.csv`).")
        up = st.file_uploader("Upload dataset (CSV)", type="csv")
        if up:
            df = clean_dataset(pd.read_csv(up))
            if df is None:
                st.error("Could not find the diagnosis column (Class/ASD).")
    if df is not None:
        st.subheader("Dataset overview")
        n, asd = len(df), int((df.Diagnosis == "ASD").sum())
        c = st.columns(4)
        kpi(c[0], "Total records", f"{n:,}")
        kpi(c[1], "ASD cases", f"{asd:,}", f"{asd / n:.1%} of records")
        kpi(c[2], "Non-ASD cases", f"{n - asd:,}", f"{(n - asd) / n:.1%} of records")
        if "age" in df:
            kpi(c[3], "Median age", f"{df.age.median():.0f}", "years")

        l, r = st.columns(2)
        with l:
            st.markdown('<div class="sec">Class distribution</div>', unsafe_allow_html=True)
            d = df.Diagnosis.value_counts().rename_axis("Diagnosis").reset_index(name="n")
            st.altair_chart(style(alt.Chart(d).mark_arc(innerRadius=70).encode(
                theta="n:Q", color=alt.Color("Diagnosis:N", scale=COLORS),
                tooltip=["Diagnosis", "n"])), width="stretch")
        with r:
            if "Gender" in df:
                st.markdown('<div class="sec">Gender vs diagnosis</div>', unsafe_allow_html=True)
                d = df.dropna(subset=["Gender"]).groupby(["Gender", "Diagnosis"]).size().reset_index(name="n")
                st.altair_chart(style(alt.Chart(d).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                    x=alt.X("Gender:N", axis=alt.Axis(labelAngle=0, title=None)),
                    y=alt.Y("n:Q", title="Records"), xOffset="Diagnosis:N",
                    color=alt.Color("Diagnosis:N", scale=COLORS), tooltip=["Gender", "Diagnosis", "n"])),
                    width="stretch")

        if "AQ-10 score" in df:
            st.markdown('<div class="sec">ASD rate by AQ-10 score</div>', unsafe_allow_html=True)
            d = df.groupby("AQ-10 score").Diagnosis.apply(lambda s: (s == "ASD").mean()).reset_index(name="rate")
            st.altair_chart(style(alt.Chart(d).mark_bar(color=NAVY, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("AQ-10 score:O", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("rate:Q", axis=alt.Axis(format="%"), title="Share diagnosed ASD"),
                tooltip=["AQ-10 score", alt.Tooltip("rate:Q", format=".1%")]), 240), width="stretch")

        l, r = st.columns(2)
        if "age" in df:
            with l:
                st.markdown('<div class="sec">Age distribution</div>', unsafe_allow_html=True)
                st.altair_chart(style(alt.Chart(df.dropna(subset=["age"])).mark_bar(opacity=.85).encode(
                    x=alt.X("age:Q", bin=alt.Bin(maxbins=15), title="Age"), y=alt.Y("count()", title="Records"),
                    color=alt.Color("Diagnosis:N", scale=COLORS)), 250), width="stretch")
        for col, name in (("Jaundice", "Jaundice at birth"), ("Family history", "Family history of autism")):
            if col in df and r is not None:
                with r:
                    st.markdown(f'<div class="sec">ASD rate by {name.lower()}</div>', unsafe_allow_html=True)
                    d = df.dropna(subset=[col]).groupby(col).Diagnosis.apply(lambda s: (s == "ASD").mean()).reset_index(name="rate")
                    st.altair_chart(style(alt.Chart(d).mark_bar(color=CORAL, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                        x=alt.X(f"{col}:N", axis=alt.Axis(labelAngle=0, title=name)),
                        y=alt.Y("rate:Q", axis=alt.Axis(format="%"), title="ASD rate"),
                        tooltip=[col, alt.Tooltip("rate:Q", format=".1%")]), 250), width="stretch")
                r = None

        if "Country" in df:
            st.markdown('<div class="sec">Top 10 countries by ASD cases</div>', unsafe_allow_html=True)
            d = df[df.Diagnosis == "ASD"].Country.value_counts().head(10).rename_axis("Country").reset_index(name="n")
            st.altair_chart(style(alt.Chart(d).mark_bar(color=NAVY, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                y=alt.Y("Country:N", sort="-x", title=None), x=alt.X("n:Q", title="ASD cases"),
                tooltip=["Country", "n"]), 300), width="stretch")

    st.write("")
    st.button("Start screening  →", type="primary", on_click=go, args=(1,), width="stretch")

# ================= STEP 1: PERSONAL INFO =================
elif cur == 1:
    st.subheader("Personal information")
    p = st.session_state.profile
    with st.form("form_profile"):
        a, b = st.columns(2)
        age = a.number_input("Age", 18, 100, p.get("age", 20))
        gender = b.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(p.get("gender", "Female")))
        jaundice = a.selectbox("Had jaundice at birth?", ["No", "Yes"], index=["No", "Yes"].index(p.get("jaundice", "No")))
        used = b.selectbox("Taken an ASD screening before?", ["No", "Yes"], index=["No", "Yes"].index(p.get("used", "No")))
        rel = st.selectbox("Who is completing this form?", ["Self", "Others"], index=["Self", "Others"].index(p.get("rel", "Self")))
        c1, c2 = st.columns(2)
        back = c1.form_submit_button("←  Back", width="stretch")
        nxt = c2.form_submit_button("Next  →", type="primary", width="stretch")
    if back or nxt:
        st.session_state.profile = dict(age=age, gender=gender, jaundice=jaundice, used=used, rel=rel)
        go(0 if back else 2)
        st.rerun()

# ================= STEP 2: QUESTIONNAIRE =================
elif cur == 2:
    st.subheader("AQ-10 questionnaire")
    st.caption("Choose the option that best describes you for each statement.")
    saved = st.session_state.answers
    with st.form("form_quiz"):
        picks = [st.radio(f"**{i}.** {q}", OPTIONS, index=OPTIONS.index(saved[i - 1]) if saved[i - 1] else None,
                          horizontal=True, key=f"q{i}") for i, q in enumerate(QUESTIONS, 1)]
        c1, c2 = st.columns(2)
        back = c1.form_submit_button("←  Back", width="stretch")
        nxt = c2.form_submit_button("See result  →", type="primary", width="stretch")
    if back or nxt:
        st.session_state.answers = picks
        if nxt and None in picks:
            st.warning("Please answer all 10 questions.")
        else:
            go(1 if back else 3)
            st.rerun()

# ================= STEP 3: RESULT =================
else:
    p, ans = st.session_state.profile, st.session_state.answers
    if not p or None in ans:
        st.warning("Please complete the previous steps first.")
        st.button("Go to start", on_click=go, args=(0,))
        st.stop()
    points = [int(a.endswith("disagree") != (i in AGREE_SCORES)) for i, a in enumerate(ans, 1)]
    row = dict(zip(A_COLS, points))
    row.update(age=p["age"], gender="f" if p["gender"] == "Female" else "m", jaundice=p["jaundice"].lower(),
               used_app_before=p["used"].lower(), relation=p["rel"])
    X = complete_features(pd.DataFrame([row]))
    prob = float(model.predict_proba(X)[0, 1])
    positive = int(model.predict(X)[0]) == 1
    score = sum(points)

    if positive:
        st.markdown('<div class="verdict pos"><h2>Indicative of ASD</h2><p>The model classifies this profile as '
                    'positive. We recommend a consultation with a psychologist or psychiatrist.</p></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="verdict neg"><h2>Not indicative of ASD</h2><p>The model classifies this profile '
                    'as negative.</p></div>', unsafe_allow_html=True)
    c = st.columns(3)
    kpi(c[0], "AQ-10 score", f"{score} / 10", "6 or more suggests a referral")
    kpi(c[1], "Model probability", f"{prob:.0%}", "probability of ASD")
    kpi(c[2], "Prediction", "Positive" if positive else "Negative")
    if score >= 6 and not positive:
        st.info("Your AQ-10 score is 6 or higher. By the standard AQ-10 guideline, a professional assessment is still advisable.")

    l, r = st.columns(2)
    with l:
        st.markdown('<div class="sec">Your answers (1 = scored point)</div>', unsafe_allow_html=True)
        d = pd.DataFrame({"Question": [f"Q{i}" for i in range(1, 11)], "Point": points})
        st.altair_chart(style(alt.Chart(d).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Question:N", sort=None, axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("Point:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(values=[0, 1])),
            color=alt.condition("datum.Point == 1", alt.value(CORAL), alt.value("#CBD5E1")),
            tooltip=["Question", "Point"]), 250), width="stretch")
    with r:
        df = find_dataset()
        if df is not None and "AQ-10 score" in df:
            st.markdown('<div class="sec">Your score vs the dataset</div>', unsafe_allow_html=True)
            d = df.groupby(["AQ-10 score", "Diagnosis"]).size().reset_index(name="n")
            base = alt.Chart(d).mark_bar(opacity=.85).encode(
                x=alt.X("AQ-10 score:O", axis=alt.Axis(labelAngle=0)), y=alt.Y("n:Q", title="Records"),
                color=alt.Color("Diagnosis:N", scale=COLORS))
            you = alt.Chart(pd.DataFrame({"s": [score]})).mark_rule(color=NAVY, strokeWidth=3, strokeDash=[5, 4]).encode(x=alt.X("s:O", title="AQ-10 score"))
            st.altair_chart(style(base + you, 250), width="stretch")
            st.caption("Dashed line = your score")

    st.markdown('<div class="sec">What drives the model</div>', unsafe_allow_html=True)
    names = model.named_steps["preprocessor"].get_feature_names_out()
    imp = pd.DataFrame({"Feature": [n.split("__")[1] for n in names],
                        "Importance": model.named_steps["model"].feature_importances_}).nlargest(8, "Importance")
    st.altair_chart(style(alt.Chart(imp).mark_bar(color=NAVY, cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y=alt.Y("Feature:N", sort="-x", title=None), x=alt.X("Importance:Q", title="Random Forest feature importance"),
        tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")]), 280), width="stretch")

    with st.expander("Batch prediction (upload CSV)"):
        st.write("Required columns: A1_Score…A10_Score (0/1), age, gender (f/m), jaundice (yes/no), "
                 "used_app_before (yes/no), relation (Self/Others).")
        f = st.file_uploader("Upload CSV", type="csv", key="batch")
        if f:
            b = pd.read_csv(f)
            need = A_COLS + ["age", "gender", "jaundice", "used_app_before", "relation"]
            miss = [k for k in need if k not in b]
            if miss:
                st.error("Missing columns: " + ", ".join(miss))
            else:
                Xb = complete_features(b)
                b["Prediction"] = np.where(model.predict(Xb) == 1, "ASD", "Non-ASD")
                b["Probability"] = model.predict_proba(Xb)[:, 1].round(3)
                st.dataframe(b, width="stretch")
                st.download_button("Download results", b.to_csv(index=False), "results.csv", "text/csv")

    st.write("")
    c1, c2 = st.columns(2)
    c1.button("←  Edit answers", on_click=go, args=(2,), width="stretch")
    c2.button("Start over", on_click=go, args=(0,), type="primary", width="stretch")
    st.markdown('<p class="note">This tool is a screening aid based on the AQ-10 and a machine-learning model. '
                'It is not a medical diagnosis.</p>', unsafe_allow_html=True)
