"""Explainable Phishing Website Scorer — Streamlit app.

Run from the project folder:
    streamlit run app/app.py

The app never opens or visits any website. It only uses the 30 pre-computed
website characteristics that the user selects in the form.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.explain import FEATURE_INFO, GROUPS, top_reasons  # noqa: E402
from src.features import FEATURES  # noqa: E402

st.set_page_config(page_title="Phishing Website Scorer", page_icon="🛡️", layout="wide")

VALUE_NAMES = {-1: "Phishing-like", 0: "Suspicious", 1: "Legitimate-like"}
REDIRECT_NAMES = {0: "Legitimate-like", 1: "Phishing-like"}


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading the model…")
def load_artifacts():
    """Load the model and its settings once. Raises a clear error if anything is missing or mismatched."""
    import shap  # imported here so the page shows the spinner while SHAP loads

    model = joblib.load(ROOT / "models" / "phishing_pipeline.joblib")
    with open(ROOT / "models" / "feature_config.json") as f:
        config = json.load(f)
    with open(ROOT / "models" / "evaluation.json") as f:
        evaluation = json.load(f)
    with open(ROOT / "app" / "examples.json") as f:
        examples = json.load(f)
    importance = pd.read_csv(ROOT / "models" / "shap_global_importance.csv", index_col=0).iloc[:, 0]

    # Schema check: the app must send exactly the features the model was trained on, in the same order
    if config["features"] != FEATURES:
        raise ValueError("The feature list in src/features.py does not match models/feature_config.json.")
    explainer = shap.TreeExplainer(model.named_steps["model"])
    return model, explainer, evaluation, examples, importance


try:
    MODEL, EXPLAINER, EVALUATION, EXAMPLES, IMPORTANCE = load_artifacts()
except Exception as err:  # friendly message instead of a crash
    st.error(
        "The app could not load the model files. Make sure you run it from the project folder "
        "(`streamlit run app/app.py`) and that the `models/` folder is complete.\n\n"
        f"Details: {err}"
    )
    st.stop()

THRESHOLD = float(EVALUATION["decision_threshold"])
METRICS = EVALUATION["test_metrics"]


# ---------------------------------------------------------------- helpers
def allowed_values(feature):
    return list(FEATURE_INFO[feature][2].keys())


def option_text(feature, value):
    names = REDIRECT_NAMES if feature == "redirect" else VALUE_NAMES
    return f"{names[value]} — {FEATURE_INFO[feature][2][value]}"


def widget_key(feature):
    return f"input_{feature}"


def load_example(name):
    for feature, value in EXAMPLES[name]["values"].items():
        st.session_state[widget_key(feature)] = value
    st.session_state["loaded_example"] = name
    st.session_state.pop("result", None)


def clear_form():
    for feature in FEATURES:
        st.session_state[widget_key(feature)] = None
    st.session_state.pop("loaded_example", None)
    st.session_state.pop("result", None)


def validate(values):
    """Return a list of problems; an empty list means the input is valid."""
    problems = []
    missing = [f for f in FEATURES if values.get(f) is None]
    if missing:
        by_group = {}
        for f in missing:
            by_group.setdefault(FEATURE_INFO[f][0], []).append(FEATURE_INFO[f][1])
        listing = "; ".join(f"**{g}:** {', '.join(items)}" for g, items in by_group.items())
        problems.append(f"{len(missing)} of 30 characteristics are not filled in — {listing}.")
    for f in FEATURES:
        v = values.get(f)
        if v is not None and v not in allowed_values(f):
            problems.append(f"'{FEATURE_INFO[f][1]}' has an invalid value ({v}).")
    return problems


def risk_band(score):
    if score >= 70:
        return "High risk", "#c0392b"
    if score >= 30:
        return "Uncertain — check manually", "#d68910"
    return "Low risk", "#1e8449"


def reasons_chart(shap_row, x_row, n=8):
    reasons = top_reasons(shap_row, x_row, FEATURES, n=n)[::-1]
    labels = [("⚠ " if r["counter_intuitive"] else "") + FEATURE_INFO[r["feature"]][1] for r in reasons]
    pushes = [r["shap"] for r in reasons]
    fig, ax = plt.subplots(figsize=(7, 0.45 * n + 0.8))
    ax.barh(labels, pushes, color=["#c0392b" if p > 0 else "#1e8449" for p in pushes])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("push on the score  (red → towards phishing, green → towards legitimate)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("About this tool")
    st.write(
        "Estimates how likely a website is to be **phishing** from 30 pre-computed characteristics, "
        "and explains which ones drove the score."
    )
    st.info("🔒 **Safe by design:** the app never opens or visits any website. It only uses the values you select.")
    st.subheader("Model")
    st.write(f"XGBoost, trained on the UCI Phishing Websites dataset. Decision threshold: **{THRESHOLD:.2f}**.")
    st.write("Results on 1,170 unseen test websites:")
    st.table(pd.DataFrame({
        "Metric": ["Recall (phishing caught)", "Precision", "F1", "ROC-AUC"],
        "Value": [f"{METRICS['recall']:.3f}", f"{METRICS['precision']:.3f}", f"{METRICS['F1']:.3f}", f"{METRICS['ROC-AUC']:.3f}"],
    }).set_index("Metric"))
    with st.expander("Limitations"):
        st.markdown(
            "- It **cannot read a pasted link** — the dataset has no raw URLs, only these 30 characteristics.\n"
            "- Data is from 2012–2015. Today most phishing sites use valid HTTPS, which is the model's weakest case.\n"
            "- A **low score is not a guarantee** of safety: about 4% of phishing test sites were missed.\n"
            "- A few reasons can be **counter-intuitive** (marked ⚠): patterns in the training data, not security rules."
        )
    with st.expander("What matters most to the model"):
        top = IMPORTANCE.head(8)
        st.bar_chart(pd.Series(top.values, index=[FEATURE_INFO[f][1] for f in top.index]), horizontal=True)


# ---------------------------------------------------------------- main page
st.title("🛡️ Explainable Phishing Website Scorer")
st.write(
    "Describe a website with its 30 characteristics, then press **Check website**. "
    "You get a phishing risk score and the reasons behind it."
)

st.write("**Start from an example** or fill the form yourself:")
cols = st.columns(len(EXAMPLES) + 1)
for col, name in zip(cols, EXAMPLES):
    col.button(name, on_click=load_example, args=(name,), width="stretch")
cols[-1].button("Clear form", on_click=clear_form, width="stretch")

if "loaded_example" in st.session_state:
    ex = EXAMPLES[st.session_state["loaded_example"]]
    st.caption(f"Loaded: **{st.session_state['loaded_example']}** — {ex['note']} (True label: {ex['true_label']}.)")

with st.form("website_form"):
    tabs = st.tabs([f"{g} ({sum(1 for v in FEATURE_INFO.values() if v[0] == g)})" for g in GROUPS])
    for tab, group in zip(tabs, GROUPS):
        with tab:
            group_features = [f for f in FEATURES if FEATURE_INFO[f][0] == group]
            left, right = st.columns(2)
            for i, f in enumerate(group_features):
                (left if i % 2 == 0 else right).selectbox(
                    FEATURE_INFO[f][1],
                    options=allowed_values(f),
                    format_func=lambda v, f=f: option_text(f, v),
                    index=None,
                    placeholder="— choose —",
                    key=widget_key(f),
                )
    submitted = st.form_submit_button("Check website", type="primary", width="stretch")

if submitted:
    values = {f: st.session_state.get(widget_key(f)) for f in FEATURES}
    problems = validate(values)
    if problems:
        st.session_state.pop("result", None)
        for p in problems:
            st.error(p)
        st.info("Tip: every tab must be completed. You can also start from an example and change some values.")
    else:
        try:
            x = pd.DataFrame([values])[FEATURES]                 # exact training order
            score = float(MODEL.predict_proba(x)[0, 1])
            x_model = pd.DataFrame(MODEL.named_steps["prep"].transform(x), columns=FEATURES)
            shap_row = EXPLAINER(x_model).values[0]
            st.session_state["result"] = {"score": score, "shap": shap_row, "x": x.iloc[0].values}
        except Exception as err:
            st.session_state.pop("result", None)
            st.error(f"Something went wrong while scoring this website. Please check the inputs and try again. ({err})")

# ---------------------------------------------------------------- result
if "result" in st.session_state:
    res = st.session_state["result"]
    score_100 = res["score"] * 100
    is_phishing = res["score"] >= THRESHOLD
    band, colour = risk_band(score_100)

    st.divider()
    left, right = st.columns([1, 1.3])
    with left:
        st.subheader("Result")
        verdict = "Phishing" if is_phishing else "Legitimate"
        st.markdown(f"<h2 style='color:{colour};margin:0'>{verdict}</h2>", unsafe_allow_html=True)
        st.metric("Phishing risk score", f"{score_100:.0f} / 100")
        st.progress(min(max(res["score"], 0.0), 1.0))
        st.markdown(f"**{band}** · sites scoring **{THRESHOLD * 100:.0f} or more** are classed as phishing.")
        st.caption(
            "This is a **risk score**, not a guaranteed probability. On test data it was well calibrated, "
            "but the data is from 2012–2015."
        )
        if not is_phishing:
            st.warning("A low score is not a guarantee: phishing sites with a valid HTTPS certificate can still score low.")

    with right:
        st.subheader("Why this score?")
        for r in top_reasons(res["shap"], res["x"], FEATURES, n=5):
            icon = ":red[▲]" if r["shap"] > 0 else ":green[▼]"
            st.markdown(f"{icon} {r['text']}")
        st.pyplot(reasons_chart(res["shap"], res["x"]), clear_figure=True)
        if any(r["counter_intuitive"] for r in top_reasons(res["shap"], res["x"], FEATURES, n=8)):
            st.caption("⚠ = the model pushes against this value's usual meaning — a pattern in the 2012–2015 training data, not a security rule.")

    with st.expander("See the 30 values sent to the model"):
        st.dataframe(
            pd.DataFrame({
                "group": [FEATURE_INFO[f][0] for f in FEATURES],
                "characteristic": [FEATURE_INFO[f][1] for f in FEATURES],
                "code": res["x"],
                "meaning": [FEATURE_INFO[f][2][int(v)] for f, v in zip(FEATURES, res["x"])],
            }),
            hide_index=True, width="stretch",
        )
