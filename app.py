import joblib
import streamlit as st

from features import DAYS, make_features

st.set_page_config(page_title="Garment Team Productivity", page_icon="🧵")


@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")


bundle = load_bundle()

RANGES = {
    "targeted_productivity": (0.07, 0.80),
    "no_of_workers": (2, 89),
    "smv": (2.9, 54.56),
    "over_time": (0, 25920),
    "incentive": (0, 3600),
    "wip": (7, 23122),
    "no_of_style_change": (0, 2),
    "idle_time": (0, 300),
    "idle_men": (0, 45),
}

st.title("Garment Team Productivity Predictor")
st.write(
    "Predicts the actual productivity of one garment-factory team on one working day "
    "(0 = nothing done, 1 = 100% of the standard output). "
    "Model: Decision Tree trained on the UCI *Productivity Prediction of Garment Employees* dataset (Team 43). "
    "The grey hint in each field shows the range seen in the dataset."
)


def hint(key):
    lo, hi = RANGES[key]
    return f"dataset range [{lo}, {hi}]"


def count(container, label, key, lo=0, **kw):
    return container.number_input(label, min_value=lo, value=None, step=1, placeholder=hint(key), **kw)


st.subheader("Team and day")
c1, c2 = st.columns(2)
department = c1.selectbox("Department", ["sewing", "finishing"], index=None, placeholder="sewing / finishing")
team = c2.selectbox("Team", list(range(1, 13)), index=None, placeholder="[1, 12]")
day = c1.selectbox("Day of the week", DAYS, index=None, placeholder="Monday … Sunday (no Friday)")
quarter = c2.selectbox("Week of the month (quarter)", [1, 2, 3, 4, 5], index=None, placeholder="[1, 5]")

st.subheader("Plan and workload")
c3, c4 = st.columns(2)
targeted = c3.number_input(
    "Targeted productivity (plan, 0–1)", min_value=0.0, max_value=1.0, value=None, step=0.05,
    format="%.2f", placeholder=hint("targeted_productivity"),
)
no_of_workers = count(c4, "Number of workers", "no_of_workers", lo=1)
smv = c3.number_input(
    "SMV (standard minutes per item)", min_value=0.0, value=None, step=0.5, format="%.2f",
    placeholder=hint("smv"),
)
over_time = count(c4, "Overtime (minutes, whole team)", "over_time")
incentive = count(c3, "Incentive (BDT)", "incentive")
wip = count(
    c4, "Work in progress (unfinished items)", "wip",
    disabled=(department == "finishing"),
    help="Finishing has no work in progress, so it is set to 0 for finishing.",
)
c5, c6, c7 = st.columns(3)
no_of_style_change = count(c5, "Style changes", "no_of_style_change")
idle_time = count(c6, "Idle time (min)", "idle_time")
idle_men = count(c7, "Idle workers", "idle_men")

if st.button("Predict", type="primary"):
    raw = {
        "department": department, "team": team, "day": day, "quarter": quarter,
        "targeted_productivity": targeted, "smv": smv, "wip": wip, "over_time": over_time,
        "incentive": incentive, "idle_time": idle_time, "idle_men": idle_men,
        "no_of_style_change": no_of_style_change, "no_of_workers": no_of_workers,
    }
    if department == "finishing":
        raw["wip"] = 0
    missing = [k for k, v in raw.items() if v is None]
    if missing:
        st.warning("Please fill in all fields: " + ", ".join(missing))
    else:
        X = make_features(raw, bundle["columns"], bundle["scale_cols"], bundle["scaler"])
        pred = float(bundle["model"].predict(X)[0])

        st.success(f"Predicted productivity: {pred:.2f}  ({pred * 100:.0f}% of the standard output)")
        gap = pred - targeted
        if gap >= 0:
            st.write(f"This is **above the plan** of {targeted:.2f} by {gap:.2f}.")
        else:
            st.write(f"This is **below the plan** of {targeted:.2f} by {-gap:.2f}. The manager may want to act early.")

        outside = [
            f"{k} = {raw[k]} (dataset {lo}–{hi})"
            for k, (lo, hi) in RANGES.items()
            if not (k == "wip" and department == "finishing") and not lo <= raw[k] <= hi
        ]
        if outside:
            st.info(
                "Some values are outside the range seen in training: " + "; ".join(outside) + ". "
                "A decision tree cannot extrapolate, so it treats them like the nearest values it has seen; "
                "the prediction is less reliable."
            )
        if department == "finishing":
            st.caption("Note: our error analysis showed predictions for finishing are less reliable (RMSE 0.18 vs 0.08 for sewing).")

st.divider()
st.caption("Test-set results of the model: MAE 0.085, RMSE 0.128, R² 0.39 (240 days).")
