import joblib
import streamlit as st

from features import DAYS, make_features

st.set_page_config(page_title="Garment Team Productivity", page_icon="🧵")


@st.cache_resource
def load_bundle():
    # saved once from our final notebook: Decision Tree + scaler + column order
    return joblib.load("model.joblib")


bundle = load_bundle()

st.title("Garment Team Productivity Predictor")
st.write(
    "Predicts the actual productivity of one garment-factory team on one working day "
    "(0 = nothing done, 1 = 100% of the standard output). "
    "Model: Decision Tree trained on the UCI *Productivity Prediction of Garment Employees* dataset (Team 43)."
)

st.subheader("Team and day")
c1, c2 = st.columns(2)
department = c1.selectbox("Department", ["sewing", "finishing"])
team = c2.selectbox("Team", list(range(1, 13)))
day = c1.selectbox("Day of the week", DAYS)
quarter = c2.selectbox("Week of the month (quarter)", [1, 2, 3, 4, 5])

st.subheader("Plan and workload")
targeted = st.slider("Targeted productivity (plan)", 0.05, 0.80, 0.80, 0.05)
c3, c4 = st.columns(2)
no_of_workers = c3.number_input("Number of workers", min_value=1, max_value=90, value=56)
smv = c4.number_input("SMV (standard minutes per item)", min_value=2.0, max_value=55.0, value=22.5, step=0.5)
over_time = c3.number_input("Overtime (minutes, whole team)", min_value=0, max_value=26000, value=6000, step=60)
incentive = c4.number_input("Incentive (BDT)", min_value=0, max_value=3600, value=50, step=5)
wip = st.number_input(
    "Work in progress (unfinished items)", min_value=0, max_value=25000, value=1000, step=50,
    disabled=(department == "finishing"),
    help="Finishing has no work in progress, so it is set to 0 for finishing.",
)
c5, c6, c7 = st.columns(3)
no_of_style_change = c5.selectbox("Style changes", [0, 1, 2])
idle_time = c6.number_input("Idle time (min)", min_value=0, max_value=300, value=0)
idle_men = c7.number_input("Idle workers", min_value=0, max_value=45, value=0)

if st.button("Predict", type="primary"):
    raw = {
        "department": department, "team": team, "day": day, "quarter": quarter,
        "targeted_productivity": targeted, "smv": smv, "wip": wip, "over_time": over_time,
        "incentive": incentive, "idle_time": idle_time, "idle_men": idle_men,
        "no_of_style_change": no_of_style_change, "no_of_workers": no_of_workers,
    }
    X = make_features(raw, bundle["columns"], bundle["scale_cols"], bundle["scaler"])
    pred = float(bundle["model"].predict(X)[0])

    st.success(f"Predicted productivity: {pred:.2f}  ({pred * 100:.0f}% of the standard output)")
    gap = pred - targeted
    if gap >= 0:
        st.write(f"This is **above the plan** of {targeted:.2f} by {gap:.2f}.")
    else:
        st.write(f"This is **below the plan** of {targeted:.2f} by {-gap:.2f}. The manager may want to act early.")
    if department == "finishing":
        st.caption("Note: our error analysis showed predictions for finishing are less reliable (RMSE 0.18 vs 0.08 for sewing).")

st.divider()
st.caption("Test-set results of the model: MAE 0.085, RMSE 0.128, R² 0.39 (240 days).")
