"""Turns the raw inputs of one working day into the 30 features our model was trained on."""
import pandas as pd

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Saturday", "Sunday"]


def make_features(raw, columns, scale_cols, scaler):
    """raw: dict with the original columns of the dataset for one day."""
    row = {
        "targeted_productivity": raw["targeted_productivity"],
        "smv": raw["smv"],
        # finishing has no work in progress, the same as in our Week 2 preprocessing
        "wip": raw["wip"] if raw["department"] == "sewing" else 0,
        "over_time": raw["over_time"],
        "incentive": raw["incentive"],
        "idle_time": raw["idle_time"],
        "idle_men": raw["idle_men"],
        "no_of_style_change": raw["no_of_style_change"],
        "no_of_workers": raw["no_of_workers"],
    }
    # the three engineered features from Week 2
    row["overtime_per_worker"] = raw["over_time"] / raw["no_of_workers"]
    row["incentive_overtime_ratio"] = raw["incentive"] / (raw["over_time"] + 1)
    row["high_incentive"] = int(raw["incentive"] >= 85)
    # ordinal quarter and one-hot columns (the dropped first category stays all zeros)
    row["quarter_num"] = int(raw["quarter"])
    row["department_sewing"] = int(raw["department"] == "sewing")
    for d in DAYS:
        row[f"day_{d}"] = int(raw["day"] == d)
    for t in range(1, 13):
        row[f"team_{t}"] = int(int(raw["team"]) == t)

    X = pd.DataFrame([row]).reindex(columns=columns, fill_value=0)
    X[scale_cols] = scaler.transform(X[scale_cols])
    return X
