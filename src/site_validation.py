"""
STEP 8 - Site validation against WorldLink DataWorld (Kathmandu, 3.5 MW).
Predicts every 2024 hour for a constant 3.5 MW IT load at each site and
computes annual PUE = 1 + total cooling / total IT energy.
Output: results/annual_pue_by_site.csv, kathmandu_monthly_pue.csv, dataworld_comparison.csv
"""

import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner, build_features, cooling_ratio  # noqa: E402
from src.evaluate import load_models  # noqa: E402


def annual_pue(group, cols, it_kw):
    it_energy = it_kw * len(group)
    out = {c: round(float(1 + group[c].sum() / it_energy), 3) for c in cols}   # float(): XGBoost returns float32
    out["free_cooling_hours_pct"] = round(100 * (group["temperature_c"] <= config.FREE_COOLING_MAX_C).mean(), 1)
    out["mean_temperature_c"] = round(group["temperature_c"].mean(), 1)
    return pd.Series(out)


def predict_year(it_kw):
    """Every 2024 hour at every site, at a constant IT load: model + formula predictions."""
    weather = pd.read_csv(config.DATA_PROCESSED / "training_dataset.csv")
    feature_cols = joblib.load(config.MODELS / "feature_cols.pkl")
    scaler = joblib.load(config.MODELS / "scaler.pkl")
    X = pd.DataFrame(scaler.transform(build_features(weather, feature_cols, it_kw)), columns=feature_cols)
    for name, model in load_models().items():
        weather[name] = model.predict(X)
    weather["Thesis formula"] = it_kw * cooling_ratio(weather["temperature_c"])
    weather["month"] = pd.to_datetime(weather["datetime"]).dt.month
    return weather, list(config.MODEL_FILES) + ["Thesis formula"]


def run():
    banner("STEP 8 - Site validation vs WorldLink DataWorld (3.5 MW, all 2024 hours)")
    it_kw = config.DATAWORLD_IT_KW
    df, cols = predict_year(it_kw)
    by_site = df.groupby("location").apply(annual_pue, cols, it_kw, include_groups=False).sort_values("Random Forest")
    by_site.to_csv(config.RESULTS / "annual_pue_by_site.csv")
    print(by_site[["Random Forest", "XGBoost", "Thesis formula", "free_cooling_hours_pct"]].to_string())

    ktm = df[df["location"] == "Kathmandu"]
    ktm.groupby("month").apply(annual_pue, cols, it_kw, include_groups=False).to_csv(
        config.RESULTS / "kathmandu_monthly_pue.csv")

    lo, hi = config.DATAWORLD_PUE_RANGE
    k = by_site.loc["Kathmandu"]
    comp = pd.DataFrame([{"Source": c, "Kathmandu annual PUE": k[c], "DataWorld PUE": f"{lo} to {hi}",
                          "Model lower by (%)": f"{100 * (lo - k[c]) / lo:.1f} to {100 * (hi - k[c]) / hi:.1f}"}
                         for c in cols])
    comp.to_csv(config.RESULTS / "dataworld_comparison.csv", index=False)
    print(f"\n  Kathmandu annual PUE (Random Forest): {k['Random Forest']:.3f}  vs  DataWorld {lo}-{hi}")


if __name__ == "__main__":
    run()
