"""
STEP 7 - Predict cooling energy for ONE hour from values you type in.

Run:  python src/predict.py
Press Enter to accept the default shown in [brackets].
Each prediction is appended to results/my_predictions.csv.
"""

import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import cooling_ratio  # noqa: E402
from src.evaluate import load_models  # noqa: E402


def ask(prompt, default, cast=float):
    raw = input(f"{prompt} [{default}]: ").strip().lstrip("﻿")
    return cast(raw) if raw else cast(default)


def run():
    data = pd.read_csv(config.DATA_PROCESSED / "training_dataset.csv")
    sites = list(config.LOCATIONS)
    print("Locations:", ", ".join(sites))
    typed = input("Location [Kathmandu]: ").strip().lstrip("﻿") or "Kathmandu"
    location = next((s for s in sites if s.lower() == typed.lower()), None)
    if location is None:
        raise SystemExit(f"Unknown location '{typed}'. Choose one of: {', '.join(sites)}")
    typical = data[data["location"] == location].median(numeric_only=True)

    v = {"temperature_c": ask("Outdoor temperature (C)", 18),
         "humidity_pct": ask("Humidity (%)", round(typical["humidity_pct"])),
         "pressure_hpa": ask("Pressure (hPa)", round(typical["pressure_hpa"])),
         "wind_speed_ms": ask("Wind speed", round(typical["wind_speed_ms"], 1)),
         "it_load_kw": ask("IT load (kW)", 1000),
         "hour": ask("Hour of day (0-23)", 12, int),
         "month": ask("Month (1-12)", 12, int),
         "altitude_m": config.LOCATIONS[location]["altitude_m"]}

    feature_cols = joblib.load(config.MODELS / "feature_cols.pkl")
    scaler = joblib.load(config.MODELS / "scaler.pkl")
    row = {c: 0.0 for c in feature_cols}
    row.update(v)
    row[f"loc_{location}"] = 1.0
    X = pd.DataFrame(scaler.transform(pd.DataFrame([row], columns=feature_cols)), columns=feature_cols)

    it, t = v["it_load_kw"], v["temperature_c"]
    print(f"\nPredicted cooling energy for 1 hour ({location}, {t} C, {it:,.0f} kW IT):")
    record = {"time_run": datetime.now().strftime("%Y-%m-%d %H:%M"), "location": location, **v}
    for name, model in load_models().items():
        pred = float(model.predict(X)[0])
        record[f"{name} (kWh)"] = round(pred, 1)
        print(f"  {name:18s} {pred:10,.1f} kWh   (PUE about {1 + pred / it:.2f})")
    ratio = float(cooling_ratio(t))
    mode = "free cooling, compressor off" if t <= config.FREE_COOLING_MAX_C else "compressor cooling"
    record["Thesis formula (kWh)"] = round(it * ratio, 1)
    print(f"  {'Thesis formula':18s} {it * ratio:10,.1f} kWh   (PUE {1 + ratio:.2f}, {mode})")

    log = config.RESULTS / "my_predictions.csv"
    pd.DataFrame([record]).to_csv(log, mode="a", header=not log.exists(), index=False)
    print(f"\nSaved to results/{log.name}")


if __name__ == "__main__":
    run()
