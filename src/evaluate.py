"""
STEP 5 - Evaluate on the 20% test set the models never saw.
Input : data/processed/X_test.csv, y_test.csv, models/*.pkl
Output: results/model_results.csv, results/feature_importance.csv
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner  # noqa: E402


def load_models():
    return {name: joblib.load(config.MODELS / f) for name, f in config.MODEL_FILES.items()}


def run():
    banner("STEP 5 - Evaluate on unseen test data (R2, MAE, RMSE)")
    X = pd.read_csv(config.DATA_PROCESSED / "X_test.csv")
    y = pd.read_csv(config.DATA_PROCESSED / "y_test.csv").squeeze()
    models = load_models()
    rows = []
    for name, model in models.items():
        p = model.predict(X)
        rows.append({"Model": name, "R2": round(r2_score(y, p), 4),
                     "MAE (kWh)": round(mean_absolute_error(y, p), 3),
                     "RMSE (kWh)": round(root_mean_squared_error(y, p), 3)})
    res = pd.DataFrame(rows).sort_values("R2", ascending=False)
    res.to_csv(config.RESULTS / "model_results.csv", index=False)
    print(res.to_string(index=False))

    imp = pd.DataFrame({"feature": X.columns, "importance": models["XGBoost"].feature_importances_})
    imp = imp.sort_values("importance", ascending=False)
    imp["importance_pct"] = (imp["importance"] * 100).round(2)
    imp.to_csv(config.RESULTS / "feature_importance.csv", index=False)
    top = imp.head(2)
    print(f"\n  Top features (XGBoost): " + ", ".join(f"{f} {v:.1f}%" for f, v in zip(top['feature'], top['importance_pct'])))


if __name__ == "__main__":
    run()
