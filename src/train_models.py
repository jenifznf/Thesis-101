"""
STEP 4 - Train the 3 models on the same training data.
  Linear Regression (baseline) | Random Forest | XGBoost
  Tree-model settings come from config.py (chosen by hyperparameter tuning, Step 11).
Input : data/processed/X_train.csv, y_train.csv
Output: models/model_linear_regression.pkl, model_random_forest.pkl, model_xgboost.pkl
"""

import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner  # noqa: E402


def make_models():
    """The final models (tuned settings from config.py)."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(**config.RF_PARAMS, random_state=config.SEED, n_jobs=-1),
        "XGBoost": XGBRegressor(**config.XGB_PARAMS, random_state=config.SEED, n_jobs=-1),
    }


def make_baseline_models():
    """The untuned starting point (200 trees, library defaults), used only in Step 11."""
    return {
        "Random Forest": RandomForestRegressor(n_estimators=config.BASELINE_N_ESTIMATORS, random_state=config.SEED, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=config.BASELINE_N_ESTIMATORS, random_state=config.SEED, n_jobs=-1),
    }


def run():
    banner("STEP 4 - Train models (Linear Regression, Random Forest, XGBoost)")
    X = pd.read_csv(config.DATA_PROCESSED / "X_train.csv")
    y = pd.read_csv(config.DATA_PROCESSED / "y_train.csv").squeeze()
    for name, model in make_models().items():
        start = time.time()
        model.fit(X, y)                                            # the learning step
        # compress=3 keeps the large Random Forest file smaller on disk (same model)
        joblib.dump(model, config.MODELS / config.MODEL_FILES[name], compress=3)
        print(f"  {name:18s} trained in {time.time() - start:5.1f} s -> models/{config.MODEL_FILES[name]}")


if __name__ == "__main__":
    run()
