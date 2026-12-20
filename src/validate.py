"""
STEP 6 - Validation: 5-fold cross-validation, overfitting check (train vs test),
noise ceiling (best possible R2), and test R2 per location.
Output: results/validation_results.csv, cross_validation_folds.csv,
        noise_ceiling.csv, per_location_r2.csv
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner, cooling_ratio  # noqa: E402
from src.evaluate import load_models  # noqa: E402


def run():
    banner("STEP 6 - Validate (5-fold CV, overfitting, noise ceiling, per site)")
    P = config.DATA_PROCESSED
    X_train, X_test = pd.read_csv(P / "X_train.csv"), pd.read_csv(P / "X_test.csv")
    y_train, y_test = pd.read_csv(P / "y_train.csv").squeeze(), pd.read_csv(P / "y_test.csv").squeeze()
    models = load_models()

    kf = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    rows, folds = [], {}
    for name, model in models.items():
        cv = cross_val_score(clone(model), X_train, y_train, cv=kf, scoring="r2")
        folds[name] = cv.round(4)
        r2_tr, r2_te = r2_score(y_train, model.predict(X_train)), r2_score(y_test, model.predict(X_test))
        rows.append({"Model": name, "CV R2 mean": round(cv.mean(), 4), "CV R2 std": round(cv.std(), 4),
                     "Train R2": round(r2_tr, 4), "Test R2": round(r2_te, 4),
                     "Gap (train - test)": round(r2_tr - r2_te, 4)})
    pd.DataFrame(folds, index=[f"fold_{i}" for i in range(1, config.CV_FOLDS + 1)]).to_csv(
        config.RESULTS / "cross_validation_folds.csv")
    val = pd.DataFrame(rows)
    val.to_csv(config.RESULTS / "validation_results.csv", index=False)
    print(val.to_string(index=False))

    data = pd.read_csv(P / "training_dataset.csv").dropna()
    clean = data["it_load_kw"] * cooling_ratio(data["temperature_c"])
    _, clean_test = train_test_split(clean, test_size=config.TEST_SIZE, random_state=config.SEED)
    ceiling = r2_score(y_test, clean_test.values)
    pd.DataFrame([{"noise_ceiling_R2": round(ceiling, 4)}]).to_csv(config.RESULTS / "noise_ceiling.csv", index=False)
    print(f"\n  Noise ceiling (best possible test R2): {ceiling:.4f}")

    feature_cols = joblib.load(config.MODELS / "feature_cols.pkl")
    loc_cols = [c for c in feature_cols if c.startswith("loc_")]
    site = X_test[loc_cols].idxmax(axis=1).str.replace("loc_", "")
    per = {s: {n: round(r2_score(y_test[(site == s).values], m.predict(X_test[(site == s).values])), 4)
               for n, m in models.items()} for s in sorted(site.unique())}
    per_df = pd.DataFrame(per).T
    per_df.to_csv(config.RESULTS / "per_location_r2.csv")
    print("\n  Test R2 per location:\n" + per_df.to_string())


if __name__ == "__main__":
    run()
