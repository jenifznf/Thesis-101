"""
STEP 11 - Hyperparameter tuning (Random Forest and XGBoost).

Randomised search over each model's main settings, every candidate scored with
5-fold cross-validation on the TRAINING data only. The best candidate is then
compared with the untuned baseline (200 trees, library defaults) on the unseen
20% test set. The chosen settings are stored in config.py (RF_PARAMS, XGB_PARAMS)
and used by Step 4 for the final models.

Run:  python src/tune_models.py        (or: python run_pipeline.py --tune)
Output: results/tuning_summary.csv      baseline vs tuned: CV R2, test R2/MAE/RMSE, size, speed
        results/tuning_search_rf.csv    every Random Forest candidate tried
        results/tuning_search_xgb.csv   every XGBoost candidate tried
"""

import io
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner  # noqa: E402
from src.train_models import make_baseline_models  # noqa: E402

SEARCHES = {
    "Random Forest": {
        "model": RandomForestRegressor(random_state=config.SEED, n_jobs=-1),
        "space": {"n_estimators": [100, 200, 300],
                  "max_depth": [None, 10, 15, 20, 25],
                  "min_samples_leaf": [1, 2, 5, 10],
                  "max_features": [1.0, 0.7, 0.5]},
        "n_iter": 12, "csv": "tuning_search_rf.csv",
    },
    "XGBoost": {
        "model": XGBRegressor(random_state=config.SEED, n_jobs=-1),
        "space": {"n_estimators": [200, 400, 600],
                  "learning_rate": [0.03, 0.05, 0.1, 0.2, 0.3],
                  "max_depth": [3, 4, 6, 8],
                  "subsample": [0.8, 1.0],
                  "colsample_bytree": [0.8, 1.0],
                  "min_child_weight": [1, 5]},
        "n_iter": 20, "csv": "tuning_search_xgb.csv",
    },
}


def describe(model, X, y):
    """Test-set scores, prediction speed and saved size of a fitted model."""
    start = time.time()
    p = model.predict(X)
    ms_per_1000 = (time.time() - start) / len(X) * 1e6
    buf = io.BytesIO()
    joblib.dump(model, buf, compress=3)
    return {"Test R2": round(r2_score(y, p), 4), "MAE (kWh)": round(mean_absolute_error(y, p), 3),
            "RMSE (kWh)": round(root_mean_squared_error(y, p), 3),
            "Predict time (ms per 1,000 rows)": round(ms_per_1000, 2),
            "File size (MB)": round(buf.getbuffer().nbytes / 1e6, 1)}


def run():
    banner("STEP 11 - Hyperparameter tuning (randomised search, 5-fold CV on training data)")
    P = config.DATA_PROCESSED
    X_train, X_test = pd.read_csv(P / "X_train.csv"), pd.read_csv(P / "X_test.csv")
    y_train, y_test = pd.read_csv(P / "y_train.csv").squeeze(), pd.read_csv(P / "y_test.csv").squeeze()
    kf = KFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    baselines = make_baseline_models()

    rows = []
    for name, s in SEARCHES.items():
        print(f"\n  {name}: baseline (200 trees, defaults)...")
        base = baselines[name]
        base_cv = cross_val_score(base, X_train, y_train, cv=kf, scoring="r2").mean()
        base.fit(X_train, y_train)
        rows.append({"Model": name, "Version": "baseline", "Settings": "n_estimators=200, library defaults",
                     "CV R2 (train folds)": round(base_cv, 4), **describe(base, X_test, y_test)})

        print(f"  {name}: trying {s['n_iter']} combinations x {config.CV_FOLDS} folds...")
        t0 = time.time()
        search = RandomizedSearchCV(s["model"], s["space"], n_iter=s["n_iter"], cv=kf, scoring="r2",
                                    random_state=config.SEED, n_jobs=1, return_train_score=True)
        search.fit(X_train, y_train)            # refits the best settings on the full training set
        grid = pd.DataFrame(search.cv_results_)
        keep = [c for c in grid.columns if c.startswith("param_")] + [
            "mean_test_score", "std_test_score", "mean_train_score", "mean_fit_time", "rank_test_score"]
        grid[keep].sort_values("rank_test_score").to_csv(config.RESULTS / s["csv"], index=False)
        rows.append({"Model": name, "Version": "tuned", "Settings": str(search.best_params_),
                     "CV R2 (train folds)": round(search.best_score_, 4),
                     **describe(search.best_estimator_, X_test, y_test)})
        print(f"  {name}: best CV R2 {search.best_score_:.4f} (baseline {base_cv:.4f}) "
              f"in {(time.time() - t0) / 60:.1f} min; best settings {search.best_params_}")

    summary = pd.DataFrame(rows)
    summary.to_csv(config.RESULTS / "tuning_summary.csv", index=False)
    print("\n" + summary.drop(columns="Settings").to_string(index=False))
    print("\n  The tuned settings are the ones stored in config.py (RF_PARAMS, XGB_PARAMS).")


if __name__ == "__main__":
    run()
