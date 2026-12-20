"""
STEP 3 - Preprocess.
Missing values -> hour and month -> one-hot location -> 80/20 split ->
StandardScaler fitted on the training rows only (no data leakage).
Input : data/processed/training_dataset.csv
Output: data/processed/X_train.csv, X_test.csv, y_train.csv, y_test.csv
        models/scaler.pkl, models/feature_cols.pkl
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner  # noqa: E402


def run():
    banner("STEP 3 - Preprocess (features, 80/20 split, scaling)")
    df = pd.read_csv(config.DATA_PROCESSED / "training_dataset.csv")
    missing = int(df.isna().sum().sum())
    df = df.dropna()

    dt = pd.to_datetime(df["datetime"])
    df["hour"], df["month"] = dt.dt.hour, dt.dt.month
    df = pd.get_dummies(df, columns=["location"], prefix="loc")
    feature_cols = config.NUMERIC_FEATURES + [c for c in df.columns if c.startswith("loc_")]

    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols], df[config.TARGET], test_size=config.TEST_SIZE, random_state=config.SEED)

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)

    P = config.DATA_PROCESSED
    X_train_s.to_csv(P / "X_train.csv", index=False)
    X_test_s.to_csv(P / "X_test.csv", index=False)
    y_train.to_csv(P / "y_train.csv", index=False)
    y_test.to_csv(P / "y_test.csv", index=False)
    joblib.dump(scaler, config.MODELS / "scaler.pkl")
    joblib.dump(feature_cols, config.MODELS / "feature_cols.pkl")
    print(f"  Missing values: {missing} | train rows: {len(X_train_s):,} | test rows: {len(X_test_s):,}")
    print(f"  Features ({len(feature_cols)}): {', '.join(feature_cols)}")


if __name__ == "__main__":
    run()
