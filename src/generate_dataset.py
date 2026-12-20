"""
STEP 2 - Generate the training dataset.
For every real weather hour: simulate IT load, calculate cooling energy with
the two-zone formula (bin method), add 5% noise.
Input : data/raw/weather_data.csv
Output: data/processed/training_dataset.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner, cooling_ratio  # noqa: E402


def run():
    banner("STEP 2 - Generate dataset (IT load + two-zone cooling label)")
    np.random.seed(config.SEED)                       # identical "random" numbers every run
    df = pd.read_csv(config.DATA_RAW / "weather_data.csv")

    capacity = np.random.uniform(*config.CAPACITY_KW_RANGE, size=len(df))
    utilisation = np.random.uniform(*config.UTILISATION_RANGE, size=len(df))
    df["it_load_kw"] = utilisation * capacity

    clean = df["it_load_kw"] * cooling_ratio(df["temperature_c"])
    noise = np.random.normal(loc=1.0, scale=config.NOISE_SD, size=len(df))
    df[config.TARGET] = (clean * noise).clip(lower=0)

    df.to_csv(config.DATA_PROCESSED / "training_dataset.csv", index=False)
    free = (df["temperature_c"] <= config.FREE_COOLING_MAX_C).mean() * 100
    print(f"  Rows: {len(df):,} | free-cooling hours (T <= {config.FREE_COOLING_MAX_C:.0f} C): {free:.1f}%")
    print(f"  Cooling label: mean {df[config.TARGET].mean():,.1f} kWh, max {df[config.TARGET].max():,.1f} kWh")


if __name__ == "__main__":
    run()
