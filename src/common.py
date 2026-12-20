"""Small helpers shared by several steps."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "import config" works
import config  # noqa: E402


def cooling_ratio(temperature_c):
    """Thesis two-zone formula: cooling energy / IT load for each temperature."""
    t = np.asarray(temperature_c, dtype=float)
    # round() avoids floating-point leftovers (1.73 - 1 = 0.7299999999999999 in binary)
    overhead_at_ref = round(config.DC1_PUE_AT_REF - 1, 10)      # 0.73
    free_overhead = round(config.FREE_COOLING_PUE - 1, 10)      # 0.10
    compressor = overhead_at_ref + config.DC1_SLOPE_PER_C * (t - config.DC1_REF_TEMP_C)
    return np.where(t <= config.FREE_COOLING_MAX_C, free_overhead, compressor)


def build_features(df, feature_cols, it_load_kw=None):
    """Turn weather rows into the 14 model inputs (hour, month, one-hot location).
    If it_load_kw is given, every row gets that IT load (used for site scenarios)."""
    out = df.copy()
    dt = pd.to_datetime(out["datetime"])
    out["hour"], out["month"] = dt.dt.hour, dt.dt.month
    if it_load_kw is not None:
        out["it_load_kw"] = it_load_kw
    for col in [c for c in feature_cols if c.startswith("loc_")]:
        out[col] = (out["location"] == col[4:]).astype(float)
    return out[feature_cols]


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)
