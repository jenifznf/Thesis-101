"""
Project settings, in one place.

Every script imports from here, so a value (the seed, the 22 C switch point,
the train/test split...) is defined once and used everywhere.
"""

from pathlib import Path

# ---------------------------------------------------------------- folders
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"              # downloaded data, never edited
DATA_PROCESSED = ROOT / "data" / "processed"  # generated / split data
MODELS = ROOT / "models"                      # trained models + scaler
RESULTS = ROOT / "results"                    # every output table (CSV)
FIGURES = ROOT / "figures"                    # thesis charts (PNG)
for folder in (DATA_RAW, DATA_PROCESSED, MODELS, RESULTS, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- reproducibility
SEED = 42                  # fixed seed for every random step

# ---------------------------------------------------------------- weather (Step 1)
YEAR_START, YEAR_END = "2024-01-01", "2024-12-31"   # 2024: 366 days x 24 = 8,784 hours
LOCATIONS = {   # name: latitude, longitude, altitude (m)
    "Kavre":     {"lat": 27.6195, "lon": 85.5386, "altitude_m": 1550},
    "Kathmandu": {"lat": 27.7172, "lon": 85.3240, "altitude_m": 1135},
    "Mustang":   {"lat": 28.7846, "lon": 83.7226, "altitude_m": 2750},
    "Pokhara":   {"lat": 28.2096, "lon": 83.9856, "altitude_m": 827},
    "Ilam":      {"lat": 26.9127, "lon": 87.9239, "altitude_m": 1600},
    "Hetauda":   {"lat": 27.4167, "lon": 85.0333, "altitude_m": 500},
}

# ---------------------------------------------------------------- cooling formula (Step 2)
# Cooling = IT load x (PUE - 1), two zones (bin method):
#   T <= 22 C : PUE 1.10                          free cooling (Google; DataWorld)
#   T >  22 C : PUE 1.73 + 0.0134 x (T - 13.9)    compressor (Karimi et al., 2022, DC1)
FREE_COOLING_MAX_C = 22.0
FREE_COOLING_PUE = 1.10
DC1_PUE_AT_REF = 1.73
DC1_REF_TEMP_C = 13.9
DC1_SLOPE_PER_C = 0.0134

# ---------------------------------------------------------------- simulated workload (Step 2)
CAPACITY_KW_RANGE = (50, 10000)      # facility size
UTILISATION_RANGE = (0.30, 0.70)     # share of capacity in use
NOISE_SD = 0.05                       # 5% multiplicative measurement noise

# ---------------------------------------------------------------- modelling (Steps 3 to 6)
TEST_SIZE = 0.20                      # 80% train / 20% test
CV_FOLDS = 5
# Final model settings, chosen by hyperparameter tuning (src/tune_models.py:
# randomised search, 5-fold CV on the training data). Both reach CV R2 0.9962,
# the noise ceiling. The untuned starting point was 200 trees + library defaults.
RF_PARAMS = {"n_estimators": 100, "max_depth": 10, "min_samples_leaf": 5, "max_features": 1.0}
XGB_PARAMS = {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8,
              "colsample_bytree": 1.0, "min_child_weight": 5}
BASELINE_N_ESTIMATORS = 200           # untuned baseline, kept for the tuning comparison
NUMERIC_FEATURES = ["temperature_c", "humidity_pct", "pressure_hpa", "wind_speed_ms",
                    "altitude_m", "it_load_kw", "hour", "month"]
TARGET = "cooling_energy_kwh"
MODEL_FILES = {"Linear Regression": "model_linear_regression.pkl",
               "Random Forest": "model_random_forest.pkl",
               "XGBoost": "model_xgboost.pkl"}

# ---------------------------------------------------------------- site validation (Step 8)
# WorldLink DataWorld, Matatirtha, Kathmandu: site visit 4 Dec 2026 (staff interview)
DATAWORLD_IT_KW = 3500.0
DATAWORLD_PUE_RANGE = (1.35, 1.40)
DATAWORLD_FREE_COOLING_PUE = 1.1

# ---------------------------------------------------------------- cost and carbon (Step 9)
REFERENCE_IT_KW = 1000.0              # 1 MW reference facility
HOURS_PER_YEAR = 8784
NEPAL_TARIFF_USD = 0.061              # NPR 9.21/kWh retail, GlobalPetrolPrices (2025)
NEPAL_DEDICATED_TARIFF_USD = 0.041    # about Rs 5.5/kWh scenario (official citation pending)
NEPAL_GCO2_PER_KWH = 24               # IPCC (2014) hydropower lifecycle median
REGIONS = {   # region: city, lat, lon, tariff USD/kWh, tariff source, gCO2/kWh, carbon source
    "India":        ("Delhi", 28.6139, 77.2090, 0.108, "GlobalPetrolPrices (2025)", 708, "Ember (2025)"),
    "Asia Pacific": ("Singapore", 1.3521, 103.8198, 0.120, "Composite of GlobalPetrolPrices rates", 573, "Ember (2025)"),
    "USA":          ("Ashburn, Virginia", 39.0438, -77.4874, 0.135, "EIA Electric Power Monthly (2025)", 350, "EPA eGRID (2024)"),
}
