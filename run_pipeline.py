"""
Run the whole pipeline with one command:

    python run_pipeline.py

Steps: 1 fetch weather (only if data/raw/weather_data.csv is missing)
       2 generate dataset  3 preprocess  4 train  5 evaluate  6 validate
       8 site validation (DataWorld)  9 cost and carbon  10 charts
Step 7 (predict) is interactive: run  python src/predict.py  afterwards.

Options:
    --refetch     download the weather again even if it exists
    --skip-cv     skip Step 6 (cross-validation is the slowest step)
    --tune        also run Step 11, hyperparameter tuning (about 5-15 minutes)
    --sensitivity also run Step 12, sensitivity tests (about 1-2 minutes)
"""

import argparse
import time

import pandas as pd

import config
from src import (cost_carbon, evaluate, fetch_weather, generate_dataset, make_charts,
                 preprocess, sensitivity, site_validation, train_models, tune_models, validate)


def main():
    parser = argparse.ArgumentParser(description="Nepal data centre cooling-energy ML pipeline")
    parser.add_argument("--refetch", action="store_true", help="download the weather again")
    parser.add_argument("--skip-cv", action="store_true", help="skip Step 6 (cross-validation)")
    parser.add_argument("--tune", action="store_true", help="also run Step 11, hyperparameter tuning")
    parser.add_argument("--sensitivity", action="store_true", help="also run Step 12, sensitivity tests")
    args = parser.parse_args()

    start = time.time()
    if args.refetch or not (config.DATA_RAW / "weather_data.csv").exists():
        fetch_weather.run()
    else:
        print("STEP 1 - Weather data already in data/raw/weather_data.csv (use --refetch to download again)")

    steps = [generate_dataset, preprocess, train_models, evaluate]
    if not args.skip_cv:
        steps.append(validate)
    steps += [site_validation, cost_carbon, make_charts]
    if args.tune:
        steps.append(tune_models)
    if args.sensitivity:
        steps.append(sensitivity)
    for step in steps:
        t0 = time.time()
        step.run()
        print(f"  ({time.time() - t0:.1f} s)")

    # ---------------- final summary ----------------
    res = pd.read_csv(config.RESULTS / "model_results.csv")
    pue = pd.read_csv(config.RESULTS / "annual_pue_by_site.csv", index_col=0)
    cost = pd.read_csv(config.RESULTS / "cost_carbon_1MW.csv").set_index("scenario")
    lo, hi = config.DATAWORLD_PUE_RANGE
    print("\n" + "#" * 70 + "\nSUMMARY\n" + "#" * 70)
    print("Model results on the unseen 20% test set:")
    print(res.to_string(index=False))
    if (config.RESULTS / "validation_results.csv").exists():
        val = pd.read_csv(config.RESULTS / "validation_results.csv")
        print("\n5-fold cross-validation (mean +/- std) and overfitting gap:")
        for _, r in val.iterrows():
            print(f"  {r['Model']:18s} {r['CV R2 mean']:.4f} +/- {r['CV R2 std']:.4f}   gap {r['Gap (train - test)']:.4f}")
    print(f"\nHypothesis (tree models beat Linear Regression): "
          f"{'CONFIRMED' if res.set_index('Model')['R2'].idxmax() != 'Linear Regression' else 'NOT confirmed'}")
    print(f"Kathmandu annual PUE, 3.5 MW (Random Forest): {pue.loc['Kathmandu', 'Random Forest']:.3f}"
          f"  vs  WorldLink DataWorld {lo} to {hi}")
    print("Kathmandu cooling cost, 1 MW, cheaper than: " + ", ".join(
        f"{s.split(' (')[0]} {cost.loc[s, 'kathmandu_cheaper_by_pct']:.0f}%" for s in cost.index if "(" in s))
    print(f"\nAll outputs: results/ (tables), figures/ (charts), models/ (trained models)")
    print(f"Total time: {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
