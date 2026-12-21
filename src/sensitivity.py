"""
STEP 12 - Sensitivity tests: do the conclusions depend on the chosen constants?

Scenarios (everything else unchanged: same hours, IT load, noise, split, seed, model settings):
  Base   switch 22 C, free-cooling PUE 1.10   (thesis)
  A      switch 27 C, free-cooling PUE 1.10   (NREL / ASHRAE economizer upper limit)
  B      switch 22 C, free-cooling PUE 1.37   (best measured Maltese room, Abdilla et al., 2025)
  C      switch 27 C, free-cooling PUE 1.37   (both at once)

For each scenario: retrain the 3 models, score them on the test set, predict a full
year for a 3.5 MW facility at every site, and redo the 1 MW cost comparison.

Run:  python src/sensitivity.py        (or: python run_pipeline.py --sensitivity)
Output: results/sensitivity_models.csv     test R2 / MAE per model per scenario
        results/sensitivity_sites.csv      annual PUE per site per scenario (Random Forest)
        results/sensitivity_summary.csv    the conclusions checked per scenario
        figures/fig13_sensitivity.png
"""

import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner, build_features  # noqa: E402
from src.cost_carbon import region_weather  # noqa: E402
from src.train_models import make_models  # noqa: E402

SCENARIOS = {   # name: (switch point C, free-cooling PUE)
    "Base (22 C, PUE 1.10)": (22.0, 1.10),
    "A: switch 27 C": (27.0, 1.10),
    "B: free-cooling PUE 1.37": (22.0, 1.37),
    "C: 27 C and PUE 1.37": (27.0, 1.37),
}
SITES = ["Mustang", "Ilam", "Kavre", "Kathmandu", "Pokhara", "Hetauda"]


def ratio(t, switch_c, free_pue):
    """Two-zone cooling / IT ratio with a chosen switch point and free-cooling PUE."""
    t = np.asarray(t, dtype=float)
    compressor = round(config.DC1_PUE_AT_REF - 1, 10) + config.DC1_SLOPE_PER_C * (t - config.DC1_REF_TEMP_C)
    return np.where(t <= switch_c, round(free_pue - 1, 10), compressor)


def run():
    banner("STEP 12 - Sensitivity tests (switch point and free-cooling PUE)")
    P = config.DATA_PROCESSED
    data = pd.read_csv(P / "training_dataset.csv")
    X_train, X_test = pd.read_csv(P / "X_train.csv"), pd.read_csv(P / "X_test.csv")
    feature_cols = joblib.load(config.MODELS / "feature_cols.pkl")
    scaler = joblib.load(config.MODELS / "scaler.pkl")
    idx_train, idx_test = train_test_split(np.arange(len(data)), test_size=config.TEST_SIZE, random_state=config.SEED)

    # the same simulated IT load and noise as Step 2 (same seed, same draw order)
    np.random.seed(config.SEED)
    np.random.uniform(*config.CAPACITY_KW_RANGE, size=len(data))
    np.random.uniform(*config.UTILISATION_RANGE, size=len(data))
    noise = np.random.normal(loc=1.0, scale=config.NOISE_SD, size=len(data))
    it, t = data["it_load_kw"].to_numpy(), data["temperature_c"].to_numpy()

    year_X = pd.DataFrame(scaler.transform(build_features(data, feature_cols, config.DATAWORLD_IT_KW)),
                          columns=feature_cols)
    regions = region_weather()
    model_rows, site_rows, summary = [], [], []

    for scen, (switch_c, free_pue) in SCENARIOS.items():
        print(f"\n  {scen}")
        y = np.clip(it * ratio(t, switch_c, free_pue) * noise, 0, None)
        y_train, y_test = y[idx_train], y[idx_test]
        scores = {}
        for name, model in make_models().items():
            model.fit(X_train, y_train)
            p = model.predict(X_test)
            scores[name] = (r2_score(y_test, p), mean_absolute_error(y_test, p))
            model_rows.append({"Scenario": scen, "Model": name, "Test R2": round(scores[name][0], 4),
                               "MAE (kWh)": round(scores[name][1], 2)})
            if name == "Random Forest":
                yearly = pd.DataFrame({"location": data["location"], "pred": model.predict(year_X)})
        print("    " + " | ".join(f"{n} R2 {r:.4f}" for n, (r, _m) in scores.items()))

        site_pue = (1 + yearly.groupby("location")["pred"].sum()
                    / (config.DATAWORLD_IT_KW * yearly.groupby("location").size())).round(3)
        site_rows.append({"Scenario": scen, **{s: float(site_pue[s]) for s in SITES}})

        # 1 MW cost: Kathmandu (model PUE) vs regions (formula on their real weather)
        ktm_cost = config.REFERENCE_IT_KW * config.HOURS_PER_YEAR * (site_pue["Kathmandu"] - 1) * config.NEPAL_TARIFF_USD
        cheaper = {}
        for region, g in regions.groupby("region"):
            r_pue = 1 + ratio(g["temperature_c"], switch_c, free_pue).mean()
            r_cost = config.REFERENCE_IT_KW * config.HOURS_PER_YEAR * (r_pue - 1) * config.REGIONS[region][3]
            cheaper[region] = round(100 * (1 - ktm_cost / r_cost), 1)

        best = max(scores, key=lambda n: scores[n][0])
        tree_mae = min(scores["Random Forest"][1], scores["XGBoost"][1])
        ranking = list(site_pue.sort_values().index)
        summary.append({
            "Scenario": scen, "Switch (C)": switch_c, "Free-cooling PUE": free_pue,
            "Best model": best,
            "Tree models beat Linear Regression": scores["Linear Regression"][0] < min(scores["Random Forest"][0], scores["XGBoost"][0]),
            "LR MAE / best tree MAE": round(scores["Linear Regression"][1] / tree_mae, 1),
            "Site ranking (coolest first)": " < ".join(ranking),
            "Site ranking unchanged": ranking == SITES,
            "Kathmandu annual PUE (3.5 MW)": float(site_pue["Kathmandu"]),
            "Mustang vs Hetauda cooling (% less)": round(100 * (1 - (site_pue["Mustang"] - 1) / (site_pue["Hetauda"] - 1)), 1),
            "Kathmandu cheaper than India (%)": cheaper["India"],
            "Kathmandu cheaper than Asia Pacific (%)": cheaper["Asia Pacific"],
            "Kathmandu cheaper than USA (%)": cheaper["USA"],
        })
        s = summary[-1]
        print(f"    Kathmandu PUE {s['Kathmandu annual PUE (3.5 MW)']:.3f} | ranking unchanged: {s['Site ranking unchanged']}"
              f" | cheaper than India {cheaper['India']}%, Asia Pacific {cheaper['Asia Pacific']}%, USA {cheaper['USA']}%")

    pd.DataFrame(model_rows).to_csv(config.RESULTS / "sensitivity_models.csv", index=False)
    pd.DataFrame(site_rows).to_csv(config.RESULTS / "sensitivity_sites.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(config.RESULTS / "sensitivity_summary.csv", index=False)
    print("\n" + summ.drop(columns=["Site ranking (coolest first)"]).T.to_string(header=False))

    # chart: R2 per model, and annual PUE per site, for each scenario
    mr = pd.DataFrame(model_rows)
    sr = pd.DataFrame(site_rows).set_index("Scenario")
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10})
    labels = [f"{s.split(':')[0].split(' (')[0]}\n{sw:.0f} C, PUE {fp:.2f}" for s, (sw, fp) in SCENARIOS.items()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(SCENARIOS))
    colours = {"Linear Regression": "#a5a5a5", "Random Forest": "#2e75b6", "XGBoost": "#1f3864"}
    for i, m in enumerate(colours):
        axes[0].bar(x + (i - 1) * 0.27, mr[mr["Model"] == m]["Test R2"], 0.27, color=colours[m], label=m)
    axes[0].set_xticks(x, labels, fontsize=9)
    axes[0].set_ylim(0, 1.25)
    axes[0].set_title("Test R squared by scenario")
    axes[0].legend(fontsize=8.5, frameon=False, ncol=3, loc="upper center")
    site_col = dict(zip(SITES, ["#1f4e79", "#2e75b6", "#5b9bd5", "#7f7f7f", "#f4b183", "#c55a11"]))
    for s in SITES:
        axes[1].plot(x, sr[s], marker="o", color=site_col[s], label=s)
    axes[1].axhspan(*config.DATAWORLD_PUE_RANGE, color="#ffd966", alpha=0.45)
    axes[1].set_xticks(x, labels, fontsize=9)
    axes[1].set_ylabel("Annual PUE (3.5 MW, Random Forest)")
    axes[1].set_title("Annual PUE by site (yellow band: DataWorld 1.35-1.40)")
    axes[1].legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(config.FIGURES / "fig13_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("\n  saved figures/fig13_sensitivity.png")


if __name__ == "__main__":
    run()
