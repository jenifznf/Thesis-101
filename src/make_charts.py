"""
STEP 10 - Draw the 12 thesis charts from the result files.
Output: figures/fig01_pipeline.png ... figures/fig12_cost_carbon.png
"""

import sys
from pathlib import Path

import joblib  # noqa: F401
import matplotlib
matplotlib.use("Agg")                      # draw to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner  # noqa: E402
from src.evaluate import load_models  # noqa: E402


def run():
    banner("STEP 10 - Draw thesis charts")
    plt.rcParams.update({"font.family": "Calibri", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
                         "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})
    SITES = ["Mustang", "Ilam", "Kavre", "Kathmandu", "Pokhara", "Hetauda"]          # cold -> warm
    SITE_COL = dict(zip(SITES, ["#1f4e79", "#2e75b6", "#5b9bd5", "#7f7f7f", "#f4b183", "#c55a11"]))
    MODEL_COL = {"Linear Regression": "#a5a5a5", "Random Forest": "#2e75b6", "XGBoost": "#1f3864"}
    GREEN, RED, BAND = "#548235", "#c00000", "#fde9d9"

    def save(fig, name):
        fig.savefig(config.FIGURES / name)
        plt.close(fig)
        print("  saved figures/" + name)

    data = pd.read_csv(config.DATA_PROCESSED / "training_dataset.csv")
    data["month"] = pd.to_datetime(data["datetime"]).dt.month

    # ---- fig01 pipeline ----
    fig, ax = plt.subplots(figsize=(10, 2.2))
    ax.axis("off")
    boxes = ["1. Weather\n(Open-Meteo,\n6 sites, 2024)", "2. Dataset\n(IT load +\ncooling label)", "3. Preprocess\n(features,\n80/20, scale)",
             "4. Train\n(LR, RF,\nXGBoost)", "5-6. Evaluate\n& validate\n(R2, CV)", "7-8. Predict &\nsite validation\n(DataWorld)", "9. Cost &\ncarbon"]
    for i, txt in enumerate(boxes):
        x = i * 1.42
        ax.add_patch(FancyBboxPatch((x, 0), 1.2, 1, boxstyle="round,pad=0.03", fc="#deebf7", ec="#1f3864"))
        ax.text(x + 0.6, 0.5, txt, ha="center", va="center", fontsize=8.5)
        if i < len(boxes) - 1:
            ax.annotate("", xy=(x + 1.42, 0.5), xytext=(x + 1.2, 0.5), arrowprops=dict(arrowstyle="->", color="#1f3864"))
    ax.set_xlim(-0.1, len(boxes) * 1.42)
    ax.set_ylim(-0.1, 1.1)
    save(fig, "fig01_pipeline.png")

    # ---- fig02 monthly temperature ----
    fig, ax = plt.subplots(figsize=(8, 4))
    monthly = data.groupby(["location", "month"])["temperature_c"].mean().unstack(0)
    for s in SITES:
        ax.plot(monthly.index, monthly[s], marker="o", ms=3.5, color=SITE_COL[s], label=s)
    ax.axhline(22, color=RED, ls="--", lw=1)
    ax.text(12.3, 22, "22 C free-cooling\nswitch point", color=RED, va="center", fontsize=8)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Mean outdoor temperature (C)")
    ax.set_title("Monthly mean temperature, six Nepali sites (2024)")
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper left")
    save(fig, "fig02_monthly_temperature.png")

    # ---- fig03 free cooling share ----
    share = data.groupby("location")["temperature_c"].apply(lambda t: 100 * (t <= 22).mean()).reindex(SITES)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.barh(SITES, share, color=[SITE_COL[s] for s in SITES])
    ax.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=9)
    ax.set_xlim(0, 110)
    ax.invert_yaxis()
    ax.set_xlabel("Share of 2024 hours at or below 22 C (free cooling)")
    ax.set_title("Free-cooling hours by site")
    save(fig, "fig03_free_cooling_share.png")

    # ---- fig04 two-zone PUE model ----
    T = np.linspace(-8, 38, 500)
    dc1 = 1.73 + 0.0134 * (T - 13.9)
    two_zone = np.where(T <= 22, 1.10, dc1)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axvspan(-8, 22, color="#e2efda", alpha=0.6)
    ax.axvspan(22, 38, color=BAND, alpha=0.6)
    ax.plot(T, dc1, ls=":", color="#7f7f7f", label="DC1 compressor line (Karimi et al., 2022), all hours")
    ax.plot(T, two_zone, color="#1f3864", lw=2.2, label="Thesis two-zone PUE model")
    ax.scatter([13.9, 34.0], [1.73, 2.00], color="#7f7f7f", zorder=5, s=25)
    ax.scatter([18], [1.10], marker="*", s=180, color=GREEN, zorder=6, label="WorldLink DataWorld, free cooling (visit, ~18 C)")
    ax.axhspan(1.35, 1.40, xmin=0, xmax=1, color="#ffd966", alpha=0.35, label="WorldLink DataWorld typical PUE 1.35-1.40")
    ax.text(5, 1.16, "Free cooling\ncompressor off, PUE 1.10", ha="center", fontsize=8.5, color=GREEN)
    ax.text(30, 1.62, "Compressor cooling\nPUE = 1.73 + 0.0134 (T - 13.9)", ha="center", fontsize=8.5, color=RED)
    ax.set_xlabel("Outdoor temperature (C)")
    ax.set_ylabel("PUE")
    ax.set_ylim(1.0, 2.1)
    ax.set_title("Two-zone PUE model (bin method) used to label cooling energy")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    save(fig, "fig04_pue_model.png")

    # ---- fig05 training data structure ----
    sample = data.sample(4000, random_state=42)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(sample["temperature_c"], sample["cooling_energy_kwh"] / sample["it_load_kw"], s=4, alpha=0.35,
               c=[SITE_COL[s] for s in sample["location"]])
    ax.axvline(22, color=RED, ls="--", lw=1)
    for s in SITES:
        ax.scatter([], [], color=SITE_COL[s], label=s, s=15)
    ax.set_xlabel("Outdoor temperature (C)")
    ax.set_ylabel("Cooling energy / IT load")
    ax.set_title("Training labels: the step at 22 C (4,000-row sample, 5% noise visible)")
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper left")
    save(fig, "fig05_cooling_vs_temperature.png")

    # ---- fig06 model comparison ----
    res = pd.read_csv(config.RESULTS / "model_results.csv").set_index("Model").loc[["Linear Regression", "Random Forest", "XGBoost"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    b = axes[0].bar(res.index, res["R2"], color=[MODEL_COL[m] for m in res.index])
    axes[0].bar_label(b, fmt="%.4f", fontsize=9)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("R squared on test set (higher is better)")
    b = axes[1].bar(res.index, res["MAE (kWh)"], color=[MODEL_COL[m] for m in res.index])
    axes[1].bar_label(b, fmt="%.1f", fontsize=9)
    axes[1].set_title("Mean absolute error, kWh (lower is better)")
    for a in axes:
        a.tick_params(axis="x", labelsize=8.5)
    save(fig, "fig06_model_comparison.png")

    # ---- fig07 actual vs predicted ----
    X_test = pd.read_csv(config.DATA_PROCESSED / "X_test.csv")
    y_test = pd.read_csv(config.DATA_PROCESSED / "y_test.csv").squeeze()
    models = load_models()
    idx = np.random.default_rng(42).choice(len(X_test), 3000, replace=False)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    lim = y_test.iloc[idx].max() * 1.05
    for a, (name, m) in zip(axes, models.items()):
        pred = m.predict(X_test.iloc[idx])
        a.scatter(y_test.iloc[idx], pred, s=3, alpha=0.35, color=MODEL_COL[name])
        a.plot([0, lim], [0, lim], color=RED, lw=1)
        a.set_title(f"{name}  (R2 {res.loc[name, 'R2']:.3f})")
        a.set_xlabel("Actual cooling (kWh)")
        a.set_xlim(0, lim)
        a.set_ylim(min(0, pred.min()), lim)
    axes[0].set_ylabel("Predicted cooling (kWh)")
    fig.suptitle("Actual vs predicted on unseen test hours (3,000-point sample); red line = perfect", fontsize=10)
    save(fig, "fig07_actual_vs_predicted.png")

    # ---- fig08 feature importance ----
    imp = pd.read_csv(config.RESULTS / "feature_importance.csv").sort_values("importance")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    b = ax.barh(imp["feature"], imp["importance"] * 100, color=["#1f3864" if v > 0.01 else "#bfbfbf" for v in imp["importance"]])
    ax.bar_label(b, fmt="%.1f%%", padding=3, fontsize=8)
    ax.set_xlabel("Importance (%)")
    ax.set_xlim(0, 65)
    ax.set_title("XGBoost feature importance")
    save(fig, "fig08_feature_importance.png")

    # ---- fig09 per-location R2 ----
    pl = pd.read_csv(config.RESULTS / "per_location_r2.csv", index_col=0).reindex(SITES)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(SITES))
    for i, m in enumerate(["Linear Regression", "Random Forest", "XGBoost"]):
        ax.bar(x + (i - 1) * 0.27, pl[m], 0.27, color=MODEL_COL[m], label=m)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, SITES)
    ax.set_ylabel("Test R squared")
    ax.set_ylim(-0.6, 1.1)
    ax.set_title("Test R squared by site (tree models > 0.994 everywhere)")
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower left")
    save(fig, "fig09_per_location_r2.png")

    # ---- fig10 annual PUE by site ----
    pue = pd.read_csv(config.RESULTS / "annual_pue_by_site.csv", index_col=0).reindex(SITES)
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    b = ax.bar(SITES, pue["Random Forest"], color=[SITE_COL[s] for s in SITES])
    ax.bar_label(b, fmt="%.2f", fontsize=9)
    ax.axhspan(1.35, 1.40, color="#ffd966", alpha=0.45)
    ax.text(5.45, 1.375, "DataWorld\n1.35-1.40", fontsize=7.5, va="center")
    ax.set_ylim(1.0, 1.7)
    ax.set_ylabel("Annual PUE")
    ax.set_title("Predicted annual PUE by site (Random Forest, 3.5 MW, 2024 weather)")
    save(fig, "fig10_annual_pue_by_site.png")

    # ---- fig11 Kathmandu monthly PUE ----
    km = pd.read_csv(config.RESULTS / "kathmandu_monthly_pue.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    cols = [GREEN if v <= 1.15 else ("#f4b183" if v < 1.4 else RED) for v in km["Random Forest"]]
    b = ax.bar(km.index, km["Random Forest"], color=cols, label="Random Forest")
    ax.plot(km.index, km["Linear Regression"], color="#7f7f7f", marker="o", ms=3, lw=1, label="Linear Regression")
    ax.axhspan(1.35, 1.40, color="#ffd966", alpha=0.45, label="DataWorld typical PUE 1.35-1.40")
    ax.axhline(1.10, color=GREEN, ls="--", lw=1, label="DataWorld free-cooling PUE ~1.1")
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylim(1.0, 1.7)
    ax.set_ylabel("Monthly PUE")
    ax.set_title("Kathmandu, 3.5 MW: predicted PUE by month (annual 1.32)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    save(fig, "fig11_kathmandu_monthly_pue.png")

    # ---- fig12 cost and carbon ----
    cc = pd.read_csv(config.RESULTS / "cost_carbon_1MW.csv")
    cc = cc[~cc["scenario"].str.contains("dedicated")]
    labels = (cc["scenario"].str.replace(", retail tariff", "", regex=False).str.replace("Nepal, ", "Nepal\n", regex=False)
              .str.replace(" (Ashburn, Virginia)", "\n(Ashburn)", regex=False).str.replace(" (", "\n(", regex=False))
    colors = [GREEN if s.startswith("Nepal") else "#7f7f7f" for s in cc["scenario"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    b = axes[0].bar(labels, cc["cooling_cost_usd_per_year"] / 1000, color=colors)
    axes[0].bar_label(b, fmt="%.0f", fontsize=8.5)
    axes[0].set_ylabel("Thousand USD per year")
    axes[0].set_title("Annual cooling electricity cost, 1 MW IT load")
    b = axes[1].bar(labels, cc["co2_tonnes_per_year"], color=colors)
    axes[1].bar_label(b, fmt="%.0f", fontsize=8.5)
    axes[1].set_ylabel("Tonnes CO2 per year")
    axes[1].set_title("Annual cooling CO2, 1 MW IT load")
    for a in axes:
        a.tick_params(axis="x", labelsize=7.5)
    save(fig, "fig12_cost_carbon.png")


if __name__ == "__main__":
    run()
