# Machine Learning-Based Prediction of Data Center Cooling Energy Using Environmental and Workload Parameters: A Nepal Case Study

MSc Information Technology, CT7P01NI, Islington College / London Metropolitan University
Jenif Shrestha (18030942)

## Overview

**Research question.** How accurately can Random Forest and XGBoost predict data centre cooling energy from environmental and workload parameters, compared to a Linear Regression baseline, across six Nepali locations?

**Hypothesis.** Random Forest and XGBoost will be more accurate (higher R2, lower MAE and RMSE, same ranking under 5-fold cross-validation), because cooling energy switches between free cooling and compressor operation at about 22 C and depends on temperature x IT load, which a linear model cannot represent.

**Approach.** Real hourly 2024 weather for six sites (Open-Meteo / ERA5, 52,704 hours), simulated IT load, and a cooling label from a two-zone PUE model. Three models are trained on 80% of the hours and tested on the remaining 20%; the tree models' settings are chosen by hyperparameter tuning.

## How to run

```bash
pip install -r requirements.txt
python run_pipeline.py      # all steps, about 1-2 minutes, prints a summary
python run_pipeline.py --tune   # also repeats the hyperparameter search (about 5 minutes)
python run_pipeline.py --sensitivity   # also runs the sensitivity tests (about 1-2 minutes)
python src/predict.py       # predict for your own inputs
streamlit run app/app.py    # dashboard
```

Trained models are not stored here because of their size; `run_pipeline.py` rebuilds them. All random steps use seed 42, so the results below are reproduced exactly.

## Structure

```
config.py            settings (seed, 22 C switch, split, tariffs)
run_pipeline.py      runs all steps in order
src/                 fetch_weather, generate_dataset, preprocess, train_models, evaluate,
                     validate, predict, site_validation, cost_carbon, make_charts, tune_models, sensitivity
app/                 Streamlit dashboard
data/raw/            weather data
results/             output tables (CSV)
figures/             charts
proposal/            proposal report and defence slides
site_visit/          findings from the WorldLink DataWorld visit
thesis_report/       current thesis draft (Word and PDF)
```

## Method

**Cooling label.** Cooling = IT load x (PUE - 1), using the hourly bin method:

| Outdoor temperature | PUE | Source |
|---|---|---|
| 22 C or below (free cooling) | 1.10 | Google (2026), cool-climate sites |
| above 22 C (compressor) | 1.73 + 0.0134 x (T - 13.9) | Karimi et al. (2022), measured range 1.73 to 2.00 |

Bin method: NREL (Metzger et al.) and LBNL (Tschudi et al., 2013). The 22 C switch is within the ASHRAE recommended range (18 to 27 C). 5% noise is added to the label.

<img src="figures/fig04_pue_model.png" width="70%" alt="Two-zone PUE model">

**Models.** Linear Regression (baseline), Random Forest and XGBoost, on 14 inputs: temperature, humidity, pressure, wind speed, altitude, IT load, hour, month and one-hot location.

**Tuning.** Randomised search scored by 5-fold cross-validation on the training data only (12 Random Forest and 20 XGBoost configurations). Final settings: Random Forest 100 trees, max depth 10, min samples per leaf 5; XGBoost 600 trees, learning rate 0.05, max depth 3, subsample 0.8, min child weight 5.

**Evaluation.** R2, MAE and RMSE on the test set; 5-fold cross-validation; train vs test R2 (overfitting); noise ceiling; R2 per location.

## Results

| Model | Test R2 | MAE (kWh) | RMSE (kWh) | 5-fold CV R2 | Train - test R2 |
|---|---|---|---|---|---|
| XGBoost | 0.9960 | 34.57 | 74.91 | 0.9962 +/- 0.0001 | 0.0008 |
| Random Forest | 0.9959 | 34.26 | 75.63 | 0.9962 +/- 0.0001 | 0.0015 |
| Linear Regression | 0.5387 | 615.04 | 802.20 | 0.5386 +/- 0.0057 | 0.0005 |

The hypothesis is supported: the tree models are about 18 times more accurate in MAE, stable across folds and not overfitted. Their cross-validated R2 equals the noise ceiling (best possible R2, 0.9962). Feature importance: temperature 62%, IT load 38%.

**Tuning effect.** Compared with the untuned models (200 trees, library defaults):

| Model | Untuned test R2 | Tuned test R2 | Untuned MAE | Tuned MAE | Model size |
|---|---|---|---|---|---|
| Random Forest | 0.9957 | 0.9959 | 35.13 | 34.26 | 212.5 MB to 4.8 MB |
| XGBoost | 0.9955 | 0.9960 | 36.46 | 34.57 | 0.3 MB to 0.1 MB |

The gain is small because the untuned models were already near the ceiling, so the result does not depend on the settings; limiting tree depth made the Random Forest about 44 times smaller and twice as fast.

<img src="figures/fig07_actual_vs_predicted.png" width="90%" alt="Actual vs predicted">

**By location** (annual PUE for a 3.5 MW facility, Random Forest): Mustang 1.13, Ilam 1.24, Kavre 1.26, Kathmandu 1.32, Pokhara 1.43, Hetauda 1.58. Tree-model R2 is above 0.994 at every site.

**Site visit, WorldLink DataWorld (Kathmandu, 4 Dec 2026).** The facility switches off its compressors below 22 C and reports PUE about 1.1 in free cooling and 1.35 to 1.40 typically. The model gives 1.10 in the winter months and 1.32 for the year (2 to 6% lower).

<img src="figures/fig11_kathmandu_monthly_pue.png" width="70%" alt="Kathmandu monthly PUE">

**Cost and carbon, 1 MW.** Cooling in Kathmandu costs about 72% less than Delhi, 82% less than Singapore and 50% less than Ashburn (USA), with 92 to 98% lower emissions. Against Ashburn the advantage comes from the tariff and hydropower grid rather than climate.

**Sensitivity tests.** The switch point and free-cooling PUE are design choices, so the analysis was repeated with alternatives (same hours, noise, split and model settings):

| Scenario | RF / XGB test R2 | Linear Regression R2 | Kathmandu annual PUE | Site ranking | Kathmandu cheaper than Delhi / Singapore / Ashburn |
|---|---|---|---|---|---|
| Base: 22 C, PUE 1.10 | 0.9959 / 0.9960 | 0.5387 | 1.325 | unchanged | 72% / 82% / 50% |
| A: 27 C, PUE 1.10 | 0.9962 / 0.9962 | 0.3272 | 1.147 | unchanged | 83% / 83% / 62% |
| B: 22 C, PUE 1.37 | 0.9933 / 0.9934 | 0.7615 | 1.517 | unchanged | 61% / 71% / 53% |
| C: 27 C, PUE 1.37 | 0.9925 / 0.9925 | 0.7678 | 1.401 | unchanged | 64% / 66% / 57% |

Every conclusion holds in every scenario. Only the base case matches all three things DataWorld reported (22 C switch, PUE ~1.1 in free cooling, 1.35 to 1.40 annually).

<img src="figures/fig13_sensitivity.png" width="90%" alt="Sensitivity tests">

## Limitations

The label is formula-based, not measured; humidity is not modelled; the switch at 22 C is sharp; the compressor line is calibrated on a Phoenix facility; IT load is simulated; the site check relies on one facility's reported figures. The `wind_speed_ms` column is in km/h (Open-Meteo default), with no effect on results.

## Changes since the proposal feedback

- Cooling equation replaced by a cited two-zone model with a step-by-step derivation (thesis 4.4)
- Hypothesis made specific and testable (thesis 1.3)
- Cross-validation, overfitting check, hyperparameter tuning, per-location results and sensitivity tests added (thesis 4.7, 6.2, 6.4, 6.6)
- Site visit validation added (thesis 6.5); limitations expanded (thesis 8.2)

