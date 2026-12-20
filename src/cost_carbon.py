"""
STEP 9 - Cost and carbon for a 1 MW IT load: Nepal vs India, Asia Pacific, USA.
Nepal sites: trained Random Forest over every 2024 hour.
Other regions: real 2024 hourly weather of one data-centre city each, through
the thesis formula (their hottest hours are outside the model's training range).
The city weather is downloaded once and cached in data/raw/region_weather_2024.csv.
Output: results/region_pue.csv, cost_carbon_1MW.csv, five_year_cost_1MW.csv
"""

import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner, cooling_ratio  # noqa: E402
from src.site_validation import predict_year  # noqa: E402

CACHE = config.DATA_RAW / "region_weather_2024.csv"


def region_weather():
    if CACHE.exists():
        return pd.read_csv(CACHE)
    frames = []
    for region, (city, lat, lon, *_rest) in config.REGIONS.items():
        print(f"  Downloading 2024 weather for {city}...")
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
            "latitude": lat, "longitude": lon, "start_date": config.YEAR_START,
            "end_date": config.YEAR_END, "hourly": "temperature_2m", "timezone": "auto"})
        r.raise_for_status()
        t = pd.Series(r.json()["hourly"]["temperature_2m"], dtype=float).dropna()
        frames.append(pd.DataFrame({"region": region, "city": city, "temperature_c": t}))
        time.sleep(1)
    df = pd.concat(frames)
    df.to_csv(CACHE, index=False)
    return df


def run():
    banner("STEP 9 - Cost and carbon, 1 MW IT load (Nepal vs India, Asia Pacific, USA)")
    rows = []
    for (region, city), g in region_weather().groupby(["region", "city"], sort=False):
        t = g["temperature_c"]
        rows.append({"region": region, "city": city, "method": "thesis formula on real 2024 weather",
                     "free_cooling_hours_pct": round(100 * (t <= config.FREE_COOLING_MAX_C).mean(), 1),
                     "annual_pue": round(1 + cooling_ratio(t).mean(), 3)})
    nepal, _ = predict_year(config.REFERENCE_IT_KW)
    for site, g in nepal.groupby("location"):
        rows.append({"region": f"Nepal - {site}", "city": site, "method": "trained Random Forest",
                     "free_cooling_hours_pct": round(100 * (g["temperature_c"] <= config.FREE_COOLING_MAX_C).mean(), 1),
                     "annual_pue": round(1 + g["Random Forest"].sum() / (config.REFERENCE_IT_KW * len(g)), 3)})
    pue = pd.DataFrame(rows)
    pue.to_csv(config.RESULTS / "region_pue.csv", index=False)
    p = pue.set_index("region")["annual_pue"]

    def line(name, pue_value, tariff, gco2):
        kwh = config.REFERENCE_IT_KW * config.HOURS_PER_YEAR * (pue_value - 1)
        return {"scenario": name, "annual_pue": pue_value, "cooling_GWh_per_year": round(kwh / 1e6, 2),
                "cooling_cost_usd_per_year": round(kwh * tariff, -3), "co2_tonnes_per_year": round(kwh * gco2 / 1e6, 1)}

    cost = [line("Nepal, Kathmandu, retail tariff", p["Nepal - Kathmandu"], config.NEPAL_TARIFF_USD, config.NEPAL_GCO2_PER_KWH),
            line("Nepal, Kathmandu, dedicated tariff scenario", p["Nepal - Kathmandu"], config.NEPAL_DEDICATED_TARIFF_USD, config.NEPAL_GCO2_PER_KWH),
            line("Nepal, Mustang, retail tariff", p["Nepal - Mustang"], config.NEPAL_TARIFF_USD, config.NEPAL_GCO2_PER_KWH),
            line("Nepal, Hetauda, retail tariff", p["Nepal - Hetauda"], config.NEPAL_TARIFF_USD, config.NEPAL_GCO2_PER_KWH)]
    for region, (city, _la, _lo, tariff, _ts, gco2, _cs) in config.REGIONS.items():
        cost.append(line(f"{region} ({city})", p[region], tariff, gco2))
    cost = pd.DataFrame(cost)
    base = cost.loc[0, "cooling_cost_usd_per_year"]
    cost["kathmandu_cheaper_by_pct"] = (100 * (1 - base / cost["cooling_cost_usd_per_year"])).round(1)
    cost.to_csv(config.RESULTS / "cost_carbon_1MW.csv", index=False)
    five = cost[["scenario", "cooling_cost_usd_per_year"]].assign(
        five_year_cost_usd=lambda d: d["cooling_cost_usd_per_year"] * 5,
        five_year_saving_vs_kathmandu_usd=lambda d: d["cooling_cost_usd_per_year"] * 5 - base * 5)
    five.to_csv(config.RESULTS / "five_year_cost_1MW.csv", index=False)
    print(cost[["scenario", "annual_pue", "cooling_cost_usd_per_year", "co2_tonnes_per_year",
                "kathmandu_cheaper_by_pct"]].to_string(index=False))


if __name__ == "__main__":
    run()
