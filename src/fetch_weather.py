"""
STEP 1 - Fetch weather.
Downloads real hourly 2024 weather (Open-Meteo archive, ERA5) for the 6 sites.
Output: data/raw/weather_data.csv (52,704 rows)

The pipeline skips this step when the file already exists, so results never
change because of a re-download. Force it with: python src/fetch_weather.py
"""

import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.common import banner  # noqa: E402

OUT = config.DATA_RAW / "weather_data.csv"


def run():
    banner("STEP 1 - Fetch weather (Open-Meteo, 6 sites, 2024)")
    frames = []
    for name, info in config.LOCATIONS.items():
        print(f"  Fetching {name}...")
        r = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
            "latitude": info["lat"], "longitude": info["lon"],
            "start_date": config.YEAR_START, "end_date": config.YEAR_END,
            "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m",
            "timezone": "Asia/Kathmandu"})
        r.raise_for_status()
        h = r.json()["hourly"]
        frames.append(pd.DataFrame({
            "datetime": h["time"], "temperature_c": h["temperature_2m"],
            "humidity_pct": h["relative_humidity_2m"], "pressure_hpa": h["surface_pressure"],
            "wind_speed_ms": h["wind_speed_10m"],      # note: Open-Meteo default unit is km/h
            "location": name, "altitude_m": info["altitude_m"]}))
        time.sleep(1)                                   # be polite to the free service
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(OUT, index=False)
    print(f"  Saved {len(df):,} rows -> {OUT.relative_to(config.ROOT)}")


if __name__ == "__main__":
    run()
