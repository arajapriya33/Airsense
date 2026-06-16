import requests
import pandas as pd
import os
from datetime import datetime, timedelta

CITIES = {
    "Hyderabad": {"lat": 17.385, "lon": 78.4867},
    "Delhi":     {"lat": 28.6139, "lon": 77.2090},
    "Mumbai":    {"lat": 19.0760, "lon": 72.8777},
}

def fetch_city_data(city, lat, lon):
    print(f"Fetching data for {city}...")
    url = "https://api.openaq.org/v3/locations"
    headers = {"Accept": "application/json"}

    params = {
        "coordinates": f"{lat},{lon}",
        "radius": 25000,
        "limit": 10,
    }
    res = requests.get(url, params=params, headers=headers)
    if res.status_code != 200:
        print(f"  Could not get locations for {city}: {res.status_code}")
        return pd.DataFrame()

    locations = res.json().get("results", [])
    if not locations:
        print(f"  No monitoring stations found near {city}")
        return pd.DataFrame()

    print(f"  Found {len(locations)} stations near {city}")

    all_rows = []
    for loc in locations[:3]:
        loc_id = loc["id"]
        loc_name = loc.get("name", "unknown")

        meas_url = f"https://api.openaq.org/v3/locations/{loc_id}/measurements"
        meas_params = {
            "limit": 1000,
            "date_from": "2023-01-01T00:00:00Z",
            "date_to":   "2024-12-31T23:59:59Z",
        }
        mres = requests.get(meas_url, params=meas_params, headers=headers)
        if mres.status_code != 200:
            print(f"    Skipping station {loc_name}: {mres.status_code}")
            continue

        results = mres.json().get("results", [])
        print(f"    Station '{loc_name}': {len(results)} readings")

        for r in results:
            param = r.get("parameter", {})
            if isinstance(param, dict):
                param_name = param.get("name", "")
            else:
                param_name = str(param)

            if "pm25" not in param_name.lower() and "pm2.5" not in param_name.lower():
                continue

            all_rows.append({
                "city":     city,
                "location": loc_name,
                "datetime": r.get("period", {}).get("datetimeFrom", {}).get("local", ""),
                "pm25":     r.get("value"),
            })

    if not all_rows:
        print(f"  No PM2.5 readings found for {city}")
        return pd.DataFrame()

    return pd.DataFrame(all_rows)

def fetch_all():
    os.makedirs("data", exist_ok=True)
    all_dfs = []
    for city, coords in CITIES.items():
        df = fetch_city_data(city, coords["lat"], coords["lon"])
        if not df.empty:
            all_dfs.append(df)

    if not all_dfs:
        print("\nNo data fetched for any city.")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv("data/raw_aqi.csv", index=False)
    print(f"\nDone! Saved {len(combined)} rows to data/raw_aqi.csv")
    print(combined.head())

if __name__ == "__main__":
    fetch_all()