# 01_pull_data.py
# Housing Opportunity Predictor - Data Pull
# ACS 5-Year 2020-2024 | Census Tracts | MN, WI, IL, IA, MI

import requests
import pandas as pd
import os
from dotenv import load_dotenv
import time

load_dotenv()
API_KEY = os.getenv("CENSUS_API_KEY")

# --- Configuration ---
YEAR = 2024
BASE_URL = f"https://api.census.gov/data/{YEAR}/acs/acs5"

VARIABLES = {
    "B25077_001E": "median_home_value",
    "B19013_001E": "median_household_income",
    "B25070_010E": "pct_cost_burdened",        # paying 30%+ income on housing
    "B25002_001E": "total_housing_units",
    "B25002_003E": "vacant_units",
    "B01003_001E": "total_population",
    "B25010_001E": "avg_household_size",
    "B26001_001E": "group_quarters_pop",
}

# FIPS codes for 5-state region
STATES = {
    "IL": "17",
    "MN": "27",
    "WI": "55",
    "IA": "19",
    "MI": "26",
}

GQ_THRESHOLD = 0.30  # exclude tracts where 30%+ of pop is in group quarters


def pull_state(state_name, fips):
    """Pull all census tracts for a given state."""
    var_string = "NAME," + ",".join(VARIABLES.keys())
    params = {
        "get": var_string,
        "for": "tract:*",
        "in": f"state:{fips}",
        "key": API_KEY,
    }

    print(f"  Pulling {state_name}...", end=" ")
    response = requests.get(BASE_URL, params=params)

    if response.status_code != 200:
        print(f"ERROR {response.status_code}: {response.text}")
        return None

    data = response.json()
    headers = data[0]
    rows = data[1:]
    df = pd.DataFrame(rows, columns=headers)
    print(f"{len(df):,} tracts retrieved.")
    return df


def clean_and_filter(df):
    """Rename columns, cast types, filter bad tracts."""

    # Rename Census variable codes to readable names
    df = df.rename(columns=VARIABLES)

    # Build GEOID
    df["geoid"] = df["state"] + df["county"] + df["tract"]

    # Keep useful columns
    keep = ["geoid", "NAME", "state", "county", "tract"] + list(VARIABLES.values())
    df = df[keep].copy()

    # Cast numeric columns
    numeric_cols = list(VARIABLES.values())
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Replace Census null sentinels (-666666666, -999999999, etc.)
    sentinel_cols = numeric_cols
    df[sentinel_cols] = df[sentinel_cols].where(df[sentinel_cols] >= 0, other=pd.NA)

    initial_count = len(df)

    # --- Filter 1: Drop tracts with missing core variables ---
    core_vars = [
        "median_home_value",
        "median_household_income",
        "pct_cost_burdened",
        "total_population",
    ]
    df = df.dropna(subset=core_vars)
    after_na = len(df)

    # --- Filter 2: Drop low-population tracts (under 100 people) ---
    df = df[df["total_population"] >= 100]
    after_pop = len(df)

    # --- Filter 3: Flag and exclude high group quarters tracts ---
    df["gq_pct"] = df["group_quarters_pop"] / df["total_population"]
    df_flagged = df[df["gq_pct"] >= GQ_THRESHOLD].copy()
    df = df[df["gq_pct"] < GQ_THRESHOLD].copy()
    after_gq = len(df)

    # --- Filter 4: Vacancy rate (derived) ---
    df["vacancy_rate"] = df["vacant_units"] / df["total_housing_units"]

    print(f"\n  Filtering summary:")
    print(f"    Raw tracts:               {initial_count:>6,}")
    print(f"    After dropping nulls:     {after_na:>6,}")
    print(f"    After pop filter (>=100): {after_pop:>6,}")
    print(f"    After GQ filter (>=30%):  {after_gq:>6,}  ({initial_count - after_gq:,} removed)")
    print(f"    Flagged GQ tracts saved:  {len(df_flagged):>6,}")

    return df, df_flagged


def main():
    print("=" * 55)
    print("Housing Opportunity Predictor — Data Pull")
    print(f"ACS 5-Year {YEAR} | Tracts | IL, MN, WI, IA, MI")
    print("=" * 55)

    if not API_KEY:
        raise ValueError("CENSUS_API_KEY not found in .env file.")

    all_frames = []

    for state_name, fips in STATES.items():
        df = pull_state(state_name, fips)
        if df is not None:
            df["state_name"] = state_name
            all_frames.append(df)
        time.sleep(0.5)  # be polite to the API

    print(f"\nCombining all states...")
    combined = pd.concat(all_frames, ignore_index=True)
    print(f"Total raw tracts: {len(combined):,}")

    print(f"\nCleaning and filtering...")
    clean_df, flagged_df = clean_and_filter(combined)

    # Save outputs
    os.makedirs("data", exist_ok=True)
    clean_df.to_csv("data/tracts_clean.csv", index=False)
    flagged_df.to_csv("data/tracts_flagged_gq.csv", index=False)

    print(f"\n✓ Saved data/tracts_clean.csv       ({len(clean_df):,} tracts)")
    print(f"✓ Saved data/tracts_flagged_gq.csv  ({len(flagged_df):,} flagged tracts)")
    print(f"\nReady for 02_score_and_model.py")


if __name__ == "__main__":
    main()