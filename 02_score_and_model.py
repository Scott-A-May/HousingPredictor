# 02_score_and_model.py
# Housing Opportunity Predictor - Scoring & Model
# Builds opportunity score, trains Random Forest, ranks tracts

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import os

# --- Load Data ---
print("=" * 55)
print("Housing Opportunity Predictor — Scoring & Model")
print("=" * 55)

df = pd.read_csv("data/tracts_clean.csv")
print(f"\nLoaded {len(df):,} clean tracts\n")

# -------------------------------------------------------
# STEP 1: DERIVED FEATURES
# -------------------------------------------------------
print("Step 1: Engineering features...")

# Price-to-income ratio (lower = more affordable)
df["price_to_income"] = df["median_home_value"] / df["median_household_income"]

# Vacancy rate (already calculated in pull, recalc to be safe)
df["vacancy_rate"] = df["vacant_units"] / df["total_housing_units"]

# Clip vacancy rate to 0-1 range (handles any data edge cases)
df["vacancy_rate"] = df["vacancy_rate"].clip(0, 1)

# Cost burden already a percentage — normalize to 0-1
df["cost_burden_rate"] = df["pct_cost_burdened"] / 100

print(f"  Features engineered: price_to_income, vacancy_rate, cost_burden_rate")

# -------------------------------------------------------
# STEP 2: OPPORTUNITY SCORE
# Composite score ranking tracts by housing opportunity.
# Higher score = better opportunity (affordable, low burden,
# reasonable vacancy, decent income base)
# -------------------------------------------------------
print("\nStep 2: Building opportunity score...")

scaler = MinMaxScaler()

# Components to include in score
# For "opportunity": lower price-to-income = better (invert)
#                    lower cost burden = better (invert)
#                    moderate vacancy = better (invert high vacancy)
#                    higher income = better

score_inputs = df[[
    "price_to_income",
    "cost_burden_rate",
    "vacancy_rate",
    "median_household_income",
]].copy()

# Drop rows with any nulls in score inputs
score_inputs = score_inputs.dropna()
df = df.loc[score_inputs.index].copy()

# Scale all to 0-1
scaled = scaler.fit_transform(score_inputs)
scaled_df = pd.DataFrame(scaled, columns=score_inputs.columns, index=score_inputs.index)

# Invert components where lower = better
scaled_df["price_to_income_inv"]  = 1 - scaled_df["price_to_income"]
scaled_df["cost_burden_inv"]      = 1 - scaled_df["cost_burden_rate"]
scaled_df["vacancy_inv"]          = 1 - scaled_df["vacancy_rate"]
scaled_df["income_scaled"]        = scaled_df["median_household_income"]

# Weighted composite score
# Weights reflect housing opportunity priorities
weights = {
    "price_to_income_inv": 0.35,   # affordability is primary
    "cost_burden_inv":     0.30,   # cost burden is key livability factor
    "income_scaled":       0.20,   # income base matters
    "vacancy_inv":         0.15,   # vacancy proxy for demand/stability
}

df["opportunity_score"] = sum(
    scaled_df[col] * weight for col, weight in weights.items()
)

# Scale final score to 0-100
df["opportunity_score"] = (
    (df["opportunity_score"] - df["opportunity_score"].min()) /
    (df["opportunity_score"].max() - df["opportunity_score"].min()) * 100
).round(1)

# Rank tracts (1 = highest opportunity)
df["opportunity_rank"] = df["opportunity_score"].rank(ascending=False).astype(int)

print(f"  Opportunity scores calculated (0-100 scale)")
print(f"  Score range: {df['opportunity_score'].min():.1f} – {df['opportunity_score'].max():.1f}")
print(f"  Mean score:  {df['opportunity_score'].mean():.1f}")

# -------------------------------------------------------
# STEP 3: RANDOM FOREST MODEL
# Predicts opportunity score from housing features.
# This lets us understand feature importance and
# score hypothetical tracts with partial data.
# -------------------------------------------------------
print("\nStep 3: Training Random Forest model...")

FEATURES = [
    "median_household_income",
    "median_home_value",
    "pct_cost_burdened",
    "vacancy_rate",
    "avg_household_size",
    "price_to_income",
    "cost_burden_rate",
]

TARGET = "opportunity_score"

model_df = df[FEATURES + [TARGET]].dropna()

X = model_df[FEATURES]
y = model_df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"  R² Score:  {r2:.4f}  (1.0 = perfect)")
print(f"  MAE:       {mae:.2f} points (on 0-100 scale)")

# Feature importance
importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": rf.feature_importances_,
}).sort_values("importance", ascending=False)

print(f"\n  Feature Importance:")
for _, row in importance_df.iterrows():
    bar = "█" * int(row["importance"] * 40)
    print(f"    {row['feature']:<28} {bar} {row['importance']:.3f}")

# -------------------------------------------------------
# STEP 4: TIER LABELS
# -------------------------------------------------------
print("\nStep 4: Assigning opportunity tiers...")

def assign_tier(score):
    if score >= 75:   return "High Opportunity"
    elif score >= 50: return "Moderate Opportunity"
    elif score >= 25: return "Below Average"
    else:             return "Low Opportunity"

df["opportunity_tier"] = df["opportunity_score"].apply(assign_tier)

tier_counts = df["opportunity_tier"].value_counts()
print(f"\n  Tier distribution:")
for tier, count in tier_counts.items():
    pct = count / len(df) * 100
    print(f"    {tier:<25} {count:>5,}  ({pct:.1f}%)")

# -------------------------------------------------------
# STEP 5: SAVE OUTPUTS
# -------------------------------------------------------
print("\nStep 5: Saving outputs...")

# Full scored dataset
df.to_csv("data/tracts_scored.csv", index=False)

# Top tracts per state (for dashboard highlights)
df["state_name"] = df["state"].astype(str).str.zfill(2).map({
    "17": "IL", "27": "MN", "55": "WI", "19": "IA", "26": "MI"
})
top_tracts = (
    df.sort_values("opportunity_score", ascending=False)
    .groupby("state_name")
    .head(20)
    .sort_values(["state_name", "opportunity_score"], ascending=[True, False])
)
top_tracts.to_csv("data/tracts_top_by_state.csv", index=False)

# Feature importance
importance_df.to_csv("data/feature_importance.csv", index=False)

print(f"  ✓ data/tracts_scored.csv         ({len(df):,} tracts)")
print(f"  ✓ data/tracts_top_by_state.csv   ({len(top_tracts):,} top tracts)")
print(f"  ✓ data/feature_importance.csv")
print(f"\nReady for 03_visualize.py")