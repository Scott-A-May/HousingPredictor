# 03_visualize.py
# Housing Opportunity Predictor - Map + Dashboard
# Folium choropleth map + Plotly interactive dashboard

import pandas as pd
import numpy as np
import folium
from folium.plugins import MarkerCluster
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
import os
import time

print("=" * 55)
print("Housing Opportunity Predictor — Visualizations")
print("=" * 55)

# --- Load Data ---
df = pd.read_csv("data/tracts_scored.csv")
print(f"\nLoaded {len(df):,} scored tracts")

# Ensure geoid is zero-padded 11-digit string
df["geoid"] = df["geoid"].astype(str).str.zfill(11)

os.makedirs("output", exist_ok=True)

# -------------------------------------------------------
# STEP 1: FETCH CENSUS TRACT GEOMETRIES
# -------------------------------------------------------
print("\nStep 1: Fetching tract geometries...")

STATES = {"IL": "17", "MN": "27", "WI": "55", "IA": "19", "MI": "26"}
BATCH_SIZE = 1000

all_features = []
for state_name, fips in STATES.items():
    print(f"  Fetching {state_name}...", end=" ", flush=True)
    state_features = []
    offset = 0
    
    while True:
        params = {
            "where": f"STATE='{fips}'",
            "outFields": "GEOID,STATE,COUNTY,TRACT",
            "outSR": "4326",
            "f": "geojson",
            "returnGeometry": "true",
            "resultOffset": offset,
            "resultRecordCount": BATCH_SIZE,
        }
        try:
            r = requests.get(
                "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/tigerWMS_ACS2024/MapServer/8/query",
                params=params, timeout=60
            )
            features = r.json().get("features", [])
            for feat in features:
                geoid = str(feat.get("properties", {}).get("GEOID", "")).zfill(11)
                feat["properties"]["GEOID"] = geoid
            state_features.extend(features)
            if len(features) < BATCH_SIZE:
                break
            offset += BATCH_SIZE
            time.sleep(0.5)
        except Exception as e:
            print(f"Error at offset {offset}: {e}")
            break

    all_features.extend(state_features)
    print(f"{len(state_features):,} tracts")

geojson_data = {"type": "FeatureCollection", "features": all_features}
print(f"  Total geometry features: {len(all_features):,}")

# -------------------------------------------------------
# STEP 2: FOLIUM CHOROPLETH MAP
# -------------------------------------------------------
print("\nStep 2: Building folium map...")

# Center on region
m = folium.Map(
    location=[44.0, -89.5],
    zoom_start=6,
    tiles="CartoDB positron",
)

# Color scale for tiers
tier_colors = {
    "High Opportunity":      "#2ecc71",
    "Moderate Opportunity":  "#3498db",
    "Below Average":         "#e67e22",
    "Low Opportunity":       "#e74c3c",
}

if geojson_data and len(all_features) > 0:
    # Merge score into a lookup dict keyed by GEOID
    score_lookup = df.set_index("geoid")["opportunity_score"].to_dict()
    tier_lookup  = df.set_index("geoid")["opportunity_tier"].to_dict()

    choropleth = folium.Choropleth(
        geo_data=geojson_data,
        data=df,
        columns=["geoid", "opportunity_score"],
        key_on="feature.properties.GEOID",
        fill_color="RdYlGn",
        fill_opacity=0.7,
        line_opacity=0.1,
        line_weight=0.3,
        legend_name="Housing Opportunity Score (0-100)",
        name="Opportunity Score",
        highlight=True,
    ).add_to(m)

    # Add tooltips
    folium.GeoJsonTooltip(
        fields=["GEOID"],
        aliases=["Tract:"],
        localize=True,
    ).add_to(choropleth.geojson)

else:
    # Fallback: sample of top/bottom tracts as circle markers
    print("  Using marker fallback (no geometry data)...")
    sample = pd.concat([
        df.nlargest(200, "opportunity_score"),
        df.nsmallest(100, "opportunity_score"),
    ]).drop_duplicates()

    # Approximate tract centroids from FIPS (rough state centers)
    state_centers = {
        "17": (40.0, -89.2),  # IL
        "27": (46.4, -94.0),  # MN
        "55": (44.5, -89.5),  # WI
        "19": (42.0, -93.5),  # IA
        "26": (44.3, -85.6),  # MI
    }

    for _, row in sample.iterrows():
        state_fips = str(row["state"]).zfill(2)
        center = state_centers.get(state_fips, (43.0, -89.0))
        # Add small random offset so markers don't stack
        lat = center[0] + np.random.uniform(-2, 2)
        lon = center[1] + np.random.uniform(-2, 2)
        color = tier_colors.get(row["opportunity_tier"], "#888888")
        folium.CircleMarker(
            location=[lat, lon],
            radius=5,
            color=color,
            fill=True,
            fill_opacity=0.7,
            popup=folium.Popup(
                f"<b>Score:</b> {row['opportunity_score']:.1f}<br>"
                f"<b>Tier:</b> {row['opportunity_tier']}<br>"
                f"<b>Income:</b> ${row['median_household_income']:,.0f}<br>"
                f"<b>Home Value:</b> ${row['median_home_value']:,.0f}",
                max_width=200,
            ),
        ).add_to(m)

# Add legend
legend_html = """
<div style="position:fixed; bottom:30px; left:30px; z-index:1000;
     background:white; padding:12px; border-radius:8px;
     border:1px solid #ccc; font-size:13px; font-family:sans-serif;">
  <b>Opportunity Tier</b><br>
  <span style="color:#2ecc71">&#9632;</span> High Opportunity<br>
  <span style="color:#3498db">&#9632;</span> Moderate Opportunity<br>
  <span style="color:#e67e22">&#9632;</span> Below Average<br>
  <span style="color:#e74c3c">&#9632;</span> Low Opportunity
</div>
"""
m.get_root().html.add_child(folium.Element(legend_html))
folium.LayerControl().add_to(m)

map_path = "output/opportunity_map.html"
m.save(map_path)
print(f"  ✓ Saved {map_path}")

# -------------------------------------------------------
# STEP 3: PLOTLY DASHBOARD
# -------------------------------------------------------
print("\nStep 3: Building Plotly dashboard...")

state_name_map = {"17": "IL", "27": "MN", "55": "WI", "19": "IA", "26": "MI"}
df["state_name"] = df["state"].astype(str).str.zfill(2).map(state_name_map)

fig = make_subplots(
    rows=3, cols=2,
    subplot_titles=(
        "Opportunity Score Distribution by State",
        "Tier Breakdown by State",
        "Income vs Opportunity Score",
        "Price-to-Income Ratio vs Score",
        "Top 10 Tracts per State",
        "Feature Importance",
    ),
    vertical_spacing=0.12,
    horizontal_spacing=0.10,
)

STATE_COLORS = {
    "IL": "#3498db",
    "MN": "#2ecc71",
    "WI": "#e67e22",
    "IA": "#9b59b6",
    "MI": "#e74c3c",
}

# --- Chart 1: Box plot - score by state ---
for state in ["IL", "MN", "WI", "IA", "MI"]:
    state_df = df[df["state_name"] == state]
    fig.add_trace(
        go.Box(
            y=state_df["opportunity_score"],
            name=state,
            marker_color=STATE_COLORS[state],
            showlegend=False,
        ),
        row=1, col=1,
    )

# --- Chart 2: Stacked bar - tier by state ---
tier_order = ["High Opportunity", "Moderate Opportunity", "Below Average", "Low Opportunity"]
tier_palette = ["#2ecc71", "#3498db", "#e67e22", "#e74c3c"]

tier_state = (
    df.groupby(["state_name", "opportunity_tier"])
    .size()
    .reset_index(name="count")
)

for tier, color in zip(tier_order, tier_palette):
    tier_data = tier_state[tier_state["opportunity_tier"] == tier]
    fig.add_trace(
        go.Bar(
            x=tier_data["state_name"],
            y=tier_data["count"],
            name=tier,
            marker_color=color,
            showlegend=True,
        ),
        row=1, col=2,
    )

# --- Chart 3: Scatter - income vs score (sampled) ---
sample = df.sample(min(2000, len(df)), random_state=42)
for state in ["IL", "MN", "WI", "IA", "MI"]:
    s = sample[sample["state_name"] == state]
    fig.add_trace(
        go.Scatter(
            x=s["median_household_income"],
            y=s["opportunity_score"],
            mode="markers",
            name=state,
            marker=dict(color=STATE_COLORS[state], size=4, opacity=0.5),
            showlegend=False,
        ),
        row=2, col=1,
    )

# --- Chart 4: Scatter - price-to-income vs score ---
df_pti = df[df["price_to_income"] < df["price_to_income"].quantile(0.99)]
sample2 = df_pti.sample(min(2000, len(df_pti)), random_state=42)
for state in ["IL", "MN", "WI", "IA", "MI"]:
    s = sample2[sample2["state_name"] == state]
    fig.add_trace(
        go.Scatter(
            x=s["price_to_income"],
            y=s["opportunity_score"],
            mode="markers",
            name=state,
            marker=dict(color=STATE_COLORS[state], size=4, opacity=0.5),
            showlegend=False,
        ),
        row=2, col=2,
    )

# --- Chart 5: Top 10 tracts per state (horizontal bar) ---
top10 = (
    df.sort_values("opportunity_score", ascending=False)
    .groupby("state_name")
    .head(10)
)
top10["label"] = top10["NAME"].str.split(",").str[0] + " (" + top10["state_name"] + ")"
top10 = top10.sort_values("opportunity_score", ascending=True)

fig.add_trace(
    go.Bar(
        x=top10["opportunity_score"],
        y=top10["label"],
        orientation="h",
        marker_color=top10["state_name"].map(STATE_COLORS),
        showlegend=False,
        text=top10["opportunity_score"].round(1),
        textposition="outside",
    ),
    row=3, col=1,
)

# --- Chart 6: Feature importance ---
fi = pd.read_csv("data/feature_importance.csv").sort_values("importance")
fig.add_trace(
    go.Bar(
        x=fi["importance"],
        y=fi["feature"],
        orientation="h",
        marker_color="#3498db",
        showlegend=False,
        text=fi["importance"].round(3),
        textposition="outside",
    ),
    row=3, col=2,
)

# --- Layout ---
fig.update_layout(
    title=dict(
        text="Housing Opportunity Predictor — 5-State Region (ACS 2020–2024)",
        font=dict(size=20),
        x=0.5,
    ),
    height=1400,
    barmode="stack",
    template="plotly_white",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.01,
        xanchor="right",
        x=1,
    ),
)

fig.update_xaxes(title_text="Median Household Income ($)", row=2, col=1)
fig.update_yaxes(title_text="Opportunity Score", row=2, col=1)
fig.update_xaxes(title_text="Price-to-Income Ratio", row=2, col=2)
fig.update_xaxes(title_text="Opportunity Score", row=3, col=1)
fig.update_xaxes(title_text="Importance", row=3, col=2)

dashboard_path = "output/opportunity_dashboard.html"
fig.write_html(dashboard_path)
print(f"  ✓ Saved {dashboard_path}")

print(f"\n{'=' * 55}")
print(f"All outputs saved to output/")
print(f"  opportunity_map.html       — Folium choropleth map")
print(f"  opportunity_dashboard.html — Plotly dashboard")
print(f"\nReady for 04_llm_insights.py")