# 04_llm_insights.py
# Housing Opportunity Predictor - LLM Insights
# Uses Anthropic API to generate plain-language analysis
# Covers: regional narrative, top/bottom tracts, outliers, urban-rural dynamics

import pandas as pd
import numpy as np
import anthropic
import json
import os
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

print("=" * 55)
print("Housing Opportunity Predictor — LLM Insights")
print("=" * 55)

# --- Load Data ---
df = pd.read_csv("data/tracts_scored.csv")
df["state_name"] = df["state"].astype(str).str.zfill(2).map({
    "17": "IL", "27": "MN", "55": "WI", "19": "IA", "26": "MI"
})
print(f"\nLoaded {len(df):,} scored tracts")

# -------------------------------------------------------
# STEP 1: BUILD URBAN-RURAL PROXY
# Uses population density proxy: tracts with high population
# and low vacancy skew urban; high vacancy + low population skew rural
# -------------------------------------------------------
print("\nStep 1: Classifying urban-rural proxy...")

# Percentile-based classification
pop_75  = df["total_population"].quantile(0.75)
pop_25  = df["total_population"].quantile(0.25)
vac_75  = df["vacancy_rate"].quantile(0.75)

def classify_urban_rural(row):
    if row["total_population"] >= pop_75 and row["vacancy_rate"] <= vac_75:
        return "Urban"
    elif row["total_population"] <= pop_25 and row["vacancy_rate"] >= vac_75:
        return "Rural"
    else:
        return "Suburban/Mixed"

df["urban_rural"] = df.apply(classify_urban_rural, axis=1)

ur_counts = df["urban_rural"].value_counts()
print(f"  Urban:          {ur_counts.get('Urban', 0):>5,}")
print(f"  Suburban/Mixed: {ur_counts.get('Suburban/Mixed', 0):>5,}")
print(f"  Rural:          {ur_counts.get('Rural', 0):>5,}")

# -------------------------------------------------------
# STEP 2: BUILD DATA SUMMARIES FOR LLM PROMPTS
# Keep summaries compact — we're paying per token
# -------------------------------------------------------
print("\nStep 2: Building data summaries...")

# Regional overview
regional = {
    "total_tracts": len(df),
    "states": ["IL", "MN", "WI", "IA", "MI"],
    "score_mean": round(df["opportunity_score"].mean(), 1),
    "score_median": round(df["opportunity_score"].median(), 1),
    "tier_distribution": df["opportunity_tier"].value_counts().to_dict(),
    "urban_rural_distribution": df["urban_rural"].value_counts().to_dict(),
    "by_state": df.groupby("state_name").agg(
        mean_score=("opportunity_score", "mean"),
        median_income=("median_household_income", "median"),
        median_home_value=("median_home_value", "median"),
        mean_cost_burden=("pct_cost_burdened", "mean"),
        tract_count=("geoid", "count"),
    ).round(1).to_dict(),
}

# Top 5 and bottom 5 per state
def state_extremes(state):
    s = df[df["state_name"] == state].copy()
    top5 = s.nlargest(5, "opportunity_score")[
        ["NAME", "opportunity_score", "median_household_income",
         "median_home_value", "pct_cost_burdened", "urban_rural"]
    ].to_dict("records")
    bot5 = s.nsmallest(5, "opportunity_score")[
        ["NAME", "opportunity_score", "median_household_income",
         "median_home_value", "pct_cost_burdened", "urban_rural"]
    ].to_dict("records")
    return {"top5": top5, "bottom5": bot5}

state_extremes_data = {s: state_extremes(s) for s in ["IL", "MN", "WI", "IA", "MI"]}

# Outlier detection
# High score but very low population (may not be actionable)
low_pop_high_score = df[
    (df["opportunity_score"] >= 75) &
    (df["total_population"] < df["total_population"].quantile(0.10))
][["NAME", "state_name", "opportunity_score", "total_population",
   "median_household_income", "urban_rural"]].nlargest(10, "opportunity_score").to_dict("records")

# High income but high cost burden (wealthy-stressed tracts)
wealthy_stressed = df[
    (df["median_household_income"] >= df["median_household_income"].quantile(0.75)) &
    (df["pct_cost_burdened"] >= df["pct_cost_burdened"].quantile(0.75))
][["NAME", "state_name", "opportunity_score", "median_household_income",
   "pct_cost_burdened", "urban_rural"]].nlargest(10, "median_household_income").to_dict("records")

# Urban-rural score comparison
ur_summary = df.groupby("urban_rural").agg(
    mean_score=("opportunity_score", "mean"),
    mean_income=("median_household_income", "mean"),
    mean_home_value=("median_home_value", "mean"),
    mean_cost_burden=("pct_cost_burdened", "mean"),
    mean_vacancy=("vacancy_rate", "mean"),
    count=("geoid", "count"),
).round(2).to_dict()

print("  Summaries built.")

# -------------------------------------------------------
# STEP 3: LLM API CALLS
# -------------------------------------------------------
print("\nStep 3: Calling Anthropic API for insights...")

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """You are a senior housing policy analyst with expertise in 
urban planning, housing affordability, and regional economics. 
You analyze Census data to produce clear, insightful commentary for 
policymakers, researchers, and real estate professionals.
Write in a professional but accessible tone. Be specific — cite actual 
numbers from the data. Avoid generic statements. Each insight should 
teach the reader something non-obvious."""

def call_llm(prompt, max_tokens=1200):
    """Call Claude API and return text response."""
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
        system=SYSTEM_PROMPT,
    )
    return message.content[0].text

insights = {}

# --- Insight 1: Regional Narrative ---
print("  Generating regional narrative...", end=" ", flush=True)
prompt1 = f"""Analyze this housing opportunity data for a 5-state Midwest region 
(IL, MN, WI, IA, MI) and write a 3-4 paragraph regional narrative.

Data summary:
{json.dumps(regional, indent=2)}

Cover: overall opportunity landscape, which states perform best/worst and why, 
key affordability patterns, and what this means for housing policy in the region.
Be specific with numbers."""

insights["regional_narrative"] = call_llm(prompt1, max_tokens=1200)
print("done")

# --- Insight 2: Top/Bottom Tracts per State ---
print("  Generating state-level insights...", end=" ", flush=True)
prompt2 = f"""Analyze the top and bottom performing census tracts for housing 
opportunity across these 5 Midwest states. 

Data:
{json.dumps(state_extremes_data, indent=2)}

For each state write 2-3 sentences: what characterizes the high-opportunity tracts, 
what's driving low scores in the bottom tracts, and any notable patterns.
Format as: State name on its own line, then the analysis."""

insights["state_summaries"] = call_llm(prompt2, max_tokens=1400)
print("done")

# --- Insight 3: Outlier Analysis ---
print("  Generating outlier analysis...", end=" ", flush=True)
prompt3 = f"""Identify and explain notable outlier patterns in this housing data.

Low-population but high-opportunity tracts (may be misleading):
{json.dumps(low_pop_high_score, indent=2)}

High-income but high-cost-burden tracts (wealthy but housing-stressed):
{json.dumps(wealthy_stressed, indent=2)}

Write 2-3 paragraphs explaining what these outliers reveal about housing markets, 
why they matter for analysis, and what caution they suggest for policymakers 
or investors using opportunity scores."""

insights["outlier_analysis"] = call_llm(prompt3, max_tokens=1100)
print("done")

# --- Insight 4: Urban-Rural Dynamics ---
print("  Generating urban-rural analysis...", end=" ", flush=True)
prompt4 = f"""Analyze the urban-rural housing opportunity divide in this 5-state 
Midwest region.

Urban-Rural summary statistics:
{json.dumps(ur_summary, indent=2)}

Urban-rural classification method: tracts classified as Urban (high population, 
low vacancy), Rural (low population, high vacancy), or Suburban/Mixed.

Write 3 paragraphs covering: how opportunity scores differ across the urban-rural 
spectrum, the affordability paradox (rural may be cheap but incomes are lower), 
and what the data suggests about housing opportunity for working families in 
rural vs urban Midwest communities."""

insights["urban_rural"] = call_llm(prompt4, max_tokens=1100)
print("done")

# -------------------------------------------------------
# STEP 4: BUILD HTML INSIGHTS PAGE
# -------------------------------------------------------
print("\nStep 4: Building insights HTML page...")

def format_paragraphs(text):
    """Convert plain text paragraphs to HTML."""
    paragraphs = [p.strip() for p in text.strip().split("\n\n") if p.strip()]
    return "".join(f"<p>{p}</p>" for p in paragraphs)

def format_state_summaries(text):
    """Format state summaries with state headers."""
    lines = text.strip().split("\n")
    html = ""
    states = ["IL", "MN", "WI", "IA", "MI"]
    buffer = []
    current_state = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        matched = next((s for s in states if line.startswith(s)), None)
        if matched:
            if current_state and buffer:
                html += f'<div class="state-block"><h3>{current_state}</h3><p>{" ".join(buffer)}</p></div>'
            current_state = matched
            buffer = []
        else:
            buffer.append(line)
    if current_state and buffer:
        html += f'<div class="state-block"><h3>{current_state}</h3><p>{" ".join(buffer)}</p></div>'
    return html if html else format_paragraphs(text)

generated_date = datetime.now().strftime("%B %d, %Y")

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Housing Opportunity Insights — 5-State Midwest Region</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #f4f6f9;
    color: #2c3e50;
    line-height: 1.7;
  }}
  header {{
    background: linear-gradient(135deg, #2c3e50, #3498db);
    color: white;
    padding: 40px;
    text-align: center;
  }}
  header h1 {{ font-size: 2rem; margin-bottom: 8px; }}
  header p {{ opacity: 0.85; font-size: 1rem; }}
  .badge {{
    display: inline-block;
    background: rgba(255,255,255,0.2);
    border: 1px solid rgba(255,255,255,0.4);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.8rem;
    margin-top: 10px;
  }}
  .container {{ max-width: 900px; margin: 0 auto; padding: 40px 20px; }}
  .stats-bar {{
    display: flex;
    gap: 16px;
    flex-wrap: wrap;
    margin-bottom: 40px;
  }}
  .stat {{
    background: white;
    border-radius: 10px;
    padding: 16px 24px;
    flex: 1;
    min-width: 140px;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
  }}
  .stat .number {{ font-size: 1.8rem; font-weight: 700; color: #3498db; }}
  .stat .label {{ font-size: 0.8rem; color: #7f8c8d; margin-top: 4px; }}
  .insight-card {{
    background: white;
    border-radius: 12px;
    padding: 32px;
    margin-bottom: 28px;
    box-shadow: 0 2px 12px rgba(0,0,0,0.07);
    border-left: 4px solid #3498db;
  }}
  .insight-card.green  {{ border-left-color: #2ecc71; }}
  .insight-card.orange {{ border-left-color: #e67e22; }}
  .insight-card.purple {{ border-left-color: #9b59b6; }}
  .insight-card h2 {{
    font-size: 1.25rem;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .insight-card p {{ margin-bottom: 14px; font-size: 0.97rem; }}
  .insight-card p:last-child {{ margin-bottom: 0; }}
  .state-block {{
    background: #f8f9fa;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 12px;
  }}
  .state-block h3 {{
    font-size: 1rem;
    color: #3498db;
    margin-bottom: 6px;
  }}
  .state-block p {{ margin: 0; font-size: 0.95rem; }}
  .ai-badge {{
    font-size: 0.72rem;
    background: #eaf4ff;
    color: #3498db;
    border: 1px solid #bee3f8;
    border-radius: 12px;
    padding: 2px 10px;
    font-weight: 600;
    letter-spacing: 0.03em;
  }}
  footer {{
    text-align: center;
    padding: 30px;
    color: #95a5a6;
    font-size: 0.85rem;
  }}
</style>
</head>
<body>

<header>
  <h1>Housing Opportunity Insights</h1>
  <p>5-State Midwest Region · ACS 2020–2024 · {len(df):,} Census Tracts</p>
  <div class="badge">AI-Generated Analysis · {generated_date}</div>
</header>

<div class="container">

  <div class="stats-bar">
    <div class="stat"><div class="number">{len(df):,}</div><div class="label">Tracts Analyzed</div></div>
    <div class="stat"><div class="number">{regional['score_mean']}</div><div class="label">Mean Opp. Score</div></div>
    <div class="stat"><div class="number">{df[df['opportunity_tier']=='High Opportunity'].shape[0]:,}</div><div class="label">High Opp. Tracts</div></div>
    <div class="stat"><div class="number">446</div><div class="label">GQ Tracts Excluded</div></div>
    <div class="stat"><div class="number">5</div><div class="label">States</div></div>
  </div>

  <div class="insight-card">
    <h2>🗺️ Regional Overview <span class="ai-badge">AI Analysis</span></h2>
    {format_paragraphs(insights['regional_narrative'])}
  </div>

  <div class="insight-card green">
    <h2>📊 State-by-State Summary <span class="ai-badge">AI Analysis</span></h2>
    {format_state_summaries(insights['state_summaries'])}
  </div>

  <div class="insight-card orange">
    <h2>⚠️ Outlier Tracts <span class="ai-badge">AI Analysis</span></h2>
    {format_paragraphs(insights['outlier_analysis'])}
  </div>

  <div class="insight-card purple">
    <h2>🏘️ Urban-Rural Dynamics <span class="ai-badge">AI Analysis</span></h2>
    {format_paragraphs(insights['urban_rural'])}
  </div>

</div>

<footer>
  Analysis generated using ACS 2020–2024 5-Year Estimates · 
  Group quarters tracts excluded · 
  Opportunity score: weighted composite of income, cost burden, vacancy, and price-to-income ratio ·
  AI insights generated via Anthropic Claude API
</footer>

</body>
</html>"""

insights_path = "output/opportunity_insights.html"
with open(insights_path, "w", encoding="utf-8") as f:
    f.write(html)

print(f"  ✓ Saved {insights_path}")
print(f"\n{'=' * 55}")
print(f"Project complete. Output files:")
print(f"  output/opportunity_map.html")
print(f"  output/opportunity_dashboard.html")
print(f"  output/opportunity_insights.html")