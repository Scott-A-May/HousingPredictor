# 05_layman_insights.py
# Housing Opportunity Predictor - Plain Language Summary
# Condenses technical findings into accessible language for general audiences

import pandas as pd
import anthropic
import os
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

print("=" * 55)
print("Housing Opportunity Predictor — Plain Language Summary")
print("=" * 55)

# --- Load Data ---
df = pd.read_csv("data/tracts_scored.csv")
df["state_name"] = df["state"].astype(str).str.zfill(2).map({
    "17": "IL", "27": "MN", "55": "WI", "19": "IA", "26": "MI"
})

# Urban-rural proxy (same as script 4)
pop_75 = df["total_population"].quantile(0.75)
pop_25 = df["total_population"].quantile(0.25)
vac_75 = df["vacancy_rate"].quantile(0.75)

def classify_urban_rural(row):
    if row["total_population"] >= pop_75 and row["vacancy_rate"] <= vac_75:
        return "Urban"
    elif row["total_population"] <= pop_25 and row["vacancy_rate"] >= vac_75:
        return "Rural"
    else:
        return "Suburban/Mixed"

df["urban_rural"] = df.apply(classify_urban_rural, axis=1)

print(f"Loaded {len(df):,} scored tracts\n")

# --- Key stats for prompts ---
high_opp = df[df["opportunity_tier"] == "High Opportunity"]
low_opp  = df[df["opportunity_tier"] == "Low Opportunity"]
best_state = df.groupby("state_name")["opportunity_score"].mean().idxmax()
worst_state = df.groupby("state_name")["opportunity_score"].mean().idxmin()
median_income = df["median_household_income"].median()
median_home = df["median_home_value"].median()
median_pti = df["price_to_income"].median()
urban_score = df[df["urban_rural"]=="Urban"]["opportunity_score"].mean()
rural_score = df[df["urban_rural"]=="Rural"]["opportunity_score"].mean()
suburban_score = df[df["urban_rural"]=="Suburban/Mixed"]["opportunity_score"].mean()

stats = {
    "total_tracts": len(df),
    "high_opportunity_tracts": len(high_opp),
    "low_opportunity_tracts": len(low_opp),
    "best_performing_state": best_state,
    "worst_performing_state": worst_state,
    "median_household_income": round(median_income),
    "median_home_value": round(median_home),
    "median_price_to_income_ratio": round(median_pti, 1),
    "urban_avg_score": round(urban_score, 1),
    "rural_avg_score": round(rural_score, 1),
    "suburban_avg_score": round(suburban_score, 1),
    "pct_cost_burdened_avg": round(df["pct_cost_burdened"].mean(), 1),
    "gq_tracts_excluded": 446,
}

# --- LLM Call ---
print("Calling Anthropic API...")
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """You write about housing and economics for a general audience — 
think local newspaper or community newsletter. No jargon. No technical terms without 
explanation. Use plain conversational language. Be warm, direct, and specific with 
numbers. Avoid bullet points — write in natural flowing paragraphs. 
Your goal is to help an ordinary person understand what the data means for their 
community and their family."""

prompt = f"""Take these housing research findings about the Midwest and rewrite them 
as a plain-language article that any adult could understand. 

Key findings:
- We analyzed {stats['total_tracts']:,} neighborhoods across Illinois, Minnesota, 
  Wisconsin, Iowa, and Michigan
- We scored each neighborhood on "housing opportunity" — a measure of how affordable 
  and accessible housing is relative to local incomes
- {stats['high_opportunity_tracts']:,} neighborhoods scored as High Opportunity; 
  only {stats['low_opportunity_tracts']} scored as Low Opportunity
- The typical household income across these neighborhoods is ${stats['median_household_income']:,}
- The typical home value is ${stats['median_home_value']:,}
- That means the typical home costs {stats['median_price_to_income_ratio']}x the 
  typical annual income — financial advisors usually recommend staying under 3x
- On average {stats['pct_cost_burdened_avg']}% of renters and owners pay more than 
  30% of their income on housing — the federal threshold for being "cost burdened"
- {stats['best_performing_state']} has the best housing opportunity scores on average
- {stats['worst_performing_state']} has the most challenging housing conditions
- Urban neighborhoods score {stats['urban_avg_score']} on average vs rural at 
  {stats['rural_avg_score']} and suburban at {stats['suburban_avg_score']}
- We excluded {stats['gq_tracts_excluded']} neighborhoods dominated by prisons, 
  college dorms, or military bases because they skew the numbers

Write 5 sections with friendly plain-language headers:
1. What We Did (explain the research simply)
2. What We Found (the big picture)
3. Where Is Housing Most Affordable? (geographic patterns)
4. City vs Suburb vs Small Town (urban-rural dynamics in plain terms)
5. What This Means For You (practical takeaways for families)
6. What This Study Does NOT Tell Us (honest limitations — what the data can't answer, 
   what it might get wrong, and why you shouldn't use it alone to make major decisions)

Each section should be 2-3 paragraphs. Use real numbers throughout. 
Write as if explaining to a neighbor, not a policy committee."""

print("  Generating plain language summary...", end=" ", flush=True)
message = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=2500,
    messages=[{"role": "user", "content": prompt}],
    system=SYSTEM_PROMPT,
)
content = message.content[0].text
print("done")

# --- Build HTML ---
print("Building HTML page...")

def parse_sections(text):
    """Parse numbered sections into header + body pairs."""
    import re
    sections = []
    # Split on lines that look like section headers
    parts = re.split(r'\n(?=\d+\.\s+|\*\*\d+\.)', text)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        lines = part.split('\n', 1)
        header = lines[0].strip().lstrip('0123456789.*# ').strip()
        body = lines[1].strip() if len(lines) > 1 else ""
        paragraphs = [p.strip() for p in body.split('\n\n') if p.strip()]
        if header and paragraphs:
            sections.append((header, paragraphs))
    return sections

sections = parse_sections(content)

# Fallback if parsing fails
if not sections:
    sections = [("Summary", [p.strip() for p in content.split('\n\n') if p.strip()])]

icons = ["🔍", "📊", "🏡", "🏙️", "💡"]
colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6", "#1abc9c"]

generated_date = datetime.now().strftime("%B %d, %Y")

section_html = ""
for i, (header, paragraphs) in enumerate(sections):
    color = colors[i % len(colors)]
    icon = icons[i % len(icons)]
    paras = "".join(f"<p>{p}</p>" for p in paragraphs)
    section_html += f"""
    <div class="section-card" style="border-left-color:{color}">
        <h2>{icon} {header}</h2>
        {paras}
    </div>"""

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Housing in the Midwest — What the Numbers Tell Us</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: #f0f4f8;
    color: #2d3748;
    line-height: 1.8;
  }}
  header {{
    background: linear-gradient(135deg, #1a365d, #2b6cb0);
    color: white;
    padding: 50px 20px;
    text-align: center;
  }}
  header h1 {{
    font-size: 2.2rem;
    margin-bottom: 10px;
    max-width: 700px;
    margin-left: auto;
    margin-right: auto;
  }}
  header p {{ opacity: 0.85; font-size: 1.05rem; }}
  .subtitle {{
    font-size: 0.9rem;
    opacity: 0.7;
    margin-top: 10px;
  }}
  .container {{
    max-width: 780px;
    margin: 0 auto;
    padding: 40px 20px;
  }}
  .intro-box {{
    background: white;
    border-radius: 12px;
    padding: 24px 28px;
    margin-bottom: 28px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    font-size: 1.05rem;
    color: #4a5568;
    border-top: 4px solid #2b6cb0;
  }}
  .stats-row {{
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    margin-bottom: 32px;
  }}
  .stat {{
    background: white;
    border-radius: 10px;
    padding: 18px 16px;
    flex: 1;
    min-width: 130px;
    text-align: center;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
  }}
  .stat .number {{ font-size: 1.6rem; font-weight: 700; color: #2b6cb0; }}
  .stat .label {{ font-size: 0.78rem; color: #718096; margin-top: 4px; line-height: 1.3; }}
  .section-card {{
    background: white;
    border-radius: 12px;
    padding: 30px 32px;
    margin-bottom: 24px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.07);
    border-left: 4px solid #3498db;
  }}
  .section-card h2 {{
    font-size: 1.2rem;
    margin-bottom: 16px;
    color: #1a365d;
  }}
  .section-card p {{
    margin-bottom: 14px;
    font-size: 0.98rem;
    color: #4a5568;
  }}
  .section-card p:last-child {{ margin-bottom: 0; }}
  .note {{
    background: #ebf8ff;
    border: 1px solid #bee3f8;
    border-radius: 8px;
    padding: 14px 18px;
    font-size: 0.85rem;
    color: #2c5282;
    margin-bottom: 28px;
  }}
  footer {{
    text-align: center;
    padding: 30px;
    color: #a0aec0;
    font-size: 0.82rem;
  }}
</style>
</head>
<body>

<header>
  <h1>Housing in the Midwest: What the Numbers Tell Us</h1>
  <p>A plain-language look at housing opportunity across Illinois, Minnesota, Wisconsin, Iowa & Michigan</p>
  <p class="subtitle">Based on U.S. Census data · {stats['total_tracts']:,} neighborhoods analyzed · {generated_date}</p>
</header>

<div class="container">

  <div class="intro-box">
    This report summarizes findings from a housing opportunity analysis of nearly 
    10,000 neighborhoods across five Midwest states. We've translated the technical 
    findings into plain language so anyone can understand what the data means for 
    their community.
  </div>

  <div class="stats-row">
    <div class="stat">
      <div class="number">{stats['total_tracts']:,}</div>
      <div class="label">Neighborhoods Analyzed</div>
    </div>
    <div class="stat">
      <div class="number">${stats['median_household_income']//1000}k</div>
      <div class="label">Typical Household Income</div>
    </div>
    <div class="stat">
      <div class="number">${stats['median_home_value']//1000}k</div>
      <div class="label">Typical Home Value</div>
    </div>
    <div class="stat">
      <div class="number">{stats['pct_cost_burdened_avg']}%</div>
      <div class="label">Pay 30%+ of Income on Housing</div>
    </div>
    <div class="stat">
      <div class="number">{stats['median_price_to_income_ratio']}x</div>
      <div class="label">Home Price vs Income Ratio</div>
    </div>
  </div>

  <div class="note">
    💡 <strong>Note on methodology:</strong> We excluded {stats['gq_tracts_excluded']} 
    neighborhoods dominated by prisons, college dorms, or military bases — 
    these skew income and housing data in ways that don't reflect real housing markets.
  </div>

  {section_html}

</div>

<footer>
  Data: U.S. Census Bureau, American Community Survey 2020–2024 5-Year Estimates ·
  Analysis by Scott May · AI-assisted plain language summary via Anthropic Claude API
</footer>

</body>
</html>"""

output_path = "output/opportunity_insights_layman.html"
with open(output_path, "w", encoding="utf-8") as f:
    f.write(html)

print(f"  ✓ Saved {output_path}")
print(f"\nDone. Open with:")
print(f"  start {output_path}")