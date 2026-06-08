# Housing Opportunity Predictor

Identifies where affordable housing opportunity zones might exist across the Upper Midwest using Census data and machine learning.

## Overview

This project pulls 2020–2024 ACS 5-Year Estimates (released January 29, 2026) from the U.S. Census Bureau API for five Upper Midwest states (MN, WI, IL, IA, MI), scores census tracts using a weighted opportunity model, applies machine learning to identify high-potential zones, and generates interactive visualizations with AI-powered plain-language insights.

## Data Source

- **Dataset:** American Community Survey (ACS) 5-Year Estimates
- **Vintage:** 2020–2024
- **Released:** January 29, 2026
- **Source:** U.S. Census Bureau API
- **Variables:**
  - Median home value
  - Median household income
  - Percent cost burdened (paying 30%+ of income on housing)
  - Total housing units
  - Vacant units
  - Total population
  - Average household size
  - Group quarters population

## Opportunity Score Methodology

Each census tract is scored 0–100 using a weighted composite of four components:

| Component | Weight | Direction |
|---|---|---|
| Price-to-income ratio | 35% | Lower is better |
| Cost burden rate | 30% | Lower is better |
| Median household income | 20% | Higher is better |
| Vacancy rate | 15% | Lower is better |

All components are scaled 0–1 using Min-Max normalization before weighting.

## Features

- Pulls live data from the U.S. Census Bureau API
- Scores and ranks census tracts across multiple affordability and opportunity metrics
- Trains a Random Forest Regressor to predict opportunity scores
- Generates interactive maps and dashboards using Plotly
- Produces AI-powered insights in both technical and plain-language formats

## Model Performance

- **Algorithm:** Random Forest Regressor (scikit-learn)
- **R² Score:** 0.98
- **Note:** Model was trained and scored on the same dataset; R² reflects fit rather than out-of-sample predictive accuracy

## Project Structure

HousingPredictor/
├── 01_pull_data.py          # Pulls Census API data
├── 02_score_and_model.py    # Scores tracts and trains ML model
├── 03_visualize.py          # Builds interactive dashboard and map
├── 04_llm_insights.py       # Generates technical AI insights
├── 05_layman_insights.py    # Generates plain-language AI insights
├── data/                    # Processed Census data outputs
└── requirements.txt         # Python dependencies

## Technologies Used

- Python 3.14
- pandas, scikit-learn
- Random Forest Regressor (scikit-learn) for opportunity score prediction
- Plotly, Folium
- U.S. Census Bureau API
- Anthropic Claude API

## Setup

1. Clone the repo
2. Install dependencies: `pip install -r requirements.txt`
3. Add your API keys to a `.env` file:
  CENSUS_API_KEY=your_key_here
  ANTHROPIC_API_KEY=your_key_here

4. Run scripts in order: `01_pull_data.py` through `05_layman_insights.py`

## Author

Scott A. May | [GitHub](https://github.com/Scott-A-May)
