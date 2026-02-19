```md
# Client-Ready Survey Analytics Engagement (MaxDiff + Conjoint)

This project simulates a real client-facing market research engagement end to end — from survey design and data quality validation to advanced analytics and a portfolio recommendation.

It is structured to reflect how a revenue-generating analytics team would take a business question, run a primary research study, and translate the results into a clear commercial decision.

---

## Business outcome

- **98.8% usable sample after QA** → stable, decision-ready dataset  
- **Pack size is the strongest demand driver** → value formats lead preference  
- **High price sensitivity (β = -0.55)** → requires a clear good–better price ladder  
- **Recommended launch:** multipack value tier + low-sugar premium variant  

---

## What this project demonstrates

- Designing a survey to answer a commercial question  
- Enforcing ISO-style data quality and respondent disposition  
- Building shopper segments from behavioral and attitudinal signals  
- Estimating feature importance using MaxDiff  
- Quantifying price and product trade-offs using conjoint  
- Translating outputs into a client-ready portfolio strategy  

This mirrors a typical analytics consulting workflow:
**business problem → research design → QA → modeling → insight → recommendation**

---

## Project structure

```

docs/
survey_design.md                # Sampling plan, questionnaire structure, hypotheses

data/
survey_responses.csv           # Synthetic but realistic survey output

reports/
qa_report.md                   # Respondent QA and disposition
segments.csv                   # Shopper segment assignment
maxdiff_importance.csv         # Feature importance ranking
conjoint_partworths.csv        # Utility estimates

deliverables/
client_story.md                # Executive-ready recommendation

src/
generate_survey_data.py        # Synthetic data generator
qa_checks.py                   # QA and disposition logic
segmentation.py                # KMeans shopper segmentation
maxdiff_model.py               # MaxDiff importance model
conjoint_model.py              # Conjoint utility model

notebooks/
01_data_validation.ipynb
02_survey_analytics.ipynb

````

---

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) Generate synthetic survey data
python -m src.generate_survey_data --out data/survey_responses.csv

# 2) Run QA checks and create a respondent disposition report
python -m src.qa_checks --infile data/survey_responses.csv --out reports/qa_report.md

# 3) Create shopper segments
python -m src.segmentation --infile data/survey_responses.csv --out reports/segments.csv

# 4) Estimate feature importance (MaxDiff)
python -m src.maxdiff_model --infile data/survey_responses.csv --out reports/maxdiff_importance.csv

# 5) Estimate price & product trade-offs (Conjoint)
python -m src.conjoint_model --infile data/survey_responses.csv --out reports/conjoint_partworths.csv
````

---

## Analytical workflow

### 1) Data quality and respondent disposition

Automated checks:

* Speeders
* Straight-lining
* Missingness
* Logic validation

Output: clean, analysis-ready sample with transparent inclusion rules.

---

### 2) Segmentation

K-means clustering on:

* Price sensitivity
* Health orientation
* Novelty seeking
* Household size
* Age

Purpose: identify scalable demand pools and targeting strategy.

---

### 3) MaxDiff — feature prioritization

Measures relative importance of:

* Pack formats
* Health claims
* Flavor innovation
* Sustainability messaging

Key result: **value-oriented formats dominate preference.**

---

### 4) Conjoint — pricing and configuration

Estimates utility for:

* Price
* Pack type
* Claim
* Flavor

Key result: **strong negative price coefficient (β = -0.55)** confirming high price sensitivity and the need for a structured price ladder.

---

## Commercial recommendation

### Portfolio structure

**Value tier (volume driver)**

* Family-size multipack
* Competitive opening price
* Core high-velocity flavors

**Premium tier (margin driver)**

* Low-sugar positioning
* Moderate price premium
* Health-forward placement (online + adjacency)

### Why this works

* Captures both penetration and trade-up
* Reduces launch pricing risk
* Creates a scalable platform for future innovation

---

## How to read the outputs

Start here:

1. `deliverables/client_story.md` → executive-ready recommendation
2. `reports/qa_report.md` → data reliability and disposition
3. `reports/maxdiff_importance.csv` → feature priority
4. `reports/conjoint_partworths.csv` → pricing and configuration logic

---

## Notes

* Data is synthetic but modeled to reflect realistic retail survey behavior.
* Models are intentionally lightweight so the full workflow runs quickly on a laptop.
* The focus is the **decision translation layer**, not model complexity.

---

## Why this project

This POC is designed to show the ability to:

* Own an analytics engagement end to end
* Work with ambiguous business questions
* Apply advanced research methods
* Deliver clear, client-ready recommendations

— which is the core requirement in a client-facing market research analytics role.

```