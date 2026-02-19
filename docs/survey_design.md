# Survey design (POC)

## Business question
Which product features and price points should we prioritize for a new private-label snack line to maximize adoption and margin?

## Target audience
US grocery shoppers, ages 18–65, who buy snacks at least 2x per month.

## Sampling plan (POC)
- Target n=600 completes (synthetic in this repo)
- Quotas: age (18–34 / 35–49 / 50–65), gender, income bands
- Weighting plan: raking to match census-style marginals (optional extension)

## Questionnaire outline
1. Screener + shopping behavior
2. Brand affinity + price sensitivity
3. **MaxDiff**: feature importance (8 features, 8 tasks/respondent)
4. **Conjoint**: choice-based trade-offs (price x pack size x flavor x health claim)
5. Outcomes: purchase intent, NPS, open-end (optional)

## Hypotheses
- H1: Price sensitivity is the strongest driver of choice.
- H2: Health claims matter more for higher-income segments.
- H3: A "value pack" configuration wins among large households.

## Analysis plan
- QA (speeders, straight-liners, missingness, logic checks)
- Segmentation (k-means on standardized behavior + attitudes)
- MaxDiff importance (MNL; HB is an extension)
- Conjoint part-worths (conditional logit; simulate market shares)
- Client story: recommendation + next steps
