
import argparse
import pandas as pd
import numpy as np
import statsmodels.api as sm

FEATURES = ["Low sugar", "High protein", "Organic", "Spicy", "Family pack", "Single-serve", "New flavors", "Eco packaging"]

def _explode_maxdiff(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        rid = int(r["respondent_id"])
        task_sets = str(r["maxdiff_task_sets"]).split("||")
        bests = str(r["maxdiff_best"]).split("||")
        worsts = str(r["maxdiff_worst"]).split("||")
        for t, (items_s, b, w) in enumerate(zip(task_sets, bests, worsts), start=1):
            items = items_s.split("|")
            for it in items:
                rows.append({
                    "respondent_id": rid,
                    "task": t,
                    "item": it,
                    "chosen_best": 1 if it == b else 0,
                    "chosen_worst": 1 if it == w else 0
                })
    long = pd.DataFrame(rows)
    return long

def fit_mnl_best(long: pd.DataFrame) -> pd.DataFrame:
    # One-vs-rest style: model probability of being "best" using item dummies (toy, not full maxdiff HB)
    X = pd.get_dummies(long["item"], drop_first=False)
    y = long["chosen_best"].astype(int)
    model = sm.Logit(y, X).fit(disp=False)
    coefs = model.params
    imp = coefs - coefs.mean()
    out = pd.DataFrame({"feature": coefs.index, "importance_score": imp.values})
    out = out.sort_values("importance_score", ascending=False).reset_index(drop=True)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.infile)
    long = _explode_maxdiff(df)
    out = fit_mnl_best(long)
    out.to_csv(args.out, index=False)

if __name__ == "__main__":
    main()
