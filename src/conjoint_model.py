
import argparse
import pandas as pd
import numpy as np
import statsmodels.api as sm

def _parse_tasks(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        rid = int(r["respondent_id"])
        tasks = str(r["conjoint_tasks"]).split("||")
        choices = [int(x) for x in str(r["conjoint_choice"]).split("||")]
        for t, (task_s, chosen_alt) in enumerate(zip(tasks, choices), start=1):
            alts = task_s.split(";")
            for a_idx, a in enumerate(alts, start=1):
                parts = dict([kv.split("=") for kv in a.split(",")])
                rows.append({
                    "respondent_id": rid,
                    "task": t,
                    "alt": a_idx,
                    "choice": 1 if a_idx == chosen_alt else 0,
                    "price": float(parts["price"]),
                    "pack": parts["pack"],
                    "claim": parts["claim"],
                    "flavor": parts["flavor"],
                })
    return pd.DataFrame(rows)

def fit_mnl(long: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({"price": pd.to_numeric(long["price"], errors="coerce")})
    X = pd.concat(
        [
            X,
            pd.get_dummies(long["pack"], prefix="pack", drop_first=True),
            pd.get_dummies(long["claim"], prefix="claim", drop_first=True),
            pd.get_dummies(long["flavor"], prefix="flavor", drop_first=True),
        ],
        axis=1,
    )

    # statsmodels needs numeric dtype
    X = X.fillna(0.0).astype(float)
    y = long["choice"].astype(int).values

    model = sm.Logit(y, X.values).fit(disp=False)
    pw = pd.Series(model.params, index=X.columns).sort_values(ascending=False)

    out = pw.reset_index()
    out.columns = ["attribute_level", "utility"]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.infile)
    long = _parse_tasks(df)
    out = fit_mnl(long)
    out.to_csv(args.out, index=False)

if __name__ == "__main__":
    main()
