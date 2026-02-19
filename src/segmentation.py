
import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def run(df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    feats = df[["price_sensitivity","health_focus","novelty_seeking","household_size","age"]].copy()
    X = StandardScaler().fit_transform(feats.values)
    km = KMeans(n_clusters=k, n_init=25, random_state=7)
    seg = km.fit_predict(X)
    out = df[["respondent_id"]].copy()
    out["segment"] = seg
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(args.infile)
    seg = run(df, k=args.k)
    seg.to_csv(args.out, index=False)

if __name__ == "__main__":
    main()
