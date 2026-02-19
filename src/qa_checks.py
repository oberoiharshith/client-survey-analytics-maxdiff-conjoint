
import argparse
import pandas as pd
import numpy as np

def qa_report(df: pd.DataFrame) -> str:
    n = len(df)
    # speeders: under 180 seconds (toy threshold)
    speeders = (df["duration_sec"] < 180).sum()
    # straightliners: provided flag
    straight = (df["straightliner_flag"] == 1).sum()
    # missingness proxy
    high_missing = (df["missing_rate"] > 0.10).sum()
    # logic check: household_size >=1
    logic_fail = (df["household_size"] < 1).sum()

    lines = []
    lines.append("# QA report (automated)\n")
    lines.append(f"- Total completes: **{n}**")
    lines.append(f"- Speeders (<180s): **{speeders}** ({speeders/n:.1%})")
    lines.append(f"- Straight-liner flag: **{straight}** ({straight/n:.1%})")
    lines.append(f"- High missingness proxy (>10%): **{high_missing}** ({high_missing/n:.1%})")
    lines.append(f"- Logic failures (household_size < 1): **{logic_fail}** ({logic_fail/n:.1%})\n")

    # suggested disposition
    drop = (df["duration_sec"] < 150) | (df["missing_rate"] > 0.20)
    lines.append("## Suggested disposition (POC rules)\n")
    lines.append(f"- Suggested drop: **{drop.sum()}** ({drop.mean():.1%})")
    lines.append(f"- Suggested keep: **{(~drop).sum()}** ({(~drop).mean():.1%})\n")

    return "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.infile)
    report = qa_report(df)
    with open(args.out, "w") as f:
        f.write(report)

if __name__ == "__main__":
    main()
