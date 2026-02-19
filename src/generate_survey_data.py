
import argparse
import numpy as np
import pandas as pd

FEATURES = ["Low sugar", "High protein", "Organic", "Spicy", "Family pack", "Single-serve", "New flavors", "Eco packaging"]
FLAVORS = ["BBQ", "Chili Lime", "Cheddar", "Sour Cream"]
CLAIMS = ["None", "High protein", "Low sugar"]
PACKS = ["Single", "Multi"]
PRICES = [1.49, 1.99, 2.49, 2.99]

def _softmax(u):
    u = u - np.max(u, axis=1, keepdims=True)
    e = np.exp(u)
    return e / e.sum(axis=1, keepdims=True)

def generate(out_path: str, n: int = 600, seed: int = 7):
    rng = np.random.default_rng(seed)

    # demographics / behavior
    age = rng.integers(18, 66, size=n)
    income_band = rng.choice(["<50k", "50-100k", "100k+"], p=[0.35, 0.45, 0.20], size=n)
    household = rng.integers(1, 6, size=n)
    channel = rng.choice(["In-store", "Online", "Mixed"], p=[0.55, 0.15, 0.30], size=n)

    # latent traits
    price_sens = rng.normal(0, 1, size=n)
    health_focus = rng.normal(0, 1, size=n)
    novelty = rng.normal(0, 1, size=n)

    # attention / quality flags
    duration_sec = rng.normal(420, 120, size=n).clip(120, 1800).astype(int)
    straightliner = rng.choice([0, 1], p=[0.93, 0.07], size=n)  # toy flag
    missing_rate = rng.beta(1, 25, size=n)

    # MaxDiff tasks: for simplicity, store "best" and "worst" feature per task
    tasks_per = 8
    md_best = []
    md_worst = []
    md_task_sets = []
    # underlying utilities
    feat_u = np.stack([
        0.9*health_focus + rng.normal(0,0.5,n),   # Low sugar
        0.7*health_focus + rng.normal(0,0.5,n),   # High protein
        0.4*health_focus + rng.normal(0,0.5,n),   # Organic
        0.3*novelty + rng.normal(0,0.5,n),        # Spicy
        0.4*(household>=3).astype(float) + rng.normal(0,0.5,n),  # Family pack
        0.2*(household<=2).astype(float) + rng.normal(0,0.5,n),  # Single-serve
        0.6*novelty + rng.normal(0,0.5,n),        # New flavors
        0.3*health_focus + rng.normal(0,0.5,n),   # Eco packaging
    ]).T  # (n, 8)

    for i in range(n):
        for t in range(tasks_per):
            items = rng.choice(len(FEATURES), size=4, replace=False)
            u = feat_u[i, items]
            best = items[int(np.argmax(u))]
            worst = items[int(np.argmin(u))]
            md_task_sets.append("|".join([FEATURES[j] for j in items]))
            md_best.append(FEATURES[best])
            md_worst.append(FEATURES[worst])

    # Conjoint choice tasks: 6 tasks, 3 alternatives
    c_tasks_per = 6
    c_choices = []
    c_task_alts = []
    # part-worth style true utilities
    price_coef = - (1.2 + 0.7*price_sens)  # more negative => more price sensitive
    pack_u = np.where(household>=3, 0.5, 0.1)
    claim_u = 0.5*health_focus
    flavor_u = 0.2*novelty

    for i in range(n):
        for t in range(c_tasks_per):
            alts = []
            for a in range(3):
                price = float(rng.choice(PRICES))
                pack = str(rng.choice(PACKS))
                claim = str(rng.choice(CLAIMS, p=[0.45, 0.30, 0.25]))
                flavor = str(rng.choice(FLAVORS))
                # utility
                u = price_coef[i]*price + (0.4 if pack=="Multi" else 0.0)*pack_u[i] \
                    + (0.6 if claim=="High protein" else 0.4 if claim=="Low sugar" else 0.0)*claim_u[i] \
                    + (0.25)*flavor_u[i]
                alts.append((price, pack, claim, flavor, u))
            U = np.array([[x[4] for x in alts]])
            p = _softmax(U)[0]
            chosen = rng.choice([1,2,3], p=p)
            c_choices.append(chosen)
            c_task_alts.append(alts)

    # Flatten conjoint alternatives into long format columns (wide per task for simplicity)
    rows = []
    md_idx = 0
    cj_idx = 0
    for i in range(n):
        row = {
            "respondent_id": i+1,
            "age": int(age[i]),
            "income_band": income_band[i],
            "household_size": int(household[i]),
            "shopping_channel": channel[i],
            "price_sensitivity": float(price_sens[i]),
            "health_focus": float(health_focus[i]),
            "novelty_seeking": float(novelty[i]),
            "duration_sec": int(duration_sec[i]),
            "straightliner_flag": int(straightliner[i]),
            "missing_rate": float(missing_rate[i]),
        }
        # store maxdiff as concatenated strings
        md_sets = []
        md_b = []
        md_w = []
        for _ in range(tasks_per):
            md_sets.append(md_task_sets[md_idx])
            md_b.append(md_best[md_idx])
            md_w.append(md_worst[md_idx])
            md_idx += 1
        row["maxdiff_task_sets"] = "||".join(md_sets)
        row["maxdiff_best"] = "||".join(md_b)
        row["maxdiff_worst"] = "||".join(md_w)

        # conjoint wide
        cj_sets = []
        cj_choice = []
        for _ in range(c_tasks_per):
            alts = c_task_alts[cj_idx]
            chosen = c_choices[cj_idx]
            cj_idx += 1
            cj_choice.append(chosen)
            cj_sets.append(";".join([f"price={a[0]},pack={a[1]},claim={a[2]},flavor={a[3]}" for a in alts]))
        row["conjoint_tasks"] = "||".join(cj_sets)
        row["conjoint_choice"] = "||".join([str(x) for x in cj_choice])

        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output CSV path")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    generate(args.out, n=args.n, seed=args.seed)

if __name__ == "__main__":
    main()
