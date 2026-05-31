"""
validate_claims.py — Statistical validation of paper claims.

Tests each key claim with appropriate statistical tests.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from scipy import stats


def _query_to_recovery_table(df):
    rows = []
    group_cols = ["system", "noise", "policy", "seed"]
    for keys, group in df.groupby(group_cols):
        sys_name, noise, policy, seed = keys
        support_hist = group.sort_values("t")["support_exact"].astype(bool).tolist()
        qtr = -1
        for i, recovered in enumerate(support_hist):
            if recovered:
                qtr = i
                break
        if qtr == -1:
            qtr = len(support_hist)
        rows.append({
            "system": sys_name,
            "noise": noise,
            "policy": policy,
            "seed": seed,
            "qtr": qtr,
        })
    return pd.DataFrame(rows)


def validate_claim_1(df, alpha=0.05):
    """
    Claim: TVQ+ recovers exact support with fewer queries than random.
    Test: Compare query-to-recovery between tvq_plus and random via Mann-Whitney U.
    """
    print("\n" + "="*70)
    print("Claim 1: TVQ+ requires fewer queries for support recovery than Random")
    print("="*70)

    required = {"tvq_plus", "random"}
    if not required.issubset(set(df["policy"].unique())):
        print("  Skipping: tvq_plus and random policies are both required")
        return

    res_df = _query_to_recovery_table(df)

    for (sys_name, noise), sub in res_df.groupby(["system", "noise"]):
        tvq = sub[sub["policy"] == "tvq_plus"]["qtr"]
        rnd = sub[sub["policy"] == "random"]["qtr"]

        if len(tvq) > 1 and len(rnd) > 1:
            stat, p_val = stats.mannwhitneyu(tvq, rnd, alternative="less")
            sig = "✓ SIGNIFICANT" if p_val < alpha else "✗ not significant"
            print(f"  [{sys_name}, σ={noise:.3f}] TVQ+ median={tvq.median():.1f}, "
                  f"Random median={rnd.median():.1f}, "
                  f"p={p_val:.4f} {sig}")
        else:
            print(f"  [{sys_name}, σ={noise:.3f}] Insufficient data")


def validate_claim_2(df, alpha=0.05):
    """
    Claim: Fisher-EPIG (TVQ+) achieves lower coefficient error than pure Fisher.
    Test: Paired t-test at final query step.
    """
    print("\n" + "="*70)
    print("Claim 2: TVQ+ achieves lower coefficient error than pure Fisher")
    print("="*70)

    t_max = df["t"].max()
    final = df[df["t"] == t_max]
    required = {"tvq_plus", "fisher"}
    if not required.issubset(set(final["policy"].unique())):
        print("  Skipping: tvq_plus and fisher policies are both required")
        return

    paired = final.pivot_table(
        index=["system", "noise", "seed"],
        columns="policy",
        values="coeff_error",
        aggfunc="mean",
    ).reset_index()

    for (sys_name, noise), sub in paired.groupby(["system", "noise"]):
        sub = sub.dropna(subset=["tvq_plus", "fisher"])
        tvq = sub["tvq_plus"].to_numpy()
        fis = sub["fisher"].to_numpy()

        if len(tvq) > 1 and len(fis) > 1:
            stat, p_val = stats.ttest_rel(tvq, fis, alternative="less")
            sig = "✓ SIGNIFICANT" if p_val < alpha else "✗ not significant"
            print(f"  [{sys_name}, σ={noise:.3f}] TVQ+ mean={tvq.mean():.4f}, "
                  f"Fisher mean={fis.mean():.4f}, "
                  f"p={p_val:.4f} {sig}")
        else:
            print(f"  [{sys_name}, σ={noise:.3f}] Insufficient paired data")


def validate_claim_3(df, alpha=0.05):
    """
    Claim: TVQ+ is robust to noise (high recovery at σ=0.05).
    Test: Recovery rate > 50% at highest tested noise level.
    """
    print("\n" + "="*70)
    print("Claim 3: TVQ+ maintains support recovery under noise")
    print("="*70)

    t_max = df["t"].max()
    final = df[(df["t"] == t_max) & (df["policy"] == "tvq_plus")]
    noise_levels = sorted(final["noise"].unique())

    for sys_name in sorted(final["system"].unique()):
        sub = final[final["system"] == sys_name]
        for noise in noise_levels:
            ns = sub[sub["noise"] == noise]
            rate = ns["support_exact"].mean() if len(ns) > 0 else 0
            status = "✓" if rate > 0.5 else "✗"
            print(f"  [{sys_name}] σ={noise:.3f}: recovery={rate:.1%} {status}")


def validate_claim_4(df):
    """
    Claim: Active query selects higher-amplitude ICs than random.
    """
    print("\n" + "="*70)
    print("Claim 4: TVQ+ selects higher-amplitude queries than Random")
    print("="*70)

    for sys_name in sorted(df["system"].unique()):
        sub = df[df["system"] == sys_name]
        for policy in ["tvq_plus", "random", "fisher"]:
            ps = sub[sub["policy"] == policy]
            if "q_norm" in ps:
                amp = ps["q_norm"].dropna()
            else:
                q_cols = sorted(c for c in ps.columns if c.startswith("q") and c[1:].isdigit())
                if q_cols:
                    amp = np.sqrt(np.square(ps[q_cols]).sum(axis=1)).dropna()
                else:
                    amp = np.sqrt(ps["qx"]**2 + ps.get("qv", 0)**2).dropna()
            if len(amp) > 0:
                print(f"  [{sys_name}/{policy}] mean |q| = {amp.mean():.3f}")


def run_all_validations(results_path="results/raw_results.csv"):
    """Run all claim validations."""
    if not os.path.exists(results_path):
        print(f"Results file not found: {results_path}")
        print("Run experiments first with: python run_all_experiments.py")
        return

    df = pd.read_csv(results_path)
    print(f"Loaded {len(df)} rows from {results_path}")
    if len(df) == 0:
        print("No rows found; nothing to validate.")
        return
    print(f"Systems: {sorted(df['system'].unique())}")
    print(f"Policies: {sorted(df['policy'].unique())}")
    print(f"Seeds: {df['seed'].nunique()}")

    validate_claim_1(df)
    validate_claim_2(df)
    validate_claim_3(df)
    validate_claim_4(df)

    print("\n" + "="*70)
    print("VALIDATION COMPLETE")
    print("="*70)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results/raw_results.csv"
    run_all_validations(path)
