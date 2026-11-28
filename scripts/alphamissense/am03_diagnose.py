#!/usr/bin/env python3
"""
am03_diagnose.py — is the AlphaMissense / percentile correlation carried by the extremes?

The scatter in am02_fig2 looks weaker than rho = 0.674 suggests. Three candidate
explanations: (a) the y-axis is a percentile, which is uniform by construction;
(b) AlphaMissense scores are bimodal; (c) the correlation is driven by the 17
extreme variants (10 Benign, 7 P/LP) and the 191 VUS contribute little.

This prints the correlation per class so (c) can be settled.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PATH = Path("out/alphamissense/am01_merged.csv")


def rho(x, y) -> float:
    a = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    b = pd.Series(np.asarray(y, float)).rank(method="average").to_numpy()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    df = pd.read_csv(PATH).dropna(subset=["am_pathogenicity"])
    print(f"{'subset':<26}{'n':>5}{'rho':>9}")
    print("-" * 40)
    print(f"{'all clinical':<26}{len(df):>5}"
          f"{rho(df['am_pathogenicity'], df['pct_ThermoMPNN']):>9.3f}")
    for cls in ["Benign", "Conflicting", "VUS", "P/LP", "Unknown"]:
        s = df[df["cls"] == cls]
        if len(s) > 3:
            print(f"{'  ' + cls:<26}{len(s):>5}"
                  f"{rho(s['am_pathogenicity'], s['pct_ThermoMPNN']):>9.3f}")

    vus = df[df["cls"] == "VUS"]
    print()
    print("If the within-VUS rho is much lower than the overall value, the")
    print("correlation is carried by the extremes, not by the uncertain variants.")

    print()
    print("Bench variants with a high AlphaMissense score (a hard disagreement):")
    odd = df[(df["cls"] == "Benign") & (df["am_pathogenicity"] > 0.564)]
    if len(odd):
        for _, r in odd.sort_values("am_pathogenicity", ascending=False).iterrows():
            print(f"  {r['variant']:<8} am={r['am_pathogenicity']:.3f}"
                  f"  our percentile={r['pct_ThermoMPNN']:.2f}")
    else:
        print("  none")

    print()
    print("P/LP variants with a low AlphaMissense score:")
    odd2 = df[(df["cls"] == "P/LP") & (df["am_pathogenicity"] < 0.564)]
    if len(odd2):
        for _, r in odd2.sort_values("am_pathogenicity").iterrows():
            print(f"  {r['variant']:<8} am={r['am_pathogenicity']:.3f}"
                  f"  our percentile={r['pct_ThermoMPNN']:.2f}")
    else:
        print("  none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
