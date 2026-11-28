#!/usr/bin/env python3
"""
h06_consensus_matrix.py — 35 x 5 matrix with a built-in negative control.

WHY THIS REPLACES THE LANDSCAPE
  A 231 x 20 grid shows 4,389 values; it does not show a result. This matrix shows 35
  variants across four independent sources plus ClinVar, and it contains its own control:
  the 10 ClinVar-Benign variants sit at the bottom, so the reader can see whether the
  top block is separated from a set known to be harmless rather than merely being
  selected for looking extreme.

Rows: the 25 variants with the highest consensus percentile, then the 10 ClinVar-Benign.
Cols: Rosetta | ThermoMPNN | ESM-2 | AlphaMissense | ClinVar

Reads
  out/alphamissense/am01_merged.csv
Writes
  out/figures/h06_consensus_matrix.png / .pdf
  out/figures/h06_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_TOP = 25
CLIN_COLORS = {"Benign": "#1e8449", "Conflicting": "#c47f0a", "VUS": "#9a9a9a",
               "P/LP": "#b03a2e", "Unknown": "#2874a6"}
VALUE_COLS = [("pct_Rosetta", "Rosetta"), ("pct_ThermoMPNN", "ThermoMPNN"),
              ("pct_ESM2", "ESM-2"), ("am_pathogenicity", "AlphaMissense")]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--merged", type=Path,
                    default=Path("out/alphamissense/am01_merged.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    df = pd.read_csv(args.merged).dropna(subset=["am_pathogenicity"])
    df["consensus"] = df[[c for c, _ in VALUE_COLS[:3]]].mean(axis=1)

    top = df.nlargest(N_TOP, "consensus").copy()
    ben = df[df["cls"] == "Benign"].sort_values("consensus", ascending=False).copy()
    rows = pd.concat([top, ben]).drop_duplicates(subset=["variant"], keep="first")
    n_top = int((rows.index < len(top)).sum())

    say("=" * 68)
    say("CONSENSUS MATRIX")
    say("=" * 68)
    say(f"[rows] {len(top)} consensus-top + {len(ben)} ClinVar-Benign "
        f"= {len(rows)} unique")
    say()
    say(f"{'variant':<9}{'consensus':>11}{'Rosetta':>9}{'TM':>7}{'ESM-2':>7}"
        f"{'AM':>7}  ClinVar")
    for _, r in rows.iterrows():
        say(f"{r['variant']:<9}{r['consensus']:>11.3f}{r['pct_Rosetta']:>9.3f}"
            f"{r['pct_ThermoMPNN']:>7.3f}{r['pct_ESM2']:>7.3f}"
            f"{r['am_pathogenicity']:>7.3f}  {r['cls']}")

    mat = rows.set_index("variant")[[c for c, _ in VALUE_COLS]].to_numpy(float)
    clin = rows["cls"].to_numpy()
    labels = rows["variant"].tolist()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.8, 10.6), sharey=True,
        gridspec_kw={"width_ratios": [4, 1.05], "wspace": 0.04})

    ax1.imshow(mat, aspect="auto", cmap="magma", vmin=0, vmax=1)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.2,
                     color="white" if v < 0.55 else "black")
    ax1.set_xticks(range(len(VALUE_COLS)))
    ax1.set_xticklabels([n for _, n in VALUE_COLS], fontsize=8.5, rotation=30,
                        ha="right")
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=7.5)
    ax1.tick_params(axis="y", length=0)
    ax1.set_title("Four independent sources, one row per variant\n"
                  f"top {N_TOP} by consensus, then the {len(ben)} ClinVar-Benign "
                  f"controls", fontsize=10.5, loc="left")
    ax1.axhline(n_top - 0.5, color="white", lw=2.2)
    ax1.axhline(n_top - 0.5, color="black", lw=0.9, ls="--")

    cds = [CLIN_COLORS.get(c, "#000000") for c in clin]
    ax2.imshow(np.arange(len(clin)).reshape(-1, 1), aspect="auto",
               cmap=ListedColormap(cds), vmin=-0.5, vmax=len(cds) - 0.5)
    ax2.set_xticks([0])
    ax2.set_xticklabels(["ClinVar"], fontsize=8.5, rotation=30, ha="right")
    ax2.tick_params(axis="y", length=0)
    ax2.axhline(n_top - 0.5, color="white", lw=2.2)
    ax2.axhline(n_top - 0.5, color="black", lw=0.9, ls="--")

    present = [c for c in ["P/LP", "Conflicting", "VUS", "Unknown", "Benign"]
               if c in set(clin)]
    ax2.legend(handles=[Patch(facecolor=CLIN_COLORS[c], label=c) for c in present],
               loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(args.out_dir / "h06_consensus_matrix.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "h06_consensus_matrix.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say(f"[out] {args.out_dir / 'h06_consensus_matrix.png'}")
    (args.out_dir / "h06_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
