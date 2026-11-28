#!/usr/bin/env python3
"""
a02_upper_bound_tail.py — is the long Rosetta tail the upper-bound artefact?

ROSETTA ARM ANALYSIS
  The question is about Rosetta's own `upper_bound` flag (Dfa_rep > 5, master plan
  §7.4). AlphaMissense only supplies the colouring of the right-hand column.

WHY THE CUT IS THE FLAG AND NOT 20 REU
  A cut at 20 REU was chosen by eye. The flag already exists. Using the flag and then
  reporting where the flag boundary falls means the visual impression is confirmed by
  the data rather than imposed on it (§11.33).

FINDING FROM THE FIRST RUN (v1, crashed after printing this)
  25 variants sit above 20 REU; 22 of them (88 %) are flagged. The three exceptions are
  G47R, G67R and S227F. G47R and G67R are Gly->X, which §7.4 shows is penalised through
  p_aa_pp and fa_dun rather than fa_rep — so a Dfa_rep-based flag systematically
  under-detects the glycine mechanism. The flag is biased toward proline-type problems.

Reads
  out/alphamissense/am01_merged.csv
Writes
  out/rosetta/a02_tail.png / .pdf
  out/rosetta/a02_tail_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLIN_ORDER = ["Benign", "Conflicting", "VUS", "P/LP", "Unknown"]
AM_ORDER = ["benign", "ambiguous", "pathogenic"]
CLIN_COLORS = {"Benign": "#1e8449", "Conflicting": "#c47f0a", "VUS": "#7f8c8d",
               "P/LP": "#b03a2e", "Unknown": "#2874a6"}
AM_COLORS = {"benign": "#1e8449", "ambiguous": "#4d5656", "pathogenic": "#b03a2e"}
CUT = 20.0


def rho(x, y) -> float:
    a = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    b = pd.Series(np.asarray(y, float)).rank(method="average").to_numpy()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--merged", type=Path,
                    default=Path("out/alphamissense/am01_merged.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/rosetta"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    df = pd.read_csv(args.merged).dropna(subset=["am_pathogenicity"])
    if "upper_bound" not in df.columns:
        raise SystemExit("no upper_bound column; cannot use the principled cut")

    # e02_merged.csv is written before bs is computed, so the column can be absent
    if "bs" not in df.columns:
        df["bs"] = (df["wt"] == "G") | (df["alt"] == "P")

    flagged = df[df["upper_bound"]]
    core = df[~df["upper_bound"]]

    say("=" * 72)
    say("IS THE TAIL THE UPPER-BOUND ARTEFACT?")
    say("=" * 72)
    say(f"[flag] upper_bound True: {len(flagged)}   False: {len(core)}")
    say(f"[flag] Rosetta range of the flagged set: "
        f"{flagged['ddg_ros'].min():.1f} .. {flagged['ddg_ros'].max():.1f} REU")
    say(f"[flag] median {flagged['ddg_ros'].median():.1f} REU")

    above = df[df["ddg_ros"] > CUT]
    above_flag = above[above["upper_bound"]]
    above_open = above[~above["upper_bound"]]
    say()
    say(f"[tail] variants above {CUT:.0f} REU: {len(above)}")
    say(f"[tail]   of which flagged:     {len(above_flag)}")
    say(f"[tail]   of which NOT flagged: {len(above_open)}")
    for _, r in above_open.sort_values("ddg_ros", ascending=False).iterrows():
        say(f"           {r['variant']:<8} {r['ddg_ros']:6.1f} REU   "
            f"wt={r['wt']} alt={r['alt']}"
            f"{'   Gly->X' if r['wt'] == 'G' else ''}")

    n_gly_open = int((above_open["wt"] == "G").sum())
    say(f"[tail]   of the unflagged tail, Gly->X: {n_gly_open}/{len(above_open)}")
    say()
    say("[tail] The flag is defined on Dfa_rep > 5, i.e. steric clash. §7.4 shows that")
    say("       Gly->X is penalised through p_aa_pp and fa_dun, not fa_rep — so a")
    say("       Dfa_rep-based flag under-detects the glycine mechanism and over-detects")
    say("       the proline one.")

    r_all = rho(df["ddg_ros"], df["ddg_tm"])
    r_core = rho(core["ddg_ros"], core["ddg_tm"])
    r_flag = rho(flagged["ddg_ros"], flagged["ddg_tm"])

    say()
    say(f"[rho] all            {r_all:+.3f}  (n={len(df)})")
    say(f"[rho] upper_bound=F  {r_core:+.3f}  (n={len(core)})")
    say(f"[rho] upper_bound=T  {r_flag:+.3f}  (n={len(flagged)})  <- low power,"
        f" not a statistic to quote")
    say(f"[delta] removing the flagged set moves rho by {r_core - r_all:+.3f}")
    say("Small delta -> the tail is not suppressing the correlation and the figure must")
    say("say so. Large delta -> the artefact was doing real damage.")

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.2))
    axes[0, 0].sharex(axes[0, 1]); axes[0, 0].sharey(axes[0, 1])
    axes[1, 0].sharex(axes[1, 1]); axes[1, 0].sharey(axes[1, 1])

    for col, (enc, palette, order, title) in enumerate(
            [("cls", CLIN_COLORS, CLIN_ORDER, "ClinVar"),
             ("am_class", AM_COLORS, AM_ORDER, "AlphaMissense")]):
        for row, (subset, label) in enumerate(
                [(df, f"all {len(df)} variants"),
                 (core, f"upper_bound = False ({len(core)} variants)")]):
            ax = axes[row, col]
            for cls in order:
                s = subset[subset[enc] == cls]
                if not len(s):
                    continue
                ec = np.where(s["upper_bound"].to_numpy(), "#111111", "white")
                lw = np.where(s["upper_bound"].to_numpy(), 1.2, 0.5)
                ax.scatter(s["ddg_ros"], s["ddg_tm"], s=58, color=palette[cls],
                           alpha=0.85, edgecolors=ec, linewidths=lw, zorder=3)
            r = rho(subset["ddg_ros"], subset["ddg_tm"])
            ax.set_title(f"{title}  \u00b7  {label}\n\u03c1 = {r:+.3f}",
                         fontsize=10.5, loc="left")
            ax.grid(alpha=0.18, lw=0.6)
            ax.set_xlabel("Rosetta  ddG (REU)", fontsize=9)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            if row == 0:
                ax.axvline(CUT, color="0.55", lw=0.9, ls=":")
            if col == 0:
                ax.set_ylabel("ThermoMPNN  ddG (kcal/mol)", fontsize=9)

    handles = [
        Line2D([], [], marker="o", ls="none", markersize=9,
               markerfacecolor=CLIN_COLORS[c], markeredgecolor="0.4",
               markeredgewidth=0.6, label=c)
        for c in CLIN_ORDER if (df["cls"] == c).any()
    ] + [
        Line2D([], [], marker="o", ls="none", markersize=9, markerfacecolor="0.7",
               markeredgecolor="#111111", markeredgewidth=1.2,
               label="upper_bound = True"),
        Line2D([], [], marker="o", ls="none", markersize=9, markerfacecolor="0.7",
               markeredgecolor="white", markeredgewidth=0.5,
               label="upper_bound = False"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.005))

    fig.suptitle("The Rosetta tail above 20 REU is largely the upper-bound subset\n"
                 "ringed points are the flagged variants; the lower row removes them",
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(args.out_dir / "a02_tail.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "a02_tail.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say(f"[out] {args.out_dir / 'a02_tail.png'}")
    (args.out_dir / "a02_tail_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
