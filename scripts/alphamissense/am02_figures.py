#!/usr/bin/env python3
"""
am02_figures.py — three AlphaMissense figures.

FIG 1  stratification   our ddG percentile by AlphaMissense class, within the VUS only.
                        Three panels, one per method, each with its own Kruskal-Wallis.
                        This is the primary result of §7.6.2.

FIG 2  agreement map    AlphaMissense score (x) against our percentile (y), coloured by
                        ClinVar class. The bottom-right quadrant is the honest part:
                        variants AlphaMissense calls pathogenic and we rank low.

FIG 3  base rate        the distribution of AlphaMissense scores over all 70,034 P11532
                        substitutions, with the 251 clinical variants overlaid. Makes the
                        "40 % pathogenic" caveat visible instead of leaving it in prose.

Design notes
  Box plots carry a strip of every individual variant: the pathogenic stratum has n = 97
  and the ambiguous stratum n = 25, and a violin would imply densities that are not there.
  Percentiles are used on the y-axis so the three panels share a scale; the raw medians are
  printed in the report.

Reads
  out/alphamissense/am01_merged.csv
  data/alphamissense/dmd_alphamissense.tsv
Writes
  out/alphamissense/am02_fig1_stratification.png
  out/alphamissense/am02_fig2_agreement.png
  out/alphamissense/am02_fig3_baserate.png
  out/alphamissense/am02_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20240517)
N_PERM = 10000
AM_ORDER = ["benign", "ambiguous", "pathogenic"]
AM_COLORS = {"benign": "#1e8449", "ambiguous": "#7f8c8d", "pathogenic": "#c0392b"}
CLASS_COLORS = {"Benign": "#1e8449", "Conflicting": "#d68910", "VUS": "#7f8c8d",
                "P/LP": "#c0392b", "Unknown": "#2874a6"}
METHODS = [("Rosetta", "ddg_ros", "pct_Rosetta"),
           ("ThermoMPNN", "ddg_tm", "pct_ThermoMPNN"),
           ("ESM-2", "ddg_esm", "pct_ESM2")]
THRESH_BENIGN = 0.34
THRESH_PATHOGENIC = 0.564


def kruskal_h(groups: list[np.ndarray]) -> float:
    sizes = [len(g) for g in groups]
    allv = np.concatenate(groups)
    n = len(allv)
    ranks = pd.Series(allv).rank(method="average").to_numpy()
    idx, acc = 0, 0.0
    for k in sizes:
        acc += ranks[idx:idx + k].sum() ** 2 / k
        idx += k
    return float(12.0 / (n * (n + 1)) * acc - 3 * (n + 1))


def kw_test(groups: list[np.ndarray]) -> tuple[float, float]:
    obs = kruskal_h(groups)
    sizes = [len(g) for g in groups]
    pool = np.concatenate(groups)
    hits = 0
    for _ in range(N_PERM):
        perm = RNG.permutation(pool)
        idx, split = 0, []
        for k in sizes:
            split.append(perm[idx:idx + k])
            idx += k
        if kruskal_h(split) >= obs:
            hits += 1
    return obs, (hits + 1) / (N_PERM + 1)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--merged", type=Path,
                    default=Path("out/alphamissense/am01_merged.csv"))
    ap.add_argument("--am", type=Path,
                    default=Path("data/alphamissense/dmd_alphamissense.tsv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/alphamissense"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(args.merged)
    df = df.dropna(subset=["am_pathogenicity"])
    vus = df[(df["cls"] == "VUS")].copy()
    say("=" * 70)
    say("ALPHAMISSENSE FIGURES")
    say("=" * 70)
    say(f"[data] {len(df)} clinical variants with an AlphaMissense score, "
        f"{len(vus)} of them VUS")

    # ------------------------------------------------------------------ fig 1
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.6), sharey=True)
    width = 0.62
    for ax, (name, raw_col, pct_col) in zip(axes, METHODS):
        arrs = []
        for i, label in enumerate(AM_ORDER):
            vals = vus.loc[vus["am_class"] == label, pct_col].dropna().to_numpy()
            arrs.append(vals)
            if len(vals) == 0:
                continue
            ax.boxplot([vals], positions=[i], widths=width, showfliers=False,
                       patch_artist=True,
                       boxprops=dict(facecolor=AM_COLORS[label], alpha=0.30,
                                     edgecolor=AM_COLORS[label], lw=1.0),
                       medianprops=dict(color=AM_COLORS[label], lw=1.8),
                       whiskerprops=dict(color=AM_COLORS[label], lw=0.9),
                       capprops=dict(color=AM_COLORS[label], lw=0.9))
            jitter = RNG.uniform(-0.16, 0.16, size=len(vals))
            ax.scatter(i + jitter, vals, s=8, color=AM_COLORS[label],
                       alpha=0.5, linewidths=0, zorder=3)

        usable = [a for a in arrs if len(a) >= 3]
        if len(usable) >= 2:
            h, p = kw_test(usable)
            ax.set_title(f"{name}\nKruskal-Wallis H = {h:.1f}, p = {p:.4f}",
                         fontsize=10, loc="left")
        else:
            ax.set_title(name, fontsize=10, loc="left")

        ax.axhline(0.5, color="0.6", lw=0.8, ls="--", zorder=1)
        ax.set_xticks(range(len(AM_ORDER)))
        ax.set_xticklabels([f"{l}\nn={len(a)}" for l, a in zip(AM_ORDER, arrs)],
                           fontsize=9)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", alpha=0.22, lw=0.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    axes[0].set_ylabel("percentile rank among the 251 clinical variants", fontsize=9)
    fig.suptitle("Within the 191 VUS — where no clinical label exists — our stability "
                 "predictions\nseparate an external pathogenicity predictor's strata",
                 fontsize=11.5, y=1.02)
    fig.tight_layout()
    fig.savefig(args.out_dir / "am02_fig1_stratification.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(args.out_dir / "am02_fig1_stratification.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say("fig 1  VUS stratification (raw medians, the figure uses percentiles)")
    for name, raw_col, _ in METHODS:
        row = []
        for label in AM_ORDER:
            sub = vus.loc[vus["am_class"] == label, raw_col]
            row.append(f"{label}={sub.median():.3f} (n={len(sub)})")
        say(f"       {name:<11}" + "  ".join(row))

    # ------------------------------------------------------------------ fig 2
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    for cls in ["Benign", "VUS", "Conflicting", "P/LP", "Unknown"]:
        sub = df[df["cls"] == cls]
        if not len(sub):
            continue
        ax.scatter(sub["am_pathogenicity"], sub["pct_ThermoMPNN"], s=34,
                   color=CLASS_COLORS[cls], alpha=0.8, edgecolors="white",
                   linewidths=0.5, label=f"{cls} (n={len(sub)})", zorder=3)

    ax.axvline(THRESH_PATHOGENIC, color="0.45", lw=0.9, ls="--")
    ax.axhline(0.5, color="0.45", lw=0.9, ls="--")
    ax.text(THRESH_PATHOGENIC + 0.01, -0.02, "AlphaMissense\npathogenic \u2192",
            fontsize=7, color="0.35", va="bottom")
    ax.text(0.01, 0.505, "our median", fontsize=7, color="0.35")

    low = df[(df["am_pathogenicity"] > THRESH_PATHOGENIC) & (df["pct_ThermoMPNN"] < 0.5)]
    ax.annotate(f"{len(low)} variants:\nAlphaMissense pathogenic,\nwe rank below median",
                xy=(0.88, 0.28), xytext=(0.60, 0.12), fontsize=8, color="#7b241c",
                ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#7b241c"))

    ax.set_xlabel("AlphaMissense pathogenicity score", fontsize=10)
    ax.set_ylabel("our ddG percentile (ThermoMPNN)", fontsize=10)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Agreement and disagreement on the same axes\n"
                 "the lower-right quadrant is where the two predictors part company",
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=0.2, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "am02_fig2_agreement.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "am02_fig2_agreement.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say(f"fig 2  {len(low)} clinical variants are AlphaMissense-pathogenic but fall below "
        f"our median")
    say("       " + ", ".join(sorted(low["variant"].tolist())))

    # ------------------------------------------------------------------ fig 3
    am = pd.read_csv(args.am, sep="\t")
    am = am[am["uniprot_id"].astype(str).str.strip() == "P11532"]
    scores = am["am_pathogenicity"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.hist(scores, bins=80, color="0.72", edgecolor="none",
            density=True, label=f"all {len(scores):,} P11532 substitutions")
    ax.hist(df["am_pathogenicity"], bins=40, density=True, histtype="step",
            color="#c0392b", lw=1.8, label=f"the {len(df)} clinical variants")

    for thr, txt in ((THRESH_BENIGN, "0.34"), (THRESH_PATHOGENIC, "0.564")):
        ax.axvline(thr, color="0.4", lw=0.9, ls="--")
        ax.text(thr, ax.get_ylim()[1] * 0.96, txt, fontsize=7.5, color="0.35",
                ha="center", va="top")

    frac_path = float((scores > THRESH_PATHOGENIC).mean())
    frac_ben = float((scores < THRESH_BENIGN).mean())
    ax.annotate(f"{frac_path:.0%} of all substitutions are called pathogenic",
                xy=(0.80, ax.get_ylim()[1] * 0.55), fontsize=8.5, color="0.25",
                ha="center")
    ax.annotate(f"{frac_ben:.0%} benign", xy=(0.17, ax.get_ylim()[1] * 0.55),
                fontsize=8.5, color="0.25", ha="center")

    ax.set_xlabel("AlphaMissense pathogenicity score", fontsize=10)
    ax.set_ylabel("density", fontsize=10)
    ax.set_xlim(-0.01, 1.01)
    ax.set_title("AlphaMissense is aggressive on this protein\n"
                 "a label that fires on 40 % of all substitutions is not selective",
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center")
    ax.grid(alpha=0.2, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "am02_fig3_baserate.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "am02_fig3_baserate.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say(f"fig 3  {frac_ben:.1%} benign, {frac_path:.1%} pathogenic over all substitutions")
    vus_path = float((vus["am_class"] == "pathogenic").mean())
    say(f"       within our 191 VUS: {vus_path:.1%} called pathogenic")

    say()
    for name in ("am02_fig1_stratification.png", "am02_fig2_agreement.png",
                 "am02_fig3_baserate.png"):
        say(f"[out] {args.out_dir / name}")
    (args.out_dir / "am02_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
