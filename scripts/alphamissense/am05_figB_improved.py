#!/usr/bin/env python3
"""
am05_figB_improved.py — the dual-encoding scatter, rebuilt for legibility.

WHY v1 FAILED
  The fill was lightened by 60 % and the outline was 1.7 pt and saturated. With 126 of
  251 variants AlphaMissense-pathogenic, the figure became a field of red rings and the
  ClinVar information — the fill — disappeared. The hierarchy was inverted: the
  information-carrying channel was the faint one.

v2 CHANGES
  1. Saturated fill, thin outline (1.2 pt). The fill carries ClinVar and reads first;
     the outline is an accent.
  2. A white halo around every marker, so overlapping points separate in the dense
     lower-left corner.
  3. Draw order: VUS at the back, Benign and P/LP on top, so the informative points are
     never hidden.
  4. Legends moved outside the axes; they were covering the data.
  5. The three ClinVar-Benign / AlphaMissense-pathogenic conflicts are labelled.

ALSO WRITTEN
  A side-by-side alternative, two panels with the same point positions, one coloured by
  ClinVar and one by AlphaMissense. Less information per marker, far easier to read. Use
  whichever survives review.

Reads
  out/alphamissense/am01_merged.csv
Writes
  out/alphamissense/am05_dual_encoding.png / .pdf
  out/alphamissense/am05_side_by_side.png / .pdf
  out/alphamissense/am05_report.txt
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
AM_EDGE = {"benign": "#0b5d31", "ambiguous": "#4d5656", "pathogenic": "#8e1b0f"}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--merged", type=Path,
                    default=Path("out/alphamissense/am01_merged.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/alphamissense"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    df = pd.read_csv(args.merged).dropna(subset=["am_pathogenicity"])
    say("=" * 70)
    say("DUAL-ENCODING SCATTER, v2")
    say("=" * 70)
    say(f"[data] {len(df)} variants")

    halo = [pe.withStroke(linewidth=2.6, foreground="white")]
    xcol, ycol = "ddg_ros", "ddg_tm"

    # ------------------------------------------------------- dual encoding
    fig, ax = plt.subplots(figsize=(10.6, 7.0))

    for zi, clin in enumerate(["VUS", "Unknown", "Conflicting", "Benign", "P/LP"]):
        sub_c = df[df["cls"] == clin]
        for am in AM_ORDER:
            sub = sub_c[sub_c["am_class"] == am]
            if not len(sub):
                continue
            ax.scatter(sub[xcol], sub[ycol], s=95,
                       facecolors=CLIN_COLORS[clin],
                       edgecolors=AM_EDGE[am],
                       linewidths=1.2, alpha=0.95,
                       zorder=3 + zi, path_effects=halo)

    conflict = df[(df["cls"] == "Benign") & (df["am_class"] == "pathogenic")]
    for _, r in conflict.iterrows():
        ax.annotate(r["variant"], xy=(r[xcol], r[ycol]), xytext=(9, 8),
                    textcoords="offset points", fontsize=8, color="#145a32",
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", lw=0.7, color="#145a32"))

    ax.set_xlabel("Rosetta  ddG (REU, positive = destabilizing)", fontsize=10.5)
    ax.set_ylabel("ThermoMPNN  ddG (kcal/mol, positive = destabilizing)", fontsize=10.5)
    ax.set_title("Two independent classifications on one marker\n"
                 "fill = ClinVar   \u00b7   outline = AlphaMissense",
                 fontsize=12, loc="left", pad=12)
    ax.grid(alpha=0.18, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fill_handles = [
        Line2D([], [], marker="o", ls="none", markersize=11,
               markerfacecolor=CLIN_COLORS[c], markeredgecolor="0.35",
               markeredgewidth=0.8,
               label=f"{c}  ({int((df['cls'] == c).sum())})")
        for c in CLIN_ORDER if (df["cls"] == c).any()
    ]
    edge_handles = [
        Line2D([], [], marker="o", ls="none", markersize=11,
               markerfacecolor="#e8e8e8", markeredgecolor=AM_EDGE[a],
               markeredgewidth=1.6,
               label=f"{a}  ({int((df['am_class'] == a).sum())})")
        for a in AM_ORDER if (df["am_class"] == a).any()
    ]

    leg1 = ax.legend(handles=fill_handles, title="fill = ClinVar",
                     frameon=False, fontsize=9, title_fontsize=9.5,
                     loc="upper left", bbox_to_anchor=(1.015, 1.0),
                     labelspacing=0.7, handletextpad=0.6)
    leg1._legend_box.align = "left"
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=edge_handles, title="outline = AlphaMissense",
                     frameon=False, fontsize=9, title_fontsize=9.5,
                     loc="upper left", bbox_to_anchor=(1.015, 0.62),
                     labelspacing=0.7, handletextpad=0.6)
    leg2._legend_box.align = "left"

    fig.tight_layout()
    fig.savefig(args.out_dir / "am05_dual_encoding.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "am05_dual_encoding.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------- side by side
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.2), sharex=True, sharey=True)

    for ax, (col, palette, title, order) in zip(
            axes,
            [("cls", CLIN_COLORS, "ClinVar classification", CLIN_ORDER),
             ("am_class", AM_EDGE, "AlphaMissense classification", AM_ORDER)]):
        for cls in order:
            sub = df[df[col] == cls]
            if not len(sub):
                continue
            ax.scatter(sub[xcol], sub[ycol], s=70, color=palette[cls],
                       alpha=0.85, edgecolors="white", linewidths=0.6,
                       zorder=3, label=f"{cls}  ({len(sub)})")
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Rosetta  ddG (REU)", fontsize=10)
        ax.grid(alpha=0.18, lw=0.6)
        ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    axes[0].set_ylabel("ThermoMPNN  ddG (kcal/mol)", fontsize=10)
    fig.suptitle("The same 251 variants under two classification systems",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    fig.savefig(args.out_dir / "am05_side_by_side.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "am05_side_by_side.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say(f"conflicts (ClinVar Benign, AlphaMissense pathogenic): {len(conflict)}")
    for _, r in conflict.sort_values("am_pathogenicity", ascending=False).iterrows():
        say(f"  {r['variant']:<8} am={r['am_pathogenicity']:.3f}"
            f"  Rosetta={r[xcol]:.2f}  ThermoMPNN={r[ycol]:.2f}")
    say()
    for name in ("am05_dual_encoding.png", "am05_side_by_side.png"):
        say(f"[out] {args.out_dir / name}")
    (args.out_dir / "am05_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
