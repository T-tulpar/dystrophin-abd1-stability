#!/usr/bin/env python3
"""
am04_scatter.py — the Rosetta/ThermoMPNN scatter, re-encoded twice.

Both figures use the same axes (Rosetta ddG against ThermoMPNN ddG) so they can be
read side by side.

FIG A  colour by AlphaMissense class instead of ClinVar class. If AlphaMissense is
       picking up the same signal, its pathogenic calls should sit in the upper-right
       corner where both stability methods agree the variant is severe.

FIG B  two encodings on one marker: fill = ClinVar class, outline = AlphaMissense
       class. A green-filled point with a red outline is a variant ClinVar calls benign
       and AlphaMissense calls pathogenic; there are three, and they are the most
       informative points in the figure.

Reads
  out/alphamissense/am01_merged.csv
Writes
  out/alphamissense/am04_figA_by_alphamissense.png / .pdf
  out/alphamissense/am04_figB_dual_encoding.png / .pdf
  out/alphamissense/am04_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLIN_ORDER = ["Benign", "Conflicting", "VUS", "P/LP", "Unknown"]
AM_ORDER = ["benign", "ambiguous", "pathogenic"]
CLIN_COLORS = {"Benign": "#1e8449", "Conflicting": "#d68910", "VUS": "#7f8c8d",
               "P/LP": "#c0392b", "Unknown": "#2874a6"}
AM_COLORS = {"benign": "#1e8449", "ambiguous": "#7f8c8d", "pathogenic": "#c0392b"}


def lighten(hexc: str, f: float = 0.60) -> str:
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b = (int(c + (255 - c) * f) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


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
    from matplotlib.lines import Line2D

    df = pd.read_csv(args.merged).dropna(subset=["am_pathogenicity"])
    overall = rho(df["ddg_ros"], df["ddg_tm"])

    say("=" * 70)
    say("SCATTER RE-ENCODED BY ALPHAMISSENSE")
    say("=" * 70)
    say(f"[data] {len(df)} clinical variants, Rosetta-ThermoMPNN rho = {overall:+.3f}")

    # ------------------------------------------------------------------ fig A
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    for label in AM_ORDER:
        sub = df[df["am_class"] == label]
        if not len(sub):
            continue
        ax.scatter(sub["ddg_ros"], sub["ddg_tm"], s=40, color=AM_COLORS[label],
                   alpha=0.8, edgecolors="white", linewidths=0.4, zorder=3,
                   label=f"{label}  (n={len(sub)})")

    ax.set_xlabel("Rosetta  ddG (REU, positive = destabilizing)", fontsize=10)
    ax.set_ylabel("ThermoMPNN  ddG (kcal/mol, positive = destabilizing)", fontsize=10)
    ax.set_title(f"The same 251 variants, coloured by AlphaMissense\n"
                 f"Rosetta\u2013ThermoMPNN \u03c1 = {overall:+.3f} overall",
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.22, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "am04_figA_by_alphamissense.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(args.out_dir / "am04_figA_by_alphamissense.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say("fig A  Rosetta-ThermoMPNN agreement within each AlphaMissense stratum")
    for label in AM_ORDER:
        sub = df[df["am_class"] == label]
        if len(sub) > 3:
            say(f"       {label:<12}n={len(sub):<5}rho = {rho(sub['ddg_ros'], sub['ddg_tm']):+.3f}")
        else:
            say(f"       {label:<12}n={len(sub):<5}too few for a correlation")

    # ------------------------------------------------------------------ fig B
    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    for clin in CLIN_ORDER:
        sub_c = df[df["cls"] == clin]
        for am in AM_ORDER:
            sub = sub_c[sub_c["am_class"] == am]
            if not len(sub):
                continue
            ax.scatter(sub["ddg_ros"], sub["ddg_tm"], s=52,
                       facecolors=lighten(CLIN_COLORS[clin]),
                       edgecolors=AM_COLORS[am], linewidths=1.7, zorder=3)

    ax.set_xlabel("Rosetta  ddG (REU, positive = destabilizing)", fontsize=10)
    ax.set_ylabel("ThermoMPNN  ddG (kcal/mol, positive = destabilizing)", fontsize=10)
    ax.set_title("Two independent classifications on one marker\n"
                 "fill = ClinVar   \u00b7   outline = AlphaMissense",
                 fontsize=11, loc="left")

    fill_handles = [
        Line2D([], [], marker="o", ls="none",
               markerfacecolor=lighten(CLIN_COLORS[c]), markeredgecolor="0.45",
               markeredgewidth=0.6, markersize=10,
               label=f"{c} (n={int((df['cls'] == c).sum())})")
        for c in CLIN_ORDER if (df["cls"] == c).any()
    ]
    leg1 = ax.legend(handles=fill_handles, title="fill = ClinVar", frameon=False,
                     fontsize=8, title_fontsize=8.5, loc="upper left")
    ax.add_artist(leg1)

    edge_handles = [
        Line2D([], [], marker="o", ls="none", markerfacecolor="white",
               markeredgecolor=AM_COLORS[a], markeredgewidth=1.9, markersize=10,
               label=f"{a} (n={int((df['am_class'] == a).sum())})")
        for a in AM_ORDER if (df["am_class"] == a).any()
    ]
    ax.legend(handles=edge_handles, title="outline = AlphaMissense", frameon=False,
              fontsize=8, title_fontsize=8.5, loc="lower right")

    ax.grid(alpha=0.22, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "am04_figB_dual_encoding.png", dpi=300,
                bbox_inches="tight")
    fig.savefig(args.out_dir / "am04_figB_dual_encoding.pdf", bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------- crosstab
    say()
    say("=" * 70)
    say("CROSSTAB  ClinVar (rows) x AlphaMissense (columns)")
    say("=" * 70)
    ct = pd.crosstab(df["cls"], df["am_class"]).reindex(
        index=CLIN_ORDER, columns=AM_ORDER, fill_value=0)
    say(ct.to_string())

    conflict = df[(df["cls"] == "Benign") & (df["am_class"] == "pathogenic")]
    say()
    say(f"ClinVar-Benign but AlphaMissense-pathogenic: {len(conflict)}")
    for _, r in conflict.sort_values("am_pathogenicity", ascending=False).iterrows():
        say(f"  {r['variant']:<8} am={r['am_pathogenicity']:.3f}"
            f"  Rosetta={r['ddg_ros']:.2f}  ThermoMPNN={r['ddg_tm']:.2f}")

    conflict2 = df[(df["cls"] == "P/LP") & (df["am_class"] != "pathogenic")]
    say()
    say(f"ClinVar-P/LP but not AlphaMissense-pathogenic: {len(conflict2)}")
    for _, r in conflict2.iterrows():
        say(f"  {r['variant']:<8} am={r['am_pathogenicity']:.3f} ({r['am_class']})")

    say()
    for name in ("am04_figA_by_alphamissense.png", "am04_figB_dual_encoding.png"):
        say(f"[out] {args.out_dir / name}")
    (args.out_dir / "am04_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
