#!/usr/bin/env python3
"""
h05_pathogenicity_heatmap.py — the missense landscape coloured by classification,
not by percentile.

WHY THIS IS NOT A REPEAT OF h01
  h01 coloured a 231 x 20 grid by ddG PERCENTILE. Percentile ranks are uniform by
  construction, so the grid spread every colour evenly and showed nothing (§11.29).
  This script colours the same grid by a CATEGORICAL class, which is not uniform: over
  P11532, AlphaMissense calls 40.4 % pathogenic, 43.4 % benign and 16.2 % ambiguous.
  Structure is therefore possible.

FIG 1  full grid   231 positions x 20 substitutions, cell = AlphaMissense class.
                   The 251 clinical variants are ringed. This is the landscape.
FIG 2  strip       two tracks along the sequence: mean ddG per position (ThermoMPNN),
                   and the composition of AlphaMissense classes per position. This is
                   the readable version of the same information.

Reads
  data/alphamissense/dmd_alphamissense.tsv
  out/alphamissense/am01_merged.csv
Writes
  out/figures/h05_grid.png / .pdf
  out/figures/h05_strip.png / .pdf
  out/figures/h05_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POS_MIN, POS_MAX = 11, 242
EXCLUDED_POS = 188
AM_ORDER = ["benign", "ambiguous", "pathogenic"]
AM_COLORS = {"benign": "#1e8449", "ambiguous": "#b8b8b8", "pathogenic": "#b03a2e"}
SUBS = ["A", "V", "L", "I", "M", "F", "W", "Y",
        "S", "T", "N", "Q", "C",
        "D", "E", "K", "R", "H",
        "P", "G"]
SUB_INDEX = {s: i for i, s in enumerate(SUBS)}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--am", type=Path,
                    default=Path("data/alphamissense/dmd_alphamissense.tsv"))
    ap.add_argument("--clin", type=Path,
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
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    # ------------------------------------------------------------------ data
    am = pd.read_csv(args.am, sep="\t")
    am["uniprot_id"] = am["uniprot_id"].astype(str).str.strip()
    am = am[am["uniprot_id"] == "P11532"].copy()
    am["protein_variant"] = am["protein_variant"].astype(str).str.strip()
    parsed = am["protein_variant"].str.extract(r"^([A-Z])(\d+)([A-Z])$")
    parsed.columns = ["wt", "pos", "alt"]
    am["wt"], am["alt"] = parsed["wt"], parsed["alt"]
    am["pos"] = pd.to_numeric(parsed["pos"], errors="coerce")
    am = am.dropna(subset=["pos"])
    am["pos"] = am["pos"].astype(int)
    am = am[(am["pos"] >= POS_MIN) & (am["pos"] <= POS_MAX) & (am["pos"] != EXCLUDED_POS)]
    am["am_class"] = am["am_class"].astype(str).str.strip()

    positions = np.array([p for p in range(POS_MIN, POS_MAX + 1) if p != EXCLUDED_POS])
    pos_index = {p: i for i, p in enumerate(positions)}

    say("=" * 70)
    say("PATHOGENICITY HEATMAP")
    say("=" * 70)
    say(f"[data] {len(am)} substitutions over {len(positions)} positions")
    say(f"[class] {am['am_class'].value_counts().to_dict()}")

    # 20 x n_pos matrix of class codes: 0 benign, 1 ambiguous, 2 pathogenic
    code = {c: i for i, c in enumerate(AM_ORDER)}
    grid = np.full((len(SUBS), len(positions)), np.nan)
    for _, r in am.iterrows():
        if r["alt"] in SUB_INDEX and r["pos"] in pos_index:
            grid[SUB_INDEX[r["alt"]], pos_index[r["pos"]]] = code.get(r["am_class"], np.nan)

    filled = int(np.isfinite(grid).sum())
    say(f"[grid] {grid.shape[0]} substitutions x {grid.shape[1]} positions = "
        f"{grid.size} cells, {filled} filled")

    # ------------------------------------------------------------------- fig 1
    cmap = ListedColormap([AM_COLORS[c] for c in AM_ORDER])
    cmap.set_bad("white")
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    fig, ax = plt.subplots(figsize=(15.0, 5.2))
    mesh = ax.pcolormesh(np.arange(len(positions) + 1), np.arange(len(SUBS) + 1),
                         grid, cmap=cmap, norm=norm, shading="flat",
                         rasterized=True)
    ax.set_yticks(np.arange(len(SUBS)) + 0.5)
    ax.set_yticklabels(SUBS, fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_ylabel("substituted residue", fontsize=10)

    tick_idx = [i for i, p in enumerate(positions) if p % 20 == 0]
    ax.set_xticks(np.array(tick_idx) + 0.5)
    ax.set_xticklabels([str(positions[i]) for i in tick_idx], fontsize=8)
    ax.set_xlabel("dystrophin ABD1 residue (UniProt numbering)", fontsize=10)

    clin = pd.read_csv(args.clin)
    if "bs" not in clin.columns:
        clin["bs"] = (clin["wt"] == "G") | (clin["alt"] == "P")
    cx, cy = [], []
    for _, r in clin.iterrows():
        if r["pos"] if "pos" in r else None:
            pass
    for _, r in clin.iterrows():
        p = int(r["uniprot_pos"])
        if p in pos_index and str(r["alt"]) in SUB_INDEX:
            cx.append(pos_index[p] + 0.5)
            cy.append(SUB_INDEX[str(r["alt"])] + 0.5)
    ax.scatter(cx, cy, s=16, facecolors="none", edgecolors="#111111",
               linewidths=0.7, zorder=5)

    handles = [Patch(facecolor=AM_COLORS[c], label=c) for c in AM_ORDER]
    handles.append(Line2D([], [], marker="o", ls="none", markerfacecolor="none",
                          markeredgecolor="#111111", markeredgewidth=0.8,
                          markersize=5,
                          label=f"clinical variant (n={len(cx)})"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, fontsize=9)

    ax.set_title("AlphaMissense class for every substitution in the modelled ABD1 region\n"
                 "white = not scored (the wild-type residue itself, and position 188)",
                 fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(args.out_dir / "h05_grid.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "h05_grid.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------- fig 2
    tm = clin[["uniprot_pos", "ddg_tm"]].groupby("uniprot_pos")["ddg_tm"].mean()
    mean_ddg = np.array([tm.get(p, np.nan) for p in positions])

    counts = {c: np.zeros(len(positions)) for c in AM_ORDER}
    for c in AM_ORDER:
        sub = am[am["am_class"] == c]
        for p, n in sub["pos"].value_counts().items():
            if p in pos_index:
                counts[c][pos_index[p]] = n
    total = sum(counts.values())
    frac = {c: np.divide(counts[c], total, out=np.zeros_like(total), where=total > 0)
            for c in AM_ORDER}

    fig, axes = plt.subplots(2, 1, figsize=(15.0, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.1], "hspace": 0.18})

    ax = axes[0]
    ax.plot(positions, mean_ddg, lw=1.3, color="#b03a2e")
    ax.fill_between(positions, mean_ddg, np.nanmin(mean_ddg), color="#b03a2e",
                    alpha=0.18, lw=0)
    ax.set_ylabel("mean ddG\n(ThermoMPNN)", fontsize=9)
    ax.set_title("Per-position fragility and pathogenicity composition",
                 fontsize=11, loc="left")
    ax.grid(alpha=0.2, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax = axes[1]
    bottom = np.zeros(len(positions))
    for c in AM_ORDER:
        ax.bar(positions, frac[c], bottom=bottom, width=1.0,
               color=AM_COLORS[c], linewidth=0, label=c)
        bottom += frac[c]
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of the 19\nsubstitutions", fontsize=9)
    ax.set_xlabel("dystrophin ABD1 residue (UniProt numbering)", fontsize=10)
    ax.set_xlim(positions[0] - 0.5, positions[-1] + 0.5)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.savefig(args.out_dir / "h05_strip.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "h05_strip.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say("[out] h05_grid.png   full 20 x 231 categorical map")
    say("[out] h05_strip.png  per-position ddG track + class composition")
    (args.out_dir / "h05_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
