#!/usr/bin/env python3
"""
h05_foldx_glypro.py — the FoldX arm's poster figure (v12 §7.5.6 test)

WHAT SENTENCE THIS FIGURE PROVES
  "The Gly/Pro inflation is Rosetta-specific. A second all-atom force field
   attenuates it exactly as much as a GNN and a sequence-only model do."

SUBSET DEFINITIONS (must travel with the figure)
  backbone-special   = (wt == "G") or (alt == "P"). Gly has no Cb and can reach
                       phi/psi no other residue can; Pro locks phi and the
                       preceding peptide bond. 14 Gly->X + 20 X->P = 34.
  upper_bound        = Rosetta's flag, mean d_fa_rep > 5.0 (Code Contract).
                       A rigid backbone cannot relieve a clash, so the ddG is an
                       upper bound on destabilisation, not a free energy.
                       THIS IS NOT A FOLDX OUTPUT. It stratifies a common
                       variant set; the caption must say so.
  other variants     = control, the complement of backbone-special.

DESIGN FIXES IN THIS VERSION
  * the FoldX-vs-ESM-2 note moved out of the plot area: it was covering the
    0.79 / 0.80 value labels the figure exists to show.
  * the "control level" label moved to the left margin: it collided with the
    control group's own value labels.

INPUT   out/foldx/glypro_percentiles.csv
OUTPUT  out/figures/foldx_glypro_bars.png / .pdf
"""

from __future__ import annotations

import csv
import os
from pathlib import Path


def find_repo_root(start: Path) -> Path:
    env = os.environ.get("ABD1_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for cand in [start, *start.parents]:
        if (cand / "scripts").is_dir() and (cand / "structures").is_dir():
            return cand
    raise SystemExit(f"FATAL: could not locate the project root from {start}")


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    root = find_repo_root(Path(__file__).resolve())
    src = root / "out" / "foldx" / "glypro_percentiles.csv"
    outdir = root / "out" / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise SystemExit(f"FATAL: {src} missing — run f03_compare.py first")

    with src.open(newline="") as fh:
        rows = list(csv.DictReader(fh))

    methods = ["Rosetta", "ThermoMPNN", "FoldX", "ESM2"]
    colours = {"Rosetta": "#1b4965", "ThermoMPNN": "#5fa8d3",
               "FoldX": "#e07a5f", "ESM2": "#81b29a"}
    labels = {
        "backbone_special": "backbone-special",
        "intersect_upper_bound": "upper bound ∩\nbackbone-special",
        "upper_bound_all": "upper bound (all)",
        "other": "other variants\n(control)",
    }
    subsets = [r["subset"] for r in rows]
    by = {r["subset"]: r for r in rows}

    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    x = np.arange(len(subsets))
    width = 0.2

    for i, m in enumerate(methods):
        vals = [float(by[s][m]) for s in subsets]
        bars = ax.bar(x + (i - 1.5) * width, vals, width,
                      label=m, color=colours[m], edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8.5)

    ax.axhspan(0.44, 0.49, color="grey", alpha=0.15, zorder=0)
    ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8, zorder=1)
    ax.text(-0.48, 0.425, "control level", fontsize=8, color="dimgrey",
            ha="left", va="top")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{labels[s]}\nn={by[s]['n']}" for s in subsets], fontsize=9)
    ax.set_ylabel("mean percentile rank\nwithin the 251 clinical variants", fontsize=9)
    ax.set_ylim(0, 1.06)
    ax.set_title("Gly/Pro inflation is Rosetta-specific:\n"
                 "a second all-atom force field attenuates like the ML methods",
                 fontsize=11)
    ax.legend(ncol=4, fontsize=9, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.15))
    ax.spines[["top", "right"]].set_visible(False)

    if "intersect_upper_bound" in by:
        u = by["intersect_upper_bound"]
        delta = abs(float(u["FoldX"]) - float(u["ESM2"]))
        fig.text(0.5, 0.015,
                 f"FoldX {float(u['FoldX']):.3f} vs ESM-2 {float(u['ESM2']):.3f}: "
                 f"indistinguishable (Δ = {delta:.3f})",
                 ha="center", fontsize=8.5, color="0.25")

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        p = outdir / f"foldx_glypro_bars.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"-> {p.relative_to(root)}")
    plt.close(fig)


if __name__ == "__main__":
    main()
