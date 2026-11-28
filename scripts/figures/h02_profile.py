#!/usr/bin/env python3
"""
h02_profile.py — per-position fragility profile of dystrophin ABD1.

Replaces the 231 x 20 heatmap, which was uninformative by construction: percentile
ranks are uniform, so a percentile heatmap is a noise field, and at poster size
each cell is sub-millimetre.

Each position is collapsed to ONE number: the mean ddG over its 19 substitutions.
That is a real quantity, not a rank, so peaks are genuine hot spots.

Panels
  1  ThermoMPNN   mean ddG per position
  2  ESM-2        mean ddG per position  (= -mean LLR)
  3  both profiles z-scored and overlaid, to show whether the peaks coincide

Annotations
  dashed lines  the seven literature variants
  shaded band   Gln134-Asn137, the CH1-CH2 linker that melts into a turn in the
                closed state (Streeter 2025, master plan §3)
  Nothing else is shaded. The CH1/CH2 domain boundaries are NOT yet derived from
  an authoritative annotation (master plan §12 item 4); inventing them here would
  put an unverified claim into a figure.

Reads
  out/thermompnn/ddg_saturation.csv
  out/esm/ddg_esm.csv
Writes
  out/figures/h02_profile.png / .pdf
  out/figures/h02_profile.csv
  out/figures/h02_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POS_MIN, POS_MAX = 11, 242
EXCLUDED_POS = 188
LINKER = (134, 137)
LITERATURE = {18: "K18N", 54: "L54R", 165: "D165V", 168: "A168D",
              171: "A171P", 172: "L172H", 231: "Y231N"}


def spearman(x, y) -> float:
    a = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    b = pd.Series(np.asarray(y, float)).rank(method="average").to_numpy()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tm", type=Path, default=Path("out/thermompnn/ddg_saturation.csv"))
    ap.add_argument("--esm", type=Path, default=Path("out/esm/ddg_esm.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    positions = np.arange(POS_MIN, POS_MAX + 1)

    def profile(path: Path) -> pd.DataFrame:
        df = pd.read_csv(path)
        g = df.groupby("uniprot_pos")["ddg"].agg(
            mean="mean", median="median", max="max", n="count"
        )
        return g.reindex(positions)

    tm = profile(args.tm)
    esm = profile(args.esm)

    say("=" * 70)
    say("PER-POSITION PROFILE")
    say("=" * 70)
    for name, p in (("ThermoMPNN", tm), ("ESM-2", esm)):
        say(f"{name:<11} {int(p['n'].notna().sum())} positions, "
            f"n per position {int(p['n'].min())}-{int(p['n'].max())}")
        say(f"{'':<11} mean ddG range {p['mean'].min():+.3f} .. {p['mean'].max():+.3f}")

    both = tm["mean"].notna() & esm["mean"].notna()
    rho_mean = spearman(tm.loc[both, "mean"], esm.loc[both, "mean"])
    rho_max = spearman(tm.loc[both, "max"], esm.loc[both, "max"])
    say()
    say(f"[agreement] Spearman between the two MEAN profiles: {rho_mean:+.3f}")
    say(f"[agreement] Spearman between the two MAX  profiles: {rho_max:+.3f}")

    top = 10
    t_tm = list(tm["mean"].nlargest(top).index)
    t_esm = list(esm["mean"].nlargest(top).index)
    shared = sorted(set(t_tm) & set(t_esm))
    say()
    say(f"[top-{top}] ThermoMPNN: {t_tm}")
    say(f"[top-{top}] ESM-2     : {t_esm}")
    say(f"[top-{top}] shared    : {len(shared)}/{top} -> {shared}")
    say("           (a rank correlation is a whole-curve statistic; the top-N overlap")
    say("            is what a reader actually asks: do the two methods point at the")
    say("            same residues?)")

    z_tm = (tm["mean"] - tm["mean"].mean()) / tm["mean"].std()
    z_esm = (esm["mean"] - esm["mean"].mean()) / esm["mean"].std()

    out = pd.DataFrame({
        "uniprot_pos": positions,
        "tm_mean": tm["mean"].to_numpy(),
        "tm_max": tm["max"].to_numpy(),
        "esm_mean": esm["mean"].to_numpy(),
        "esm_max": esm["max"].to_numpy(),
        "z_tm": z_tm.to_numpy(),
        "z_esm": z_esm.to_numpy(),
    })
    out["z_diff"] = out["z_tm"] - out["z_esm"]
    out.to_csv(args.out_dir / "h02_profile.csv", index=False)

    # ------------------------------------------------------------------- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 0.85], "hspace": 0.18})

    for ax, series, colour, ylab, title in (
        (axes[0], tm["mean"], "#8c2d19",
         "mean ddG over 19 substitutions (REU)",
         "A   ThermoMPNN"),
        (axes[1], esm["mean"], "#1f3b73",
         "mean ddG = \u2212mean LLR",
         "B   ESM-2 (structure-free)"),
    ):
        ax.plot(positions, series.to_numpy(), lw=1.4, color=colour)
        ax.fill_between(positions, series.to_numpy(), series.min(),
                        color=colour, alpha=0.18, lw=0)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title, loc="left", fontsize=11, pad=6)
        ax.grid(alpha=0.22, lw=0.6)

    axes[2].plot(positions, z_tm.to_numpy(), lw=1.4, color="#8c2d19",
                 label="ThermoMPNN")
    axes[2].plot(positions, z_esm.to_numpy(), lw=1.4, color="#1f3b73",
                 label="ESM-2")
    axes[2].axhline(0, color="0.4", lw=0.7)
    axes[2].set_ylabel("z-score", fontsize=9)
    axes[2].set_title("C   both profiles z-scored  "
                      f"(Spearman \u03c1 = {rho_mean:+.3f})", loc="left",
                      fontsize=11, pad=6)
    axes[2].legend(frameon=False, fontsize=9, loc="upper right")
    axes[2].grid(alpha=0.22, lw=0.6)
    axes[2].set_xlabel("dystrophin ABD1 residue (UniProt numbering)", fontsize=10)

    ymax = axes[0].get_ylim()[1]
    for ax in axes:
        ax.axvspan(LINKER[0] - 0.5, LINKER[1] + 0.5, color="0.55", alpha=0.20, lw=0)
        ax.axvline(EXCLUDED_POS, color="0.5", lw=1.0, ls=":")
        for pos, name in LITERATURE.items():
            ax.axvline(pos, color="0.25", lw=0.7, ls="--", alpha=0.7)

    for pos, name in LITERATURE.items():
        axes[0].annotate(name, xy=(pos, ymax), xytext=(pos, ymax * 1.02),
                         rotation=90, fontsize=6.5, ha="center", va="bottom",
                         color="0.25")

    axes[0].annotate("Gln134\u2013Asn137 linker",
                     xy=(LINKER[0], ymax * 0.55), xytext=(LINKER[0] - 34, ymax * 0.62),
                     fontsize=7, color="0.3",
                     arrowprops=dict(arrowstyle="->", lw=0.6, color="0.45"))

    fig.suptitle("Per-position fragility of dystrophin ABD1, two independent methods\n"
                 f"{int(both.sum())} modelled positions, one value each",
                 fontsize=12, y=0.975)

    png = args.out_dir / "h02_profile.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "h02_profile.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say(f"[out] {png}")
    say(f"[out] {args.out_dir / 'h02_profile.csv'}")
    (args.out_dir / "h02_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
