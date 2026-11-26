#!/usr/bin/env python3
"""
h01_heatmap.py — the 231 x 19 ddG landscape, two independent methods side by side.

Panels
  A  ThermoMPNN   percentile rank within the 4,389-value space
  B  ESM-2        percentile rank within the same space
  C  A - B        where the two methods disagree

Percentiles rather than raw values: the tools span incomparable ranges
(ThermoMPNN -1.0..+4.2 kcal/mol, ESM-2 LLR -15.9..+7.1) and master plan §7.2
requires rank-only comparison.

Markers
  circle    the seven literature variants        (known_panel == YES)
  square    the seven ClinVar P/LP variants
  triangle  the 34 clinical variants that are backbone-special (wt == 'G' or alt == 'P')

Structural shading
  vertical bands   positions whose wild type is Gly (the Gly->X half of §7.5.6)
  horizontal band  the Pro row (the X->P half)
  Together these cover the whole backbone-special space, not only the 34 clinical
  instances of it.

Reads
  out/thermompnn/ddg_saturation.csv
  out/esm/ddg_esm.csv
  out/rosetta/ddg_clin277_v3_summary.csv
  out/variant_annotations.csv
Writes
  out/figures/h01_landscape.png
  out/figures/h01_landscape.pdf
  out/figures/h01_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Physicochemical grouping. Order matters: it is the y-axis.
SUBS = [
    "A", "V", "L", "I", "M", "F", "W", "Y",      # hydrophobic
    "S", "T", "N", "Q", "C",                      # polar
    "D", "E", "K", "R", "H",                      # charged
    "P", "G",                                      # backbone-special
]
SUB_INDEX = {s: i for i, s in enumerate(SUBS)}

POS_MIN, POS_MAX = 11, 242
EXCLUDED_POS = 188
EXCLUDE_VARIANTS = {"G47W", "S162R"}


def classify(sig) -> str:
    if sig is None or (isinstance(sig, float) and np.isnan(sig)):
        return "Unknown"
    s = str(sig).strip()
    if s in ("-", "", "nan"):
        return "Unknown"
    if "Conflicting" in s:
        return "Conflicting"
    low = s.lower()
    if "pathogenic" in low:
        return "P/LP"
    if "benign" in low:
        return "Benign"
    if "uncertain" in low:
        return "VUS"
    return "Unknown"


def build_matrix(df: pd.DataFrame, col: str) -> np.ndarray:
    """(n_subs, n_positions) matrix of col; NaN where the cell does not exist."""
    positions = np.arange(POS_MIN, POS_MAX + 1)
    pos_index = {p: i for i, p in enumerate(positions)}
    mat = np.full((len(SUBS), len(positions)), np.nan)
    for _, r in df.iterrows():
        p, a = int(r["uniprot_pos"]), str(r["alt"])
        if p not in pos_index or a not in SUB_INDEX:
            continue
        mat[SUB_INDEX[a], pos_index[p]] = r[col]
    return mat


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tm", type=Path, default=Path("out/thermompnn/ddg_saturation.csv"))
    ap.add_argument("--esm", type=Path, default=Path("out/esm/ddg_esm.csv"))
    ap.add_argument("--ros", type=Path,
                    default=Path("out/rosetta/ddg_clin277_v3_summary.csv"))
    ap.add_argument("--ann", type=Path, default=Path("out/variant_annotations.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    # ------------------------------------------------------------------- load
    tm = pd.read_csv(args.tm)
    esm = pd.read_csv(args.esm)
    say(f"[load] ThermoMPNN {len(tm)} rows, ESM-2 {len(esm)} rows")

    # percentile ranks within each tool's own full space
    tm["pct"] = tm["ddg"].rank(pct=True)
    esm["pct"] = esm["ddg"].rank(pct=True)

    key = ["uniprot_pos", "wt", "alt"]
    both = tm[key + ["pct"]].merge(
        esm[key + ["pct"]], on=key, how="inner", suffixes=("_tm", "_esm")
    )
    say(f"[merge] {len(both)} cells present in both tools")

    r = pd.Series(both["pct_tm"]).rank().corr(pd.Series(both["pct_esm"]).rank())
    say(f"[check] Spearman between the two percentile maps: {r:+.3f} "
        f"(expect ~0.69, matching e02)")

    mat_tm = build_matrix(both.rename(columns={"pct_tm": "v"}), "v")
    mat_esm = build_matrix(both.rename(columns={"pct_esm": "v"}), "v")
    mat_diff = mat_tm - mat_esm

    n_filled = int(np.isfinite(mat_tm).sum())
    say(f"[grid] {mat_tm.shape[0]} substitutions x {mat_tm.shape[1]} positions "
        f"= {mat_tm.size} cells, {n_filled} filled "
        f"({mat_tm.size - n_filled} are the wt==alt diagonal and position {EXCLUDED_POS})")

    # ------------------------------------------------------------- overlay sets
    ros = pd.read_csv(args.ros).rename(columns={"mut": "alt"})
    ros = ros[~ros["variant"].isin(EXCLUDE_VARIANTS)]
    ann = pd.read_csv(args.ann)
    ann_key = ann[key + ["known_panel"]].drop_duplicates(subset=key)
    clin = ros.merge(ann_key, on=key, how="left")

    clin["cls"] = clin["clinvar_sig"].map(classify)
    clin["in_panel"] = clin["known_panel"].fillna("").astype(str).str.upper().eq("YES")
    clin["bs"] = (clin["wt"] == "G") | (clin["alt"] == "P")

    literature = clin[clin["in_panel"]]
    plp = clin[clin["cls"] == "P/LP"]
    bs = clin[clin["bs"]]

    say()
    say(f"[overlay] clinical variants {len(clin)}")
    say(f"          literature panel {len(literature)}: "
        f"{', '.join(sorted(literature['variant']))}")
    say(f"          P/LP {len(plp)}: {', '.join(sorted(plp['variant']))}")
    say(f"          backbone-special {len(bs)}")
    if len(clin) != 251 or len(literature) != 7 or len(plp) != 7 or len(bs) != 34:
        say("!! WARNING: expected 251 / 7 / 7 / 34 -- check the exclusion list")

    def coords(frame):
        return ([int(p) for p in frame["uniprot_pos"]],
                [SUB_INDEX.get(str(a), np.nan) for a in frame["alt"]])

    # ------------------------------------------------------------------- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    positions = np.arange(POS_MIN, POS_MAX + 1)
    xe = np.concatenate([[positions[0] - 0.5], positions + 0.5])
    ye = np.arange(len(SUBS) + 1) - 0.5

    fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1], "hspace": 0.22})

    labels = [
        "A   ThermoMPNN  (percentile within 4,389 predictions)",
        "B   ESM-2 LLR   (percentile within 4,389 predictions)",
        "C   A \u2212 B    (positive = ThermoMPNN ranks it higher)",
    ]
    for ax, mat, label in zip(axes[:2], [mat_tm, mat_esm], labels[:2]):
        mesh = ax.pcolormesh(xe, ye, mat, cmap="magma", vmin=0, vmax=1,
                             shading="flat", rasterized=True)
        ax.set_ylabel("mutant residue", fontsize=9)
        ax.set_title(label, loc="left", fontsize=11, pad=6)

    mesh_c = axes[2].pcolormesh(xe, ye, mat_diff, cmap="RdBu_r", vmin=-0.5, vmax=0.5,
                                shading="flat", rasterized=True)
    axes[2].set_ylabel("mutant residue", fontsize=9)
    axes[2].set_title(labels[2], loc="left", fontsize=11, pad=6)
    axes[2].set_xlabel("dystrophin ABD1 residue (UniProt numbering)", fontsize=10)

    # structural shading: Gly positions (vertical) and the Pro row (horizontal)
    gly_positions = sorted(both.loc[both["wt"] == "G", "uniprot_pos"].unique())
    for ax in axes:
        for gp in gly_positions:
            ax.axvspan(gp - 0.5, gp + 0.5, color="white", alpha=0.10, lw=0, zorder=2)
        ax.axhspan(SUB_INDEX["P"] - 0.5, SUB_INDEX["P"] + 0.5,
                   color="white", alpha=0.10, lw=0, zorder=2)
        ax.axvline(EXCLUDED_POS, color="white", lw=1.6, ls=":", zorder=4)
        ax.set_yticks(range(len(SUBS)))
        ax.set_yticklabels(SUBS, fontsize=7)
        ax.tick_params(axis="y", length=0)

    # markers, drawn on all three panels
    styles = [
        (bs,         "o", "none", "cyan",   0.9, 2),   # triangle -> see below
        (literature, "o", "none", "white",  1.6, 5),
        (plp,        "s", "none", "black",  1.3, 6),
    ]
    for ax in axes:
        coords_bs = coords(bs)
        ax.scatter(*coords_bs, marker="^", s=34, facecolors="none",
                   edgecolors="cyan", linewidths=0.9, zorder=5)
        coords_lit = coords(literature)
        ax.scatter(*coords_lit, marker="o", s=70, facecolors="none",
                   edgecolors="white", linewidths=1.6, zorder=6)
        coords_plp = coords(plp)
        ax.scatter(*coords_plp, marker="s", s=70, facecolors="none",
                   edgecolors="black", linewidths=1.3, zorder=7)

    axes[2].annotate(f"UniProt {EXCLUDED_POS} (C188S) excluded",
                     xy=(EXCLUDED_POS, len(SUBS) - 1.6),
                     xytext=(EXCLUDED_POS - 26, len(SUBS) + 1.4),
                     fontsize=7, color="0.35",
                     arrowprops=dict(arrowstyle="-", lw=0.6, color="0.5"))

    # colorbars
    cax1 = fig.add_axes([0.915, 0.66, 0.012, 0.24])
    fig.colorbar(mesh, cax=cax1).set_label("percentile", fontsize=8)
    cax2 = fig.add_axes([0.915, 0.30, 0.012, 0.24])
    fig.colorbar(mesh_c, cax=cax2).set_label("percentile difference", fontsize=8)

    # legend
    handles = [
        Line2D([], [], marker="o", ls="none", markerfacecolor="none",
               markeredgecolor="white", markeredgewidth=1.6, markersize=8,
               label="literature panel  (n=7)"),
        Line2D([], [], marker="s", ls="none", markerfacecolor="none",
               markeredgecolor="black", markeredgewidth=1.3, markersize=8,
               label="ClinVar P/LP  (n=7)"),
        Line2D([], [], marker="^", ls="none", markerfacecolor="none",
               markeredgecolor="cyan", markeredgewidth=0.9, markersize=7,
               label="backbone-special clinical  (n=34)"),
        Patch(facecolor="0.5", alpha=0.35,
              label="white bands = Gly columns and the Pro row"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 0.005))

    fig.suptitle(
        f"Dystrophin ABD1 missense landscape: {len(both)} variants, two independent methods\n"
        f"Spearman between the two maps = {r:+.3f}",
        fontsize=12, y=0.975,
    )

    png = args.out_dir / "h01_landscape.png"
    pdf = args.out_dir / "h01_landscape.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    say()
    say(f"[out] {png}")
    say(f"[out] {pdf}")
    (args.out_dir / "h01_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
