#!/usr/bin/env python3
"""
P8 - The Gly/Pro penalty is Rosetta's, not physics' (claim S5).

Left   Rosetta energy-term decomposition by residue class. Proline is charged
       through bonded geometry, glycine through rotamer strain. Two mechanisms,
       one conclusion.
Right  The same Gly/Pro subset scored by four methods as percentiles. A second
       all-atom force field (FoldX) attenuates the penalty as much as a graph
       neural network and a structure-free language model do.

THE EXCLUSION LIST IS APPLIED HERE. ddg_clin277_v3.csv holds 253 rows, not 251:
G47W and S162R are still in it. One of them (G47W, a Gly->X variant) carries
ddg = +22,928, and on the raw file it drags the Gly->X fa_rep mean from 5.55 to
174.16. That is trap §11.14 exactly - a single catastrophic outlier destroys any
mean - and it is why the exclusion is an explicit list rather than a threshold.

Env: abd1
Out: out/final/P8_glypro_negative_control.png / .pdf / .txt
Run: python scripts/figures/p8_glypro_negative_control.py
     python scripts/figures/p8_glypro_negative_control.py --diagnose
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "out" / "final"
STEM = "P8_glypro_negative_control"

TERM_CSV = ROOT / "out" / "rosetta" / "ddg_clin277_v3.csv"
GLYPRO_CSV = ROOT / "out" / "foldx" / "glypro_percentiles.csv"

EXCLUDE = {"G47W", "S162R"}   # numerical failures, excluded before any statistic

TERMS = ["fa_rep", "cart_bonded", "omega", "fa_dun", "p_aa_pp", "fa_sol", "fa_atr"]
GROUPS = ["Gly->X", "X->P", "other"]
GROUP_LABEL = {"Gly->X": "Gly$\\rightarrow$X", "X->P": "X$\\rightarrow$P",
               "other": "other"}
GROUP_COLOR = {"Gly->X": "#2166ac", "X->P": "#b2182b", "other": "#9e9e9e"}

# display name -> column in glypro_percentiles.csv, in poster order
METHODS = [("Rosetta", "Rosetta"), ("FoldX", "FoldX"),
           ("ThermoMPNN", "ThermoMPNN"), ("ESM-2", "ESM2")]
METHOD_COLOR = {"Rosetta": "#2166ac", "FoldX": "#762a83",
                "ThermoMPNN": "#1b7837", "ESM-2": "#d6604d"}

SUBSET_LABEL = {
    "backbone_special": "backbone-special\n(Gly$\\rightarrow$X or X$\\rightarrow$P)",
    "intersect_upper_bound": "backbone-special\n$\\cap$ upper bound",
    "upper_bound_all": "all upper bounds",
    "other": "all other variants\n(control)",
}

# v12 §7.4, for the drift check only - never the plotted value
REF_TERMS = {
    "fa_rep":      {"Gly->X": 5.55,  "X->P": 10.74, "other": 0.26},
    "cart_bonded": {"Gly->X": 0.34,  "X->P": 7.90,  "other": -0.75},
    "omega":       {"Gly->X": 1.25,  "X->P": 4.02,  "other": 0.14},
    "fa_dun":      {"Gly->X": 5.42,  "X->P": 1.24,  "other": 1.18},
    "p_aa_pp":     {"Gly->X": 2.23,  "X->P": 1.22,  "other": 0.39},
    "fa_sol":      {"Gly->X": -1.30, "X->P": -2.19, "other": -0.67},
    "fa_atr":      {"Gly->X": 3.57,  "X->P": 5.37,  "other": 3.19},
}

INK = "#222222"
GREY = "#666666"


def residue_group(wt: str, mut: str) -> str:
    """Disjoint: a G->P variant is counted once, under X->P, where proline dominates."""
    if str(mut).upper() == "P":
        return "X->P"
    if str(wt).upper() == "G":
        return "Gly->X"
    return "other"


def term_table():
    if not TERM_CSV.exists():
        print(f"[FATAL] {TERM_CSV.relative_to(ROOT)} missing.")
        return None, None, None

    raw = pd.read_csv(TERM_CSV)
    need = {"wt", "mut", "variant"}
    if not need <= set(raw.columns):
        print(f"[FATAL] {TERM_CSV.name} lacks {need - set(raw.columns)}")
        return None, None, None
    print(f"[rows] {TERM_CSV.name}: {len(raw)} raw rows")

    raw["_group"] = [residue_group(w, m) for w, m in zip(raw["wt"], raw["mut"])]
    raw_counts = {g: int(raw.loc[raw["_group"] == g, "variant"].nunique()) for g in GROUPS}
    print(f"[rows] before exclusion: {raw_counts}")

    df = raw[~raw["variant"].astype(str).isin(EXCLUDE)].copy()
    n_dropped = raw["variant"].nunique() - df["variant"].nunique()
    print(f"[rows] excluded {n_dropped} variants {sorted(EXCLUDE)} -> "
          f"{df['variant'].nunique()} remain")

    counts = {g: int(df.loc[df["_group"] == g, "variant"].nunique()) for g in GROUPS}
    print(f"[rows] after exclusion: {counts}")

    table: dict[str, dict[str, float]] = {}
    raw_table: dict[str, dict[str, float]] = {}
    for term in TERMS:
        a, b = f"{term}_wt", f"{term}_mut"
        if a not in df.columns or b not in df.columns:
            print(f"[term] {term}: columns missing, skipped")
            continue
        for src, dst in ((raw, raw_table), (df, table)):
            d = src.copy()
            d["_d"] = d[b].astype(float) - d[a].astype(float)
            pv = d.groupby(["variant", "_group"])["_d"].mean().reset_index()
            dst[term] = {g: float(pv.loc[pv["_group"] == g, "_d"].mean())
                         for g in GROUPS if (pv["_group"] == g).any()}
    return table, counts, raw_table


def glypro_table():
    if not GLYPRO_CSV.exists():
        print(f"[FATAL] {GLYPRO_CSV.relative_to(ROOT)} missing.")
        return None
    return pd.read_csv(GLYPRO_CSV)


def diagnose(table, counts, raw_table, gp) -> None:
    print("\nmean delta per term (251 after exclusion) vs the v12 §7.4 value")
    worst = 0.0
    for term in TERMS:
        if term not in table:
            continue
        for g in GROUPS:
            if g not in table[term]:
                continue
            got = table[term][g]
            ref = REF_TERMS.get(term, {}).get(g)
            if ref is None:
                print(f"  {term:<12}{g:<10}{got:7.2f}")
                continue
            d = abs(got - ref)
            worst = max(worst, d)
            flag = "" if d < 0.05 else "  <-- DIFFERS"
            print(f"  {term:<12}{g:<10}{got:7.2f}   note {ref:6.2f}{flag}")
    print(f"  worst |difference| = {worst:.3f}")

    if raw_table:
        print("\nsame means on the raw 253 rows (no exclusion) - the outlier trap")
        for term in ("fa_rep", "fa_atr", "fa_sol"):
            if term in raw_table and term in table:
                print(f"  {term:<12}Gly->X  raw {raw_table[term]['Gly->X']:9.2f}   "
                      f"excluded {table[term]['Gly->X']:7.2f}")

    print(f"\n{GLYPRO_CSV.relative_to(ROOT)}")
    if gp is not None:
        print("  subsets:", list(gp["subset"]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", action="store_true")
    args = ap.parse_args()

    table, counts, raw_table = term_table()
    gp = glypro_table()
    if args.diagnose:
        diagnose(table, counts, raw_table, gp)
        return 0
    if table is None or gp is None:
        return 1

    OUTDIR.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 7.0),
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})

    # ---------------- A: energy terms ----------------
    terms = [t for t in TERMS if t in table]
    x = np.arange(len(terms))
    w = 0.26
    for k, g in enumerate(GROUPS):
        vals = [table[t].get(g, np.nan) for t in terms]
        ax1.bar(x + (k - 1) * w, vals, width=w * 0.92, color=GROUP_COLOR[g],
                edgecolor="black", linewidth=0.5,
                label=f"{GROUP_LABEL[g]} (n = {counts.get(g, 0)})", zorder=2)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(terms, fontsize=8.6, rotation=18, ha="right")
    ax1.set_ylabel("mean $\\Delta$ energy term  (REU, positive = penalised)", fontsize=8.8)
    ax1.set_title("A  Where the penalty is charged  (Rosetta, cartesian protocol)",
                  fontsize=10, loc="left", fontweight="bold", pad=30)
    ax1.set_ylim(top=ax1.get_ylim()[1] * 1.10)
    # legend above the axes: inside it, it sat on the tallest bar and swallowed
    # the annotation text
    ax1.legend(frameon=False, fontsize=8.2, loc="lower left",
               bbox_to_anchor=(0.0, 1.005), ncol=3, handletextpad=0.4,
               columnspacing=1.6)
    ax1.grid(axis="y", ls=":", lw=0.55, alpha=0.5, zorder=0)
    for side in ("top", "right"):
        ax1.spines[side].set_visible(False)

    if "cart_bonded" in terms:
        i_cb = terms.index("cart_bonded")
        ax1.annotate("proline:\nbonded geometry",
                     xy=(i_cb + 0.0, table["cart_bonded"]["X->P"]),
                     xytext=(i_cb + 0.42, table["cart_bonded"]["X->P"] + 1.9),
                     fontsize=7.6, color=GROUP_COLOR["X->P"], linespacing=1.4,
                     arrowprops=dict(arrowstyle="->", color=GROUP_COLOR["X->P"], lw=0.8))
    if "fa_dun" in terms:
        i_fd = terms.index("fa_dun")
        ax1.annotate("glycine:\nrotamer strain",
                     xy=(i_fd - w, table["fa_dun"]["Gly->X"]),
                     xytext=(i_fd - 1.05, table["fa_dun"]["Gly->X"] + 2.4),
                     fontsize=7.6, color=GROUP_COLOR["Gly->X"], linespacing=1.4,
                     arrowprops=dict(arrowstyle="->", color=GROUP_COLOR["Gly->X"], lw=0.8))

    # ---------------- B: four-method percentiles ----------------
    meth = [(n, c) for n, c in METHODS if c in gp.columns]
    subs = list(gp["subset"])
    xs = np.arange(len(subs))
    w2 = 0.8 / max(len(meth), 1)
    control = None
    if "other" in subs:
        control = float(gp.loc[gp["subset"] == "other", [c for _, c in meth]].to_numpy().mean())

    for j, (name, col) in enumerate(meth):
        vals = gp[col].astype(float).to_numpy()
        ax2.bar(xs + (j - (len(meth) - 1) / 2) * w2, vals, width=w2 * 0.9,
                color=METHOD_COLOR[name], edgecolor="black", linewidth=0.4,
                label=name, zorder=2)
        for xi, v in zip(xs, vals):
            ax2.text(xi + (j - (len(meth) - 1) / 2) * w2, v + 0.012, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=6.8, color=INK)

    if control is not None:
        ax2.axhline(control, color="#444444", lw=1.0, ls="--", zorder=3)
        ax2.text(len(subs) - 0.45, control + 0.02, "control level",
                 ha="right", va="bottom", fontsize=7.2, color="#444444")

    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{SUBSET_LABEL.get(s, s)}\nn = {int(n)}"
                         for s, n in zip(subs, gp["n"])],
                        fontsize=7.6, linespacing=1.5)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("median percentile within the clinical set", fontsize=8.8)
    ax2.set_title("B  Four methods on the same subsets", fontsize=10, loc="left",
                  fontweight="bold", pad=30)
    ax2.legend(frameon=False, fontsize=8.0, ncol=4, loc="lower left",
               bbox_to_anchor=(0.0, 1.005), handletextpad=0.4, columnspacing=1.2)
    ax2.grid(axis="y", ls=":", lw=0.55, alpha=0.5, zorder=0)
    for side in ("top", "right"):
        ax2.spines[side].set_visible(False)

    fig.suptitle("P8  The Gly/Pro penalty is Rosetta's, not physics'",
                 fontsize=12.5, fontweight="bold", x=0.045, ha="left", y=0.972)
    fig.text(0.045, 0.918,
             "A second all-atom force field attenuates the penalty as much as a graph neural "
             "network and a structure-free language model do. All four still rank these "
             "variants well above the control, so they remain genuinely severe.",
             fontsize=9.0, color="#444444")
    fig.text(0.012, 0.030,
             "Groups are disjoint here, so a G->P variant counts once, under X->P. "
             "v12 §7.4 lists Gly->X 14 and X->P 20, which sum to 34 - the union of the two "
             "rules - so its group sizes overlap and its 'other = 218' is 217 by this rule.",
             fontsize=6.8, color="dimgrey")
    fig.subplots_adjust(left=0.062, right=0.985, top=0.800, bottom=0.150, wspace=0.24)

    for ext in ("png", "pdf"):
        p = OUTDIR / f"{STEM}.{ext}"
        fig.savefig(p, dpi=300)
        print(f"\nwrote {p.relative_to(ROOT)}")
    plt.close(fig)

    # ---------------- sibling .txt ----------------
    L: list[str] = []
    L.append(f"{STEM} - figure record")
    L.append(f"generated {dt.datetime.now().isoformat(timespec='seconds')}")
    L.append("script    scripts/figures/p8_glypro_negative_control.py")
    L.append(f"files     {STEM}.png  {STEM}.pdf")
    L.append("")
    L.append("CLAIM (S5)")
    L.append("  Rosetta inflates Gly->X and X->P through backbone terms. A second")
    L.append("  all-atom force field does not reproduce that inflation, so the penalty")
    L.append("  belongs to the Rosetta cartesian protocol rather than to physics-based")
    L.append("  scoring in general. The variants remain genuinely severe under all four")
    L.append("  methods.")
    L.append("")
    L.append(f"SOURCES {TERM_CSV.relative_to(ROOT)}   (per-replicate, Rosetta v3)")
    L.append(f"        {GLYPRO_CSV.relative_to(ROOT)}   (percentiles by subset)")
    L.append(f"  EXCLUSIONS APPLIED: {sorted(EXCLUDE)}")
    L.append("")
    L.append(f"GROUP SIZES (disjoint rule)  {counts}")
    L.append("")
    L.append("MEAN DELTA ENERGY TERM (REU)")
    L.append("  " + f"{'term':<14}" + "".join(f"{GROUP_LABEL[g]:>20}" for g in GROUPS))
    for t in terms:
        L.append(f"  {t:<14}" + "".join(f"{table[t].get(g, float('nan')):>20.2f}"
                                         for g in GROUPS))
    L.append("")
    if raw_table:
        L.append("THE OUTLIER TRAP, MEASURED")
        L.append("  On the raw 253 rows, before the exclusion list:")
        for term in ("fa_rep", "fa_atr", "fa_sol"):
            if term in raw_table:
                L.append(f"    {term:<12}Gly->X  raw {raw_table[term]['Gly->X']:9.2f}"
                         f"   vs {table[term]['Gly->X']:6.2f} after exclusion")
        L.append("  One variant (G47W, ddG = +22,928) moves the fa_rep mean by a factor")
        L.append("  of 31. This is why the exclusion is an explicit list, not a threshold.")
        L.append("")
    L.append("'OTHER' COLUMN vs v12 §7.4")
    L.append("  All 14 backbone-special values reproduce exactly. The 'other' column")
    L.append("  differs by up to 0.22 (fa_rep 0.04 here vs 0.26 in the note). Arithmetic")
    L.append("  points to the note's 'other = 218' group still containing S162R:")
    L.append("  (217 x 0.04 + x)/218 = 0.26 gives x ~ 48, and S162R's d_fa_rep is +46.8.")
    L.append("  The note therefore applied half its exclusion list. Our numbers use both.")
    L.append("  Nothing visible changes: 'other' is the control bar.")
    L.append("")
    L.append("FOUR-METHOD PERCENTILES BY SUBSET")
    for _, row in gp.iterrows():
        vals = "   ".join(f"{n} {float(row[c]):.3f}" for n, c in meth)
        L.append(f"  {row['subset']:<24} n = {int(row['n']):<4} {vals}")
    L.append("")
    L.append("NOT CLAIMED")
    L.append("  - 'physics-based scoring inflates Gly/Pro most': falsified by these numbers")
    L.append("  - that the Gly/Pro variants are 'upper bounds in disguise': a sequence-only")
    L.append("    model also ranks them high, and the control sits near 0.47")
    L.append("  - any single-variant backbone_share value (L54R swings 30.9 -> 13.8 -> 28.4 %)")
    L.append("")
    L.append("KNOWN LIMITATION")
    L.append("  The mechanism behind the Rosetta inflation is measured, not explained.")
    L.append("  FoldX's scale is compressed (A171P 11.54 vs Rosetta 44.29); percentiles are")
    L.append("  compression-invariant, so the comparison holds, but this is unchecked.")
    (OUTDIR / f"{STEM}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {(OUTDIR / f'{STEM}.txt').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
