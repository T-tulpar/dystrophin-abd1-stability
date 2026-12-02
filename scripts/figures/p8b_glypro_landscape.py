#!/usr/bin/env python3
"""
P8b - Gly/Pro landscape, for the talk. NOT FOR THE POSTER.

Three panels in one row, 3:1, too wide to sit on an A0 poster. Built because the
argument reads better as a chain than as two separate panels:

    A  where the penalty is charged      (Rosetta energy terms)
    B  what it does to the score         (ddG distribution by group)
    C  whether it survives other methods (four-method percentiles)

Colours: blue = Gly->X, red = X->P, grey = everything else.

The same exclusion list as P8 applies: G47W and S162R are removed before any
statistic, because G47W alone moves the Gly->X fa_rep mean from 5.55 to 174.16.

Env: abd1
Out: out/talk/P8b_glypro_landscape.png / .pdf / .txt
Run: python scripts/figures/p8b_glypro_landscape.py
"""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "out" / "talk"
STEM = "P8b_glypro_landscape"

TERM_CSV = ROOT / "out" / "rosetta" / "ddg_clin277_v3.csv"
GLYPRO_CSV = ROOT / "out" / "foldx" / "glypro_percentiles.csv"

EXCLUDE = {"G47W", "S162R"}
TERMS = ["fa_rep", "cart_bonded", "omega", "fa_dun", "p_aa_pp", "fa_sol", "fa_atr"]
GROUPS = ["Gly->X", "X->P", "other"]
GROUP_LABEL = {"Gly->X": "Gly$\\rightarrow$X", "X->P": "X$\\rightarrow$P",
               "other": "other"}
GROUP_COLOR = {"Gly->X": "#2166ac", "X->P": "#b2182b", "other": "#9e9e9e"}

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

SEED, N_PERM = 0, 5000
INK = "#222222"
GREY = "#666666"


def residue_group(wt: str, mut: str) -> str:
    if str(mut).upper() == "P":
        return "X->P"
    if str(wt).upper() == "G":
        return "Gly->X"
    return "other"


def kruskal_h(groups: list[np.ndarray]) -> float:
    allv = np.concatenate(groups)
    n = allv.size
    ranks = pd.Series(allv).rank(method="average").to_numpy()
    idx, acc = 0, 0.0
    for g in groups:
        r = ranks[idx:idx + g.size]
        idx += g.size
        acc += g.size * (r.mean() - (n + 1) / 2.0) ** 2
    return 12.0 / (n * (n + 1)) * acc


def kruskal_p(groups: list[np.ndarray], obs: float) -> float:
    rng = np.random.default_rng(SEED)
    sizes = [g.size for g in groups]
    pool = np.concatenate(groups)
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(pool)
        idx, gs = 0, []
        for s in sizes:
            gs.append(pool[idx:idx + s])
            idx += s
        if kruskal_h(gs) >= obs:
            hits += 1
    return hits / N_PERM


def main() -> int:
    for p in (TERM_CSV, GLYPRO_CSV):
        if not p.exists():
            print(f"[FATAL] {p.relative_to(ROOT)} missing.")
            return 1

    raw = pd.read_csv(TERM_CSV)
    raw["_group"] = [residue_group(w, m) for w, m in zip(raw["wt"], raw["mut"])]
    df = raw[~raw["variant"].astype(str).isin(EXCLUDE)].copy()
    print(f"[rows] {len(raw)} raw -> {df['variant'].nunique()} variants after exclusion")

    counts = {g: int(df.loc[df["_group"] == g, "variant"].nunique()) for g in GROUPS}
    print(f"[rows] groups: {counts}")

    # per-variant table: mean over replicates, one row per variant
    pv = df.groupby(["variant", "_group"]).agg(
        ddg=("ddg_rosetta", "mean"),
        **{f"{t}": (f"{t}_mut", "first") for t in []},
    ).reset_index()
    for t in TERMS:
        a, b = f"{t}_wt", f"{t}_mut"
        if a in df.columns and b in df.columns:
            tmp = df.copy()
            tmp["_d"] = tmp[b].astype(float) - tmp[a].astype(float)
            m = tmp.groupby(["variant", "_group"])["_d"].mean().reset_index()
            pv = pv.merge(m.rename(columns={"_d": t}), on=["variant", "_group"],
                          how="left")

    term_means = {t: {g: float(pv.loc[pv["_group"] == g, t].mean()) for g in GROUPS}
                  for t in TERMS if t in pv.columns}

    gp = pd.read_csv(GLYPRO_CSV)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21.0, 6.6),
                                        gridspec_kw={"width_ratios": [1.25, 1.0, 1.05]})

    # ---------------- A: energy terms ----------------
    terms = [t for t in TERMS if t in term_means]
    x = np.arange(len(terms))
    w = 0.26
    for k, g in enumerate(GROUPS):
        ax1.bar(x + (k - 1) * w, [term_means[t][g] for t in terms], width=w * 0.92,
                color=GROUP_COLOR[g], edgecolor="black", linewidth=0.5,
                label=f"{GROUP_LABEL[g]} (n = {counts[g]})", zorder=2)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(terms, fontsize=9, rotation=18, ha="right")
    ax1.set_ylabel("mean $\\Delta$ energy term  (REU)", fontsize=9)
    ax1.set_title("A  Where the penalty is charged", fontsize=10.5, loc="left",
                  fontweight="bold", pad=28)
    ax1.set_ylim(top=ax1.get_ylim()[1] * 1.12)
    ax1.legend(frameon=False, fontsize=8.4, loc="lower left",
               bbox_to_anchor=(0.0, 1.005), ncol=3, handletextpad=0.4,
               columnspacing=1.6)
    ax1.grid(axis="y", ls=":", lw=0.55, alpha=0.5, zorder=0)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    if "cart_bonded" in terms:
        i = terms.index("cart_bonded")
        ax1.annotate("proline:\nbonded geometry",
                     xy=(i, term_means["cart_bonded"]["X->P"]),
                     xytext=(i + 0.42, term_means["cart_bonded"]["X->P"] + 1.9),
                     fontsize=7.8, color=GROUP_COLOR["X->P"], linespacing=1.4,
                     arrowprops=dict(arrowstyle="->", color=GROUP_COLOR["X->P"], lw=0.8))
    if "fa_dun" in terms:
        i = terms.index("fa_dun")
        ax1.annotate("glycine:\nrotamer strain",
                     xy=(i - w, term_means["fa_dun"]["Gly->X"]),
                     xytext=(i - 1.05, term_means["fa_dun"]["Gly->X"] + 2.4),
                     fontsize=7.8, color=GROUP_COLOR["Gly->X"], linespacing=1.4,
                     arrowprops=dict(arrowstyle="->", color=GROUP_COLOR["Gly->X"], lw=0.8))

    # ---------------- B: ddG distribution by group ----------------
    rng = np.random.default_rng(SEED)
    med = {}
    for i, g in enumerate(GROUPS):
        vals = pv.loc[pv["_group"] == g, "ddg"].dropna().to_numpy()
        med[g] = float(np.median(vals))
        ax2.scatter(i + rng.uniform(-0.13, 0.13, vals.size), vals, s=22,
                    color=GROUP_COLOR[g], alpha=0.75, linewidths=0, zorder=3)
        ax2.plot([i - 0.28, i + 0.28], [med[g], med[g]], color="black", lw=2.2,
                 zorder=4)
        ax2.text(i, med[g] + 1.6, f"{med[g]:.1f}", ha="center", va="bottom",
                 fontsize=9, fontweight="bold", color=INK)
    ax2.set_xticks(range(len(GROUPS)))
    ax2.set_xticklabels([f"{GROUP_LABEL[g]}\nn = {counts[g]}" for g in GROUPS],
                        fontsize=9, linespacing=1.5)
    ax2.set_ylabel("Rosetta $\\Delta\\Delta$G  (REU)", fontsize=9)
    ax2.set_title("B  What it does to the score", fontsize=10.5, loc="left",
                  fontweight="bold", pad=28)
    ax2.axhline(0, color="black", lw=0.7)
    ax2.grid(axis="y", ls=":", lw=0.55, alpha=0.5, zorder=0)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)

    gs = [pv.loc[pv["_group"] == g, "ddg"].dropna().to_numpy() for g in GROUPS]
    h = kruskal_h(gs)
    p = kruskal_p(gs, h)
    ax2.text(0.03, 0.97,
             f"Kruskal-Wallis H = {h:.1f}\n"
             + ("p < 0.002" if p == 0 else f"p = {p:.3f}"),
             transform=ax2.transAxes, ha="left", va="top", fontsize=8.4,
             color=GREY, linespacing=1.5)

    # ---------------- C: four-method percentiles ----------------
    meth = [(n, c) for n, c in METHODS if c in gp.columns]
    subs = list(gp["subset"])
    xs = np.arange(len(subs))
    w2 = 0.8 / max(len(meth), 1)
    control = None
    if "other" in subs:
        control = float(gp.loc[gp["subset"] == "other",
                               [c for _, c in meth]].to_numpy().mean())
    for j, (name, col) in enumerate(meth):
        vals = gp[col].astype(float).to_numpy()
        ax3.bar(xs + (j - (len(meth) - 1) / 2) * w2, vals, width=w2 * 0.9,
                color=METHOD_COLOR[name], edgecolor="black", linewidth=0.4,
                label=name, zorder=2)
        for xi, v in zip(xs, vals):
            ax3.text(xi + (j - (len(meth) - 1) / 2) * w2, v + 0.012, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=6.8, color=INK)
    if control is not None:
        ax3.axhline(control, color="#444444", lw=1.0, ls="--", zorder=3)
        ax3.text(len(subs) - 0.45, control + 0.02, "control level", ha="right",
                 va="bottom", fontsize=7.4, color="#444444")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([f"{SUBSET_LABEL.get(s, s)}\nn = {int(n)}"
                         for s, n in zip(subs, gp["n"])], fontsize=7.8,
                        linespacing=1.5)
    ax3.set_ylim(0, 1.12)
    ax3.set_ylabel("median percentile", fontsize=9)
    ax3.set_title("C  Whether it survives other methods", fontsize=10.5, loc="left",
                  fontweight="bold", pad=28)
    ax3.legend(frameon=False, fontsize=8.2, ncol=4, loc="lower left",
               bbox_to_anchor=(0.0, 1.005), handletextpad=0.4, columnspacing=1.2)
    ax3.grid(axis="y", ls=":", lw=0.55, alpha=0.5, zorder=0)
    for s in ("top", "right"):
        ax3.spines[s].set_visible(False)

    fig.suptitle("Gly/Pro: the penalty is real, and it is Rosetta's",
                 fontsize=14, fontweight="bold", x=0.035, ha="left", y=0.968)
    fig.text(0.035, 0.912,
             "Two different mechanisms charge the same bill; a second all-atom force field "
             "does not, so the inflation belongs to the protocol rather than to physics.",
             fontsize=9.6, color="#444444")
    fig.text(0.012, 0.025,
             "Talk material only - not for the poster. Exclusions applied: G47W, S162R. "
             "Groups are disjoint, so a G->P variant counts once, under X->P.",
             fontsize=7.2, color="dimgrey")
    fig.subplots_adjust(left=0.045, right=0.988, top=0.795, bottom=0.135, wspace=0.22)

    for ext in ("png", "pdf"):
        p = OUTDIR / f"{STEM}.{ext}"
        fig.savefig(p, dpi=300)
        print(f"wrote {p.relative_to(ROOT)}")
    plt.close(fig)

    L = [f"{STEM} - figure record", "",
         "FOR THE TALK. NOT FOR THE POSTER.",
         f"generated {dt.datetime.now().isoformat(timespec='seconds')}",
         f"files     {STEM}.png  {STEM}.pdf", "",
         "WHY IT IS NOT ON THE POSTER",
         "  3:1 landscape. Three panels in a row do not fit an A0 column layout, and",
         "  P8 already carries the same claim in two panels.", "",
         f"GROUPS  {counts}   (exclusions: {sorted(EXCLUDE)})", "",
         "A  MEAN DELTA ENERGY TERM (REU)"]
    for t in terms:
        L.append(f"   {t:<13}" + "".join(f"{term_means[t][g]:>10.2f}" for g in GROUPS))
    L += ["", "B  ddG BY GROUP (Rosetta REU, per-variant mean)"]
    for g in GROUPS:
        vals = pv.loc[pv["_group"] == g, "ddg"].dropna()
        L.append(f"   {g:<8} n = {counts[g]:<4} median {vals.median():6.2f}   "
                 f"range {vals.min():6.2f} to {vals.max():6.2f}")
    L.append(f"   Kruskal-Wallis H = {h:.2f}   "
             + ("p < 0.002" if p == 0 else f"p = {p:.3f}"))
    L += ["", "C  FOUR-METHOD PERCENTILES BY SUBSET"]
    for _, row in gp.iterrows():
        L.append(f"   {row['subset']:<24} n = {int(row['n']):<4} "
                 + "   ".join(f"{n} {float(row[c]):.3f}" for n, c in meth))
    L += ["", "THE ARGUMENT, IN THREE STEPS",
          "  1  Proline is charged through bonded geometry (cart_bonded +7.90,",
          "     omega +4.02); glycine through rotamer strain (fa_dun +5.42,",
          "     p_aa_pp +2.23). Two mechanisms, one cause: the backbone cannot do",
          "     what the residue needs.",
          "  2  The consequence is a shifted population, not a few outliers: the",
          "     medians separate and the control group stays near the domain median.",
          "  3  A second all-atom force field lands with the sequence-only model",
          "     (FoldX 0.79, ESM-2 0.80) and not with Rosetta (0.93). If the inflation",
          "     were physics, it would have reproduced.", "",
          "WHAT NOT TO SAY",
          "  - 'physics-based scoring inflates Gly/Pro most' - falsified here",
          "  - 'these are upper bounds in disguise' - all four methods rank them well",
          "    above the control"]
    (OUTDIR / f"{STEM}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {(OUTDIR / f'{STEM}.txt').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
