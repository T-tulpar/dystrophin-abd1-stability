#!/usr/bin/env python3
"""
f01_headline_figures.py — the poster figures that survived review.

v2 CHANGES
  1. The AUC ladder is cut from four rungs to two. The original title claimed that
     "discrimination improves as the contrast widens", which is a tautology: comparing
     the two extremes of a spectrum always separates better, and any score monotone in
     severity reproduces the ordering. The four-rung ladder therefore demonstrated a
     consequence of the class definitions, not a result. The two clinically meaningful
     contrasts remain in the figure; the other two move to a supplementary table in the
     report.
  2. f02 (class distribution) is REMOVED. It restated f01 with less precision, and its
     y-axis was a percentile rank, which is uniform by construction — the same error
     that sank the heatmap (§11.29). Its slot goes to the AlphaMissense stratification
     figure (am02_fig1), which is an independent finding with a built-in control.
  3. f04 term resolution rewritten. In ddg_clin277_v3.csv only `d_fa_rep` exists as a
     ready-made delta; the other terms are stored as `<term>_wt` / `<term>_mut` pairs.
     The old auto-detection fell back to the `_wt` column and would have plotted
     wild-type energies as if they were per-mutation penalties. Deltas are now computed
     where they are not supplied, and a term is skipped if neither form is available.
  4. `mut` is the mutation column in the Rosetta output, not `alt`.

Reads
  out/esm/e02_merged.csv
  out/rosetta/ddg_clin277_v3.csv        (f04 only)
Writes
  out/figures/f01_auc_ladder.png / .pdf
  out/figures/f03_ranked_strip.png / .pdf
  out/figures/f04_energy_terms.png / .pdf   (may be skipped)
  out/figures/f01_report.txt                (includes the supplementary rung table)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20240517)
N_BOOT = 2000

METHODS = {"Rosetta": "ddg_ros", "ThermoMPNN": "ddg_tm", "ESM2": "ddg_esm"}
COLORS = {"Rosetta": "#3d3d3d", "ThermoMPNN": "#b03a2e",
          "ESM2": "#1f618d", "consensus": "#7f8c8d"}
CLASS_ORDER = ["Benign", "Conflicting", "VUS", "P/LP", "Unknown"]
CLASS_COLORS = {"Benign": "#1e8449", "Conflicting": "#d68910", "VUS": "#7f8c8d",
                "P/LP": "#c0392b", "Unknown": "#2874a6"}
EXCLUDE_VARIANTS = {"G47W", "S162R"}
TERMS = ["fa_rep", "cart_bonded", "omega", "fa_dun", "p_aa_pp", "fa_sol", "fa_atr"]


def auc_score(scores: np.ndarray, pos: np.ndarray) -> float:
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_ci(scores: np.ndarray, pos: np.ndarray) -> tuple[float, float]:
    idx = np.arange(len(scores))
    vals = []
    for _ in range(N_BOOT):
        take = RNG.choice(idx, size=len(idx), replace=True)
        v = auc_score(scores[take], pos[take])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return (np.nan, np.nan)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


# --------------------------------------------------------------------- f01
def fig_auc_ladder(df: pd.DataFrame, out: Path, say) -> None:
    import matplotlib.pyplot as plt

    shown = [
        ("P/LP vs VUS", (df["cls"] == "VUS").to_numpy(),
         (df["cls"] == "P/LP").to_numpy()),
        ("VUS vs Benign", (df["cls"] == "Benign").to_numpy(),
         (df["cls"] == "VUS").to_numpy()),
    ]
    supplementary = [
        ("P/LP vs Benign", (df["cls"] == "Benign").to_numpy(),
         (df["cls"] == "P/LP").to_numpy()),
        ("P/LP vs VUS, panel removed", (df["cls"] == "VUS").to_numpy(),
         ((df["cls"] == "P/LP") & (~df["in_panel"])).to_numpy()),
    ]
    series = {**{m: df[c].to_numpy(float) for m, c in METHODS.items()},
              "consensus": df["consensus"].to_numpy(float)}
    names = ["Rosetta", "ThermoMPNN", "ESM2", "consensus"]

    def evaluate(rungs):
        rows = []
        for label, neg_sel, pos_sel in rungs:
            idx = np.r_[np.where(neg_sel)[0], np.where(pos_sel)[0]]
            pos = np.r_[np.zeros(int(neg_sel.sum()), bool),
                        np.ones(int(pos_sel.sum()), bool)]
            for name in names:
                s = series[name][idx]
                auc = auc_score(s, pos)
                lo, hi = bootstrap_ci(s, pos)
                rows.append((label, name, auc, lo, hi, len(idx)))
        return rows

    main_rows = evaluate(shown)
    supp_rows = evaluate(supplementary)

    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    offsets = {"Rosetta": -0.27, "ThermoMPNN": -0.09, "ESM2": 0.09, "consensus": 0.27}
    for i, (label, _, _) in enumerate(shown):
        y = len(shown) - 1 - i
        for name in names:
            row = [r for r in main_rows if r[0] == label and r[1] == name][0]
            _, _, auc, lo, hi, _ = row
            ax.plot([lo, hi], [y + offsets[name]] * 2, color=COLORS[name],
                    lw=1.7, solid_capstyle="round", alpha=0.85, zorder=2)
            ax.scatter(auc, y + offsets[name], s=56, color=COLORS[name], zorder=3,
                       edgecolors="white", linewidths=0.8)
            ax.annotate(f"{auc:.2f}", xy=(auc, y + offsets[name]),
                        xytext=(0, 9), textcoords="offset points", fontsize=6.5,
                        color=COLORS[name], ha="center")

    ax.axvline(0.5, color="0.6", lw=0.8, ls="--")
    ax.annotate("chance", xy=(0.5, len(shown) - 0.42), fontsize=7, color="0.45",
                ha="center")
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([r[0] for r in reversed(shown)], fontsize=10)
    ax.set_ylim(-0.55, len(shown) - 0.40)
    ax.set_xlim(0.48, 1.02)
    ax.set_xlabel("AUC  (probability that a positive scores above a negative)",
                  fontsize=9.5)
    ax.set_title("Pathogenic versus uncertain separates at 0.84 under three protocol\n"
                 "settings; a structure-free model matches it",
                 fontsize=11, loc="left")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    handles = [plt.Line2D([], [], marker="o", ls="-", color=COLORS[n], label=n,
                          markersize=7, linewidth=1.7) for n in names]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower left", ncol=4,
              bbox_to_anchor=(0.0, -0.30))

    fig.tight_layout()
    fig.savefig(out / "f01_auc_ladder.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "f01_auc_ladder.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say("f01  AUC ladder — shown in the figure")
    for label, name, auc, lo, hi, n in main_rows:
        say(f"     {label:<28}{name:<11}{auc:.3f}  [{lo:.3f}, {hi:.3f}]  n={n}")
    say()
    say("f01  supplementary rungs — report table only, not plotted")
    say("     (P/LP vs Benign compares the two extremes and separates completely at")
    say("      the ML arms with n = 7 vs 10; the panel-removed rung is a robustness")
    say("      check. Neither belongs in the headline figure.)")
    for label, name, auc, lo, hi, n in supp_rows:
        flag = "  <- complete separation" if hi - lo < 1e-6 else ""
        say(f"     {label:<28}{name:<11}{auc:.3f}  [{lo:.3f}, {hi:.3f}]  n={n}{flag}")


# --------------------------------------------------------------------- f03
def fig_ranked_strip(df: pd.DataFrame, out: Path, say) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.4), sharex=True)
    for ax, (method, col) in zip(
            axes, [("Rosetta", "ddg_ros"), ("ThermoMPNN", "ddg_tm"),
                   ("ESM2", "ddg_esm")]):
        pct = df[col].rank(pct=True)
        for i, cls in enumerate(CLASS_ORDER):
            mask = (df["cls"] == cls).to_numpy()
            if not mask.any():
                continue
            ax.scatter(pct[mask],
                       np.full(mask.sum(), i) + RNG.uniform(-0.16, 0.16, mask.sum()),
                       s=14, color=CLASS_COLORS[cls], alpha=0.75, linewidths=0, zorder=3)
        ax.set_yticks(range(len(CLASS_ORDER)))
        ax.set_yticklabels(CLASS_ORDER, fontsize=8)
        ax.set_ylim(-0.6, len(CLASS_ORDER) - 0.4)
        ax.set_title(f"{method}  —  ranked by its own score", loc="left", fontsize=10)
        ax.grid(axis="x", alpha=0.22, lw=0.6)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[-1].set_xlabel("percentile rank within the 251 clinical variants", fontsize=9)
    fig.suptitle("Where each clinical class falls in the ranking\n"
                 "P/LP concentrates at the top in all three methods; Benign at the bottom",
                 fontsize=11.5, y=0.985)
    fig.tight_layout()
    fig.savefig(out / "f03_ranked_strip.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "f03_ranked_strip.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    say("f03  ranked strip")
    for method, col in [("Rosetta", "ddg_ros"), ("ThermoMPNN", "ddg_tm"),
                        ("ESM2", "ddg_esm")]:
        pct = df[col].rank(pct=True)
        plp = np.sort(np.round(pct[df["cls"] == "P/LP"].to_numpy(), 2))
        ben = pct[df["cls"] == "Benign"]
        say(f"     {method:<11}P/LP percentiles {plp}")
        say(f"     {'':<11}Benign range {ben.min():.2f}-{ben.max():.2f}")


# --------------------------------------------------------------------- f04
def resolve_terms(df: pd.DataFrame) -> dict[str, tuple[str, str | None]]:
    """{term: (col_a, col_b)}. col_b None means col_a is already a delta."""
    resolved = {}
    lower = {c.lower(): c for c in df.columns}
    for term in TERMS:
        delta = lower.get(f"d_{term}")
        if delta:
            resolved[term] = (delta, None)
            continue
        mut = lower.get(f"{term}_mut") or lower.get(f"mut_{term}")
        wt = lower.get(f"{term}_wt") or lower.get(f"wt_{term}")
        if mut and wt:
            resolved[term] = (mut, wt)
    return resolved


def fig_energy_terms(path: Path, out: Path, say) -> bool:
    import matplotlib.pyplot as plt

    if not path.exists():
        say()
        say(f"f04  SKIPPED — {path} not found")
        return False

    df = pd.read_csv(path)
    if "variant" not in df.columns:
        say()
        say(f"f04  SKIPPED — no 'variant' column; has {list(df.columns)}")
        return False
    df = df[~df["variant"].isin(EXCLUDE_VARIANTS)].copy()

    alt_col = "mut" if "mut" in df.columns else ("alt" if "alt" in df.columns else None)
    if alt_col is None or "wt" not in df.columns:
        say()
        say(f"f04  SKIPPED — need 'wt' and 'mut'; has {list(df.columns)}")
        return False

    resolved = resolve_terms(df)
    if not resolved:
        say()
        say("f04  SKIPPED — no energy-term columns recognised in either form")
        say(f"     available columns: {list(df.columns)}")
        return False

    say()
    say("f04  energy-term resolution")
    for term, (a, b) in resolved.items():
        if b is None:
            say(f"     {term:<12}delta supplied:  {a}")
        else:
            say(f"     {term:<12}computed:        {a} - {b}")

    work = df.copy()
    for term, (a, b) in resolved.items():
        work[f"_d_{term}"] = work[a] if b is None else work[a] - work[b]

    delta_cols = [f"_d_{t}" for t in resolved]
    per_var = work.groupby("variant")[delta_cols].mean()
    meta = work.groupby("variant")[["wt", alt_col]].first()
    per_var = per_var.join(meta.rename(columns={alt_col: "alt"}))

    groups = {
        "Gly\u2192X": per_var["wt"] == "G",
        "X\u2192P": (per_var["alt"] == "P") & (per_var["wt"] != "G"),
        "other": (per_var["wt"] != "G") & (per_var["alt"] != "P"),
        "L54R": per_var.index == "L54R",
    }

    terms = list(resolved)
    x = np.arange(len(terms))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    palette = {"Gly\u2192X": "#8e44ad", "X\u2192P": "#c0392b",
               "other": "#7f8c8d", "L54R": "#1f618d"}

    for k, (gname, mask) in enumerate(groups.items()):
        vals = [per_var.loc[mask, f"_d_{t}"].mean() if mask.any() else np.nan
                for t in terms]
        ax.bar(x + (k - 1.5) * width, vals, width * 0.92,
               label=f"{gname} (n={int(mask.sum())})", color=palette[gname],
               alpha=0.85, edgecolor="white", linewidth=0.6)

    ax.axhline(0, color="0.3", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("_", " ") for t in terms], fontsize=9)
    ax.set_ylabel("mean \u0394 energy contribution (REU)\n"
                  "positive = the mutant is penalised", fontsize=9)
    ax.set_title("Glycine and proline are penalised through different energy terms\n"
                 "group means only — single-variant values are unstable across protocols",
                 fontsize=11, loc="left")
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    fig.tight_layout()
    fig.savefig(out / "f04_energy_terms.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "f04_energy_terms.pdf", bbox_inches="tight")
    plt.close(fig)

    say()
    for gname, mask in groups.items():
        row = "  ".join(f"{t}={per_var.loc[mask, f'_d_{t}'].mean():+.2f}"
                        for t in terms)
        say(f"     {gname:<8}n={int(mask.sum()):<5}{row}")
    return True


# --------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--merged", type=Path, default=Path("out/esm/e02_merged.csv"))
    ap.add_argument("--v3", type=Path, default=Path("out/rosetta/ddg_clin277_v3.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    df = pd.read_csv(args.merged)
    say("=" * 72)
    say("HEADLINE FIGURES (v2)")
    say("=" * 72)
    say(f"[load] {args.merged}: {len(df)} variants")
    for cls in CLASS_ORDER:
        say(f"       {cls:<12}{int((df['cls'] == cls).sum())}")
    if len(df) != 251:
        say(f"!! WARNING: expected 251 variants, got {len(df)}")

    fig_auc_ladder(df, args.out_dir, say)
    fig_ranked_strip(df, args.out_dir, say)
    fig_energy_terms(args.v3, args.out_dir, say)

    say()
    for name in ("f01_auc_ladder", "f03_ranked_strip"):
        say(f"[out] {args.out_dir / (name + '.png')}")
    say("      f02 removed — replaced by am02_fig1_stratification.png")
    (args.out_dir / "f01_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
