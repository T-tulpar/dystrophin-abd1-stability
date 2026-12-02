#!/usr/bin/env python3
"""
P2b - Literature validation panel (finding F4).

Left    Rosetta ddG (REU) for the seven literature variants, mean + SD,
        with per-replicate dots from the 5-replicate literature-panel run.
Right   Ordinal agreement across four scoring methods (bump chart), all 7.
Anchor  Y231N ~ dTm -15 C ~ 4.5-7.5 kcal/mol (n = 1).

Bump chart column order is deliberate: Rosetta -> FoldX -> ThermoMPNN -> ESM-2,
i.e. all-atom physics -> structure-aware ML -> sequence only. The axis labels
carry the family, so the gradient needs no extra arrow.

Every figure writes a sibling .txt record with the SAME stem, generated from
the same in-memory data, so the record and the picture cannot drift apart.

Sources are explicit and ordered - never discovered by glob.
    replicates / means   out/rosetta/ddg_lit7_n5.csv        (5 reps, 2 rounds)
                         out/rosetta/ddg_lit7_n5_summary.csv
    ThermoMPNN           out/thermompnn/ddg_saturation.csv
    ESM-2                out/esm/ddg_esm.csv
    FoldX                out/foldx/ddg_foldx.csv
NEVER used: ddg_clin277_broken.csv (name says broken), ddg_clin277.csv,
            foldx/shard*/ (duplicate partial runs).

Env: abd1  (matplotlib lives only there)
Out: out/final/P2b_literature_validation.png / .pdf / .txt
Run: python scripts/figures/p2b_literature_panel.py
     python scripts/figures/p2b_literature_panel.py --diagnose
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
STEM = "P2b_literature_validation"

VARIANT_ORDER = ["A171P", "L54R", "A168D", "L172H", "Y231N", "D165V", "K18N"]
POS = {"A171P": 171, "L54R": 54, "A168D": 168, "L172H": 172,
       "Y231N": 231, "D165V": 165, "K18N": 18}

REP_CSV     = ROOT / "out" / "rosetta" / "ddg_lit7_n5.csv"
REP_SUMMARY = ROOT / "out" / "rosetta" / "ddg_lit7_n5_summary.csv"
V3_SUMMARY  = ROOT / "out" / "rosetta" / "ddg_clin277_v3_summary.csv"

METHOD_CSVS = {
    "ThermoMPNN": ROOT / "out" / "thermompnn" / "ddg_saturation.csv",
    "FoldX":      ROOT / "out" / "foldx" / "ddg_foldx.csv",
    "ESM-2":      ROOT / "out" / "esm" / "ddg_esm.csv",
}

# Bump chart column order: physics -> physics -> structure-ML -> sequence.
METHOD_ORDER = ["Rosetta", "FoldX", "ThermoMPNN", "ESM-2"]

METHOD_FAMILY = {
    "Rosetta":   "all-atom\ncartesian",
    "FoldX":     "all-atom\nforce field",
    "ThermoMPNN": "GNN\nstructure",
    "ESM-2":     "sequence\nonly",
}

# v12 §7.3, used only as a drift check on the CSV - never as the plotted value.
REFERENCE_73 = {
    "A171P": (44.29, 2.64), "L54R": (18.57, 1.36), "A168D": (16.69, 1.26),
    "L172H": (10.90, 3.80), "Y231N": (7.97, 0.78), "D165V": (6.16, 0.26),
    "K18N": (3.45, 3.15),
}

# Kept short on purpose: the label must stay narrower than one bar slot.
LIT_NOTE = {
    "A171P": "Ma: disordered",
    "L54R":  "Ma: no Tm\nHe: actin\u2193",
    "A168D": "Ma: no Tm",
    "L172H": "He: aggregates",
    "Y231N": "Ma: Tm \u221215 \u00b0C",
    "D165V": "He: actin normal",
    "K18N":  "He: actin\u2193",
}

COL_CANDIDATES = {
    "pos":   ["uniprot_pos", "pos", "position", "uniprot"],
    "alt":   ["alt", "mut", "mutant", "alt_aa"],
    "ddg":   ["ddg", "ddg_rosetta", "ddg_pred", "ddG", "ddG_kcal_mol"],
    "rep":   ["replicate", "rep", "seed", "run", "run_id", "iteration"],
    "sd":    ["sd", "sd_ddg", "std", "stdev"],
    "n":     ["n_replicates", "n_runs", "n"],
    "ub":    ["upper_bound"],
}


def resolve(df: pd.DataFrame, key: str) -> str | None:
    for c in COL_CANDIDATES[key]:
        if c in df.columns:
            return c
    return None


def variant_column(df: pd.DataFrame) -> pd.Series:
    """One of VARIANT_ORDER per row, matched on label or on (pos, alt)."""
    if "variant" in df.columns:
        out = []
        for s in df["variant"].astype(str):
            out.append(next((v for v in VARIANT_ORDER if v in s), None))
        return pd.Series(out, index=df.index)

    pos_c, alt_c = resolve(df, "pos"), resolve(df, "alt")
    if pos_c is None or alt_c is None:
        return pd.Series([None] * len(df), index=df.index)

    out = []
    for _, row in df.iterrows():
        try:
            p = int(row[pos_c])
        except (TypeError, ValueError):
            out.append(None)
            continue
        a = str(row[alt_c]).strip().upper()
        out.append(next((v for v in VARIANT_ORDER if POS[v] == p and v[-1] == a), None))
    return pd.Series(out, index=df.index)


def load_rosetta_summary(path: Path) -> dict[str, dict] | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    ddg_c, sd_c = resolve(df, "ddg"), resolve(df, "sd")
    n_c, ub_c   = resolve(df, "n"), resolve(df, "ub")
    if ddg_c is None:
        return None
    var = variant_column(df)
    out: dict[str, dict] = {}
    for i, v in var.items():
        if v is None:
            continue
        row = df.loc[i]
        out[v] = {
            "mean": float(row[ddg_c]),
            "sd":   float(row[sd_c]) if sd_c and pd.notna(row[sd_c]) else 0.0,
            "n":    int(row[n_c]) if n_c and pd.notna(row[n_c]) else 0,
            "ub":   bool(str(row[ub_c]).strip().lower() in ("true", "1", "yes"))
                    if ub_c else False,
        }
    return out if len(out) == len(VARIANT_ORDER) else None


def load_replicates(path: Path) -> dict[str, list[float]] | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    ddg_c = resolve(df, "ddg")
    if ddg_c is None:
        return None
    var = variant_column(df)
    out: dict[str, list[float]] = {}
    for i, v in var.items():
        if v is None:
            continue
        try:
            out.setdefault(v, []).append(float(df.loc[i, ddg_c]))
        except (TypeError, ValueError):
            continue
    if not all(len(out.get(v, [])) > 1 for v in VARIANT_ORDER):
        return None
    return out


def load_method(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    ddg_c = resolve(df, "ddg")
    if ddg_c is None:
        return None
    var = variant_column(df)
    vals: dict[str, list[float]] = {}
    for i, v in var.items():
        if v is None:
            continue
        try:
            vals.setdefault(v, []).append(float(df.loc[i, ddg_c]))
        except (TypeError, ValueError):
            continue
    if len(vals) < len(VARIANT_ORDER):
        return None
    return {v: float(np.mean(vals[v])) for v in VARIANT_ORDER}


def draw(ax_left, ax_right, rosetta, methods, replicates) -> None:
    # ---------------- left: magnitude ----------------
    xs = np.arange(len(VARIANT_ORDER))
    means = [rosetta[v]["mean"] for v in VARIANT_ORDER]
    sds   = [rosetta[v]["sd"] for v in VARIANT_ORDER]

    top = max([m + s for m, s in zip(means, sds)] +
              ([max(replicates[v]) for v in VARIANT_ORDER] if replicates else []))
    ylim_top = top * 1.16
    ylim_bot = -ylim_top * 0.26

    colors = ["#b2182b" if rosetta[v]["ub"] else "#2166ac" for v in VARIANT_ORDER]
    bars = ax_left.bar(xs, means, color=colors, alpha=0.85, width=0.62,
                       edgecolor="black", linewidth=0.6, zorder=2)
    for b, v in zip(bars, VARIANT_ORDER):
        if rosetta[v]["ub"]:
            b.set_hatch("///")

    ax_left.errorbar(xs, means, yerr=sds, fmt="none", ecolor="black",
                     elinewidth=1.1, capsize=4, zorder=4)

    if replicates:
        rng = np.random.default_rng(0)
        for i, v in enumerate(VARIANT_ORDER):
            ys = replicates[v]
            jitter = rng.uniform(-0.08, 0.08, size=len(ys))
            ax_left.scatter(i + jitter, ys, s=24, color="black",
                            alpha=0.75, zorder=5, linewidths=0)

    # literature labels: one row, short enough not to touch a neighbour
    for i, v in enumerate(VARIANT_ORDER):
        ax_left.text(i, ylim_bot * 0.14, LIT_NOTE[v], ha="center", va="top",
                     fontsize=6.2, color="dimgrey", linespacing=1.25)

    ax_left.set_xticks(xs)
    ax_left.set_xticklabels(VARIANT_ORDER, fontsize=9)
    ax_left.set_ylabel(r"Rosetta $\Delta\Delta$G (REU)   $\rightarrow$  destabilizing",
                       fontsize=9)
    ax_left.set_ylim(ylim_bot, ylim_top)
    ax_left.set_title("A  Seven literature variants, 7/7 destabilizing",
                      fontsize=10, loc="left", fontweight="bold", pad=10)
    ax_left.axhline(0, color="black", lw=0.8)

    # upper bound: arrow stays inside the empty upper-left corner
    ubv = next((v for v in VARIANT_ORDER if rosetta[v]["ub"]), None)
    if ubv:
        i_u = VARIANT_ORDER.index(ubv)
        ax_left.annotate("upper bound\n(rigid backbone)",
                         xy=(i_u + 0.22, rosetta[ubv]["mean"] + rosetta[ubv]["sd"]),
                         xytext=(i_u + 0.62, ylim_top * 0.93),
                         fontsize=7.2, color="#b2182b", ha="left", va="top",
                         arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.8))

    # Y231N anchor: centred above its own error bar, no crossing arrow
    i_y = VARIANT_ORDER.index("Y231N")
    ax_left.text(i_y, rosetta["Y231N"]["mean"] + rosetta["Y231N"]["sd"] + 2.0,
                 "$\\Delta T_m$ $-15\\,^\\circ$C\n$\\approx$ 4.5-7.5 kcal/mol (n = 1)",
                 ha="center", va="bottom", fontsize=6.8, color="#1b7837",
                 linespacing=1.25)

    # K18N: compact CV label instead of a long leader line
    k = "K18N"
    i_k = VARIANT_ORDER.index(k)
    cv = rosetta[k]["sd"] / rosetta[k]["mean"] if rosetta[k]["mean"] else float("nan")
    ax_left.text(i_k, rosetta[k]["mean"] + rosetta[k]["sd"] + 2.0,
                 f"CV {cv:.2f}", ha="center", va="bottom",
                 fontsize=6.8, color="dimgrey")

    # ---------------- right: ordinal agreement ----------------
    names = [m for m in METHOD_ORDER if m in methods]
    ranks = {}
    for m in names:
        order = sorted(VARIANT_ORDER, key=lambda v: methods[m][v], reverse=True)
        ranks[m] = {v: i + 1 for i, v in enumerate(order)}

    xpos = np.arange(len(names))
    palette = plt.get_cmap("tab10")
    for k_i, v in enumerate(VARIANT_ORDER):
        ys = [ranks[m][v] for m in names]
        ax_right.plot(xpos, ys, marker="o", lw=1.4, ms=5,
                      color=palette(k_i % 10), zorder=3)
        ax_right.annotate(v, xy=(xpos[-1], ys[-1]), xytext=(7, 0),
                          textcoords="offset points", va="center",
                          fontsize=8.5, color=palette(k_i % 10),
                          fontweight="bold" if rosetta[v]["ub"] else "normal")

    ax_right.set_xticks(xpos)
    ax_right.set_xticklabels([f"{m}\n{METHOD_FAMILY[m]}" for m in names],
                             fontsize=8.2, linespacing=1.3)
    ax_right.set_yticks(range(1, len(VARIANT_ORDER) + 1))
    ax_right.invert_yaxis()
    ax_right.set_ylabel("rank within the seven  (1 = most destabilizing)", fontsize=9)
    ax_right.set_xlim(-0.25, len(names) - 0.42)
    ax_right.set_title("B  The ordering is not one tool's opinion",
                       fontsize=10, loc="left", fontweight="bold", pad=10)
    ax_right.grid(axis="y", ls=":", lw=0.6, alpha=0.6)


def write_record(path: Path, rosetta, methods, replicates) -> None:
    """Sibling .txt: what the figure shows, from the same data that drew it."""
    names = [m for m in METHOD_ORDER if m in methods]
    L: list[str] = []
    L.append(f"{STEM} - figure record")
    L.append(f"generated {dt.datetime.now().isoformat(timespec='seconds')}")
    L.append(f"script    scripts/figures/p2b_literature_panel.py")
    L.append(f"files     {STEM}.png  {STEM}.pdf")
    L.append("")
    L.append("CLAIM")
    L.append("  Seven literature variants, all predicted destabilizing (7/7),")
    L.append("  and their ordering is reproduced by four scoring methods.")
    L.append("")
    L.append("PANEL A - magnitude, Rosetta REU (positive = destabilizing)")
    L.append(f"  {'variant':<8}{'mean':>8}{'sd':>8}{'n':>4}{'UB':>5}  notes")
    for v in VARIANT_ORDER:
        d = rosetta[v]
        L.append(f"  {v:<8}{d['mean']:>8.2f}{d['sd']:>8.2f}{d['n']:>4}"
                 f"{'yes' if d['ub'] else '-':>5}  "
                 f"{LIT_NOTE[v].replace(chr(10), ' / ')}")
    if replicates:
        L.append("  replicate values (drawn as dots):")
        for v in VARIANT_ORDER:
            vals = ", ".join(f"{x:.2f}" for x in replicates[v])
            L.append(f"    {v:<8}{vals}")
    else:
        L.append("  replicate values: NOT AVAILABLE - mean + SD only")
    L.append("")
    L.append("PANEL B - rank within the seven, 1 = most destabilizing")
    header = "  " + " " * 8 + "".join(f"{m:>12}" for m in names)
    L.append(header)
    for v in VARIANT_ORDER:
        row = f"  {v:<8}"
        for m in names:
            order = sorted(VARIANT_ORDER, key=lambda x: methods[m][x], reverse=True)
            row += f"{order.index(v) + 1:>12}"
        L.append(row)
    L.append("  column order = decreasing structural input")
    L.append("")
    L.append("SOURCES")
    for label, p in [("means / sd / flag", REP_SUMMARY),
                     ("replicates", REP_CSV)]:
        L.append(f"  {label:<18}{p.relative_to(ROOT)}")
    for name, p in METHOD_CSVS.items():
        if name in methods:
            L.append(f"  {name:<18}{p.relative_to(ROOT)}")
    L.append("  not used: ddg_clin277_broken.csv, foldx/shard*/")
    L.append("")
    L.append("NOT CLAIMED")
    L.append("  - that any value is a calibrated free energy; all four are rankers")
    L.append("  - that Rosetta REU equals kcal/mol")
    L.append("  - a Delta-dG vs Delta-Tm correlation: only Y231N has a Tm (n = 1)")
    L.append("  - that A171P is the worst variant; its value is an upper bound")
    L.append("")
    L.append("DECISION PENDING")
    L.append("  K18N is +3.45 in the literature-panel run and +2.13 in Rosetta v3.")
    L.append("  The poster prints ONE run; see the provenance table on stdout.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")


def diagnose() -> None:
    print("P2b sources")
    for label, p in [("replicates", REP_CSV), ("summary", REP_SUMMARY),
                     ("v3 summary", V3_SUMMARY)] + list(METHOD_CSVS.items()):
        state = "OK" if p.exists() else "MISSING"
        print(f"  {label:<12} {state:<8} {p.relative_to(ROOT)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", action="store_true")
    args = ap.parse_args()

    if args.diagnose:
        diagnose()
        return 0

    OUTDIR.mkdir(parents=True, exist_ok=True)

    rosetta = load_rosetta_summary(REP_SUMMARY)
    if rosetta is None:
        print(f"[FATAL] {REP_SUMMARY.relative_to(ROOT)} missing or incomplete.")
        print("        Cannot plot means without it; no fallback on purpose -")
        print("        a hard-coded mean is indistinguishable from a real one.")
        return 1
    print(f"[rosetta] means/sd/flag from {REP_SUMMARY.name}")

    replicates = load_replicates(REP_CSV)
    print(f"[rosetta] replicates: {'yes' if replicates else 'NO'} "
          f"({REP_CSV.name})")

    methods: dict[str, dict[str, float]] = {
        "Rosetta": {v: rosetta[v]["mean"] for v in VARIANT_ORDER}
    }
    for name, path in METHOD_CSVS.items():
        got = load_method(path)
        if got is None:
            print(f"[{name}] skipped ({path.name}: missing or incomplete)")
            continue
        methods[name] = got
        print(f"[{name}] loaded from {path.name}")

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(13.4, 6.8), gridspec_kw={"width_ratios": [1.16, 1.0]})
    draw(ax_left, ax_right, rosetta, methods, replicates)

    fig.subplots_adjust(left=0.075, right=0.965, top=0.90, bottom=0.17,
                        wspace=0.24)
    fig.text(0.012, 0.075,
             "Rosetta: ref2015_cart, 5 FastRelax replicates, REU (positive = "
             "destabilizing). Other methods: rank use only.",
             fontsize=6.6, color="dimgrey")
    fig.text(0.012, 0.045,
             "Ma = Mallela 2010 (4 variants).  He = Henderson 2010 (6 variants).  "
             "A171P is Mallela only.",
             fontsize=6.6, color="dimgrey")
    fig.text(0.012, 0.015,
             "Bump chart: rank only - magnitudes are not comparable across methods.",
             fontsize=6.6, color="dimgrey", style="italic")

    for ext in ("png", "pdf"):
        path = OUTDIR / f"{STEM}.{ext}"
        fig.savefig(path, dpi=300)
        print(f"wrote {path.relative_to(ROOT)}")
    plt.close(fig)

    write_record(OUTDIR / f"{STEM}.txt", rosetta, methods, replicates)

    print("\n--- drift check vs v12 §7.3 ---")
    bad = 0
    for v in VARIANT_ORDER:
        ref_m, ref_s = REFERENCE_73[v]
        got_m, got_s = rosetta[v]["mean"], rosetta[v]["sd"]
        flag = ""
        if abs(got_m - ref_m) > 0.01 or abs(got_s - ref_s) > 0.01:
            flag = "  <-- DIFFERS"
            bad += 1
        print(f"  {v:<6} csv {got_m:7.2f} ± {got_s:5.2f}   "
              f"note {ref_m:7.2f} ± {ref_s:5.2f}{flag}")
    print(f"  {bad} of 7 differ from the master note")

    if V3_SUMMARY.exists():
        v3 = load_rosetta_summary(V3_SUMMARY)
        if v3:
            print("\n--- K18N provenance decision: lit7_n5 vs clin277_v3 ---")
            for v in VARIANT_ORDER:
                print(f"  {v:<6} panel {rosetta[v]['mean']:7.2f}   "
                      f"v3 {v3[v]['mean']:7.2f}   "
                      f"Δ {v3[v]['mean'] - rosetta[v]['mean']:+6.2f}")

    print(f"\nbump columns: {[m for m in METHOD_ORDER if m in methods]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
