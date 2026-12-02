#!/usr/bin/env python3
"""
P3 - Class distribution as a table, at POSTER point sizes.

NO PANEL ID IN THE RENDERED TITLE. "P3" is our internal label; the poster reader
never sees it. The stem stays P3_class_distribution for the file and the .txt
audit record, which are internal.

The claim is one ordinal statement, so it is a table with the numbers printed.
Two columns do real work: 'yayilim' (max - min of the four method medians inside
a class, i.e. method disagreement) and the computed monotonic-ordering count.

Percentiles are computed here, not read from the merged table's pct_* columns.

FIGURE TEXT IS TURKISH. Code documentation stays English.
NO DUNDER LINES - markdown mangles __x__ into bold when the file is pasted.

Env: abd1
Out: out/final/P3_class_distribution.png / .pdf / .txt
Run: python scripts/figures/p3_class_distribution.py
     python scripts/figures/p3_class_distribution.py --width-cm 26 --height-cm 15
     python scripts/figures/p3_class_distribution.py --diagnose
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "out" / "final"
STEM = "P3_class_distribution"
MERGED = ROOT / "out" / "esm" / "e02_merged.csv"

CM = 2.54
FONT_CANDIDATES = ["Noto Sans", "Liberation Sans", "DejaVu Sans",
                   "Arial", "Helvetica"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = FONT_CANDIDATES
plt.rcParams["axes.unicode_minus"] = False

INK = "#1a1a1a"
GREY = "#4a4a4a"
ACCENT = "#5a1a1a"

# POSTER point sizes
FS_TITLE, FS_SUB = 16.0, 10.5
FS_HEAD, FS_CELL = 11.5, 12.5
FS_N = 11.5
FS_NOTE, FS_FOOT = 10.0, 8.5

METHODS = [("Rosetta", "ddg_ros", "pct_Rosetta"),
           ("FoldX", "ddg_foldx", "pct_FoldX"),
           ("ThermoMPNN", "ddg_tm", "pct_ThermoMPNN"),
           ("ESM-2", "ddg_esm", "pct_ESM2")]
CLASS_ORDER = ["Benign", "Conflicting", "VUS", "P/LP"]
CLASS_LABEL = {"Benign": "Benign", "Conflicting": "Conflicting",
               "VUS": "VUS", "P/LP": "P/LP"}

COLS = [("Sınıf", 3.6), ("n", 1.1), ("Rosetta", 3.3), ("FoldX", 3.3),
        ("ThermoMPNN", 3.5), ("ESM-2", 3.1), ("yayılım", 3.3)]
X_START = 1.7
ROW_H = 1.55
Y_HEAD, Y_RULE = 2.45, 2.85


def report_font() -> None:
    for family in FONT_CANDIDATES:
        try:
            path = font_manager.findfont(
                font_manager.FontProperties(family=family),
                fallback_to_default=False)
        except Exception:
            print(f"[font] {family:<16} not installed")
            continue
        print(f"[font] using {family} -> {path}")
        return
    print("[font] no preferred family found; matplotlib will fall back")


def normalise(raw) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "Unknown"
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "none", "-", "--", "not provided",
                              "no classification", "other"):
        return "Unknown"
    low = s.lower()
    if "conflict" in low:
        return "Conflicting"
    if "uncertain" in low:
        return "VUS"
    if "pathogenic" in low:
        return "P/LP"
    if "benign" in low:
        return "Benign"
    return "Unknown"


def load():
    if not MERGED.exists():
        print(f"[FATAL] {MERGED.relative_to(ROOT)} missing.")
        return None
    df = pd.read_csv(MERGED)
    col = "clinvar_sig" if "clinvar_sig" in df.columns else "cls"
    df["_class"] = df[col].map(normalise)
    return df


def metrics(df):
    pct, avail = {}, []
    for name, ddg_col, _ in METHODS:
        if ddg_col not in df.columns:
            print(f"[{name}] skipped - no {ddg_col}")
            continue
        pct[name] = (df[ddg_col].astype(float).rank(method="average") - 0.5) / len(df)
        avail.append(name)
    classes = [c for c in CLASS_ORDER if (df["_class"] == c).any()]
    med = {m: {c: float(pct[m][df["_class"] == c].median()) for c in classes}
           for m in avail}
    n_by = {c: int((df["_class"] == c).sum()) for c in classes}
    spread = {c: max(med[m][c] for m in avail) - min(med[m][c] for m in avail)
              for c in classes}
    return pct, avail, classes, med, n_by, spread


def ordering_count(med, methods):
    ok = 0
    for m in methods:
        try:
            b, cf, vu, pl = (med[m]["Benign"], med[m]["Conflicting"],
                             med[m]["VUS"], med[m]["P/LP"])
        except KeyError:
            continue
        if b < min(cf, vu) and max(cf, vu) < pl:
            ok += 1
    return ok


def diagnose(df):
    report_font()
    print(f"source {MERGED.relative_to(ROOT)}  rows={len(df)}")
    print("classes:", dict(df["_class"].value_counts()))
    raw = "clinvar_sig" if "clinvar_sig" in df.columns else "cls"
    print(f"\nraw values of '{raw}':")
    for v, n in df[raw].fillna("<missing>").value_counts().items():
        print(f"  {str(v)[:52]:<52} n={n:>4} -> {normalise(v)}")
    pct, avail, classes, med, n_by, spread = metrics(df)
    print("\nmedian percentile")
    print(f"  {'':<12}" + "".join(f"{c:>13}" for c in classes))
    for m in avail:
        print(f"  {m:<12}" + "".join(f"{med[m][c]:>13.3f}" for c in classes))
    print(f"\nmonotonic in {ordering_count(med, avail)} of {len(avail)} methods")
    print(f"point sizes: title {FS_TITLE}  head {FS_HEAD}  cell {FS_CELL}  "
          f"foot {FS_FOOT}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-cm", type=float, default=24.0)
    ap.add_argument("--height-cm", type=float, default=14.5)
    ap.add_argument("--diagnose", action="store_true")
    args = ap.parse_args()

    df = load()
    if df is None:
        return 1
    if args.diagnose:
        diagnose(df)
        return 0

    pct, avail, classes, med, n_by, spread = metrics(df)
    if not avail:
        print("[FATAL] no method had a usable ddG column.")
        return 1
    n_order = ordering_count(med, avail)

    reu = {}
    if "ddg_ros" in df.columns:
        for c in classes:
            reu[c] = float(df.loc[df["_class"] == c, "ddg_ros"].median())

    W, H = args.width_cm, args.height_cm
    OUTDIR.mkdir(parents=True, exist_ok=True)
    report_font()
    print(f"[size] {W:.1f} x {H:.1f} cm")

    fig, ax = plt.subplots(figsize=(W / CM, H / CM))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    yf = lambda cm: 1 - cm / H
    xf = lambda cm: cm / W

    edges = [X_START]
    for _, w in COLS:
        edges.append(edges[-1] + w)
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(len(COLS))]

    for i, (name, _) in enumerate(COLS):
        is_method = name in [m for m, _, _ in METHODS]
        colour = "#2166ac" if name == "Rosetta" else \
                 "#762a83" if name == "FoldX" else \
                 "#1b7837" if name == "ThermoMPNN" else \
                 "#d6604d" if name == "ESM-2" else INK
        ax.text(xf(centres[i]), yf(Y_HEAD), name, ha="center", va="center",
                fontsize=FS_HEAD, fontweight="bold",
                color=colour if is_method else INK)

    cmap = plt.get_cmap("Reds")
    for r, c in enumerate(classes):
        y_hi = Y_RULE + r * ROW_H
        y_lo = y_hi + ROW_H
        y_mid = (y_hi + y_lo) / 2
        if r % 2 == 0:
            ax.add_patch(Rectangle((xf(X_START - 0.1), yf(y_lo)),
                                   xf(edges[-1] - X_START + 0.1),
                                   (y_lo - y_hi) / H,
                                   facecolor="#f6f2f2", edgecolor="none",
                                   zorder=0))
        ax.text(xf(centres[0]), yf(y_mid), CLASS_LABEL[c], ha="center",
                va="center", fontsize=FS_CELL, fontweight="bold", color=INK)
        ax.text(xf(centres[1]), yf(y_mid), str(n_by[c]), ha="center", va="center",
                fontsize=FS_N, color=GREY)
        for j, m in enumerate(avail):
            v = med[m][c]
            ax.add_patch(Rectangle((xf(edges[2 + j] + 0.06), yf(y_lo - 0.09)),
                                   xf(COLS[2 + j][1] - 0.12),
                                   (ROW_H - 0.18) / H,
                                   facecolor=cmap(0.05 + 0.85 * v),
                                   edgecolor="white", linewidth=1.0, zorder=1))
            ax.text(xf(centres[2 + j]), yf(y_mid), f"{v:.3f}", ha="center",
                    va="center", fontsize=FS_CELL, zorder=2,
                    color="white" if v > 0.55 else "#1a0000",
                    fontweight="bold")
        ax.text(xf(centres[-1]), yf(y_mid), f"{spread[c]:.3f}", ha="center",
                va="center", fontsize=FS_CELL, color=ACCENT,
                fontweight="bold" if spread[c] == max(spread.values()) else "normal")

    y_bottom = Y_RULE + len(classes) * ROW_H
    ax.plot([xf(X_START - 0.1), xf(edges[-1])], [yf(Y_RULE)] * 2,
            color="#2b2b2b", lw=1.4, zorder=3)
    ax.plot([xf(X_START - 0.1), xf(edges[-1])], [yf(y_bottom)] * 2,
            color="#2b2b2b", lw=1.4, zorder=3)

    ax.annotate("", xy=(xf(1.05), yf(y_bottom - 0.25)),
                xytext=(xf(1.05), yf(Y_RULE + 0.25)),
                arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.8,
                                mutation_scale=16))
    ax.text(xf(0.42), yf((Y_RULE + y_bottom) / 2), "daha destabilize edici",
            rotation=270, ha="center", va="center", fontsize=FS_NOTE, color=ACCENT)

    if reu:
        row = "   ·   ".join(f"{CLASS_LABEL[c]} {reu[c]:+.1f}" for c in classes)
        ax.text(xf(X_START), yf(y_bottom + 1.05),
                f"Rosetta medyan $\\Delta\\Delta$G (REU, pozitif = destabilize "
                f"edici):   {row}",
                ha="left", va="center", fontsize=FS_NOTE, color="#2166ac")

    ax.text(xf(X_START), yf(y_bottom + 2.15),
            f"Monoton sıralama (Benign < Conflicting, VUS < P/LP): "
            f"{n_order}/{len(avail)} yöntemde",
            ha="left", va="center", fontsize=FS_NOTE, fontweight="bold",
            color="#1b3a5c")

    fig.text(xf(0.6), yf(0.85),
             "Klinik sınıflar dört yöntemde de aynı sırayla diziliyor",
             fontsize=FS_TITLE, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(xf(0.6), yf(1.75),
             "Benign < Conflicting ≈ VUS < P/LP — sıra yönteme bağlı değil, "
             "Conflicting her yöntemde VUS'a eşlik ediyor.",
             fontsize=FS_SUB, color=GREY, ha="left", va="center")

    foot = [
        "Persentil 251 klinik varyant içinde hesaplandı; 0,5 = medyan varyant. "
        "Yayılım = bir sınıf içinde dört yöntem medyanının max − min'i "
        "(yöntem anlaşmazlığı, varyant dağılımı değil).",
        "P/LP n = 7 ve Benign n = 10: medyanları çok az varyanta dayanıyor. "
        "VUS–benign sınırı için bir iddiamız yok.",
    ]
    for i, line in enumerate(foot):
        fig.text(xf(0.6), yf(H - 1.9 + i * 0.95), line, fontsize=FS_FOOT,
                 color=GREY, ha="left", va="center")

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    for ext in ("png", "pdf"):
        p = OUTDIR / f"{STEM}.{ext}"
        fig.savefig(p, dpi=300)
        print(f"wrote {p.relative_to(ROOT)}")
    plt.close(fig)

    L = [f"{STEM} - figure record",
         f"generated {dt.datetime.now().isoformat(timespec='seconds')}",
         "script    scripts/figures/p3_class_distribution.py",
         f"files     {STEM}.png  {STEM}.pdf",
         f"canvas    {W:.1f} x {H:.1f} cm   title {FS_TITLE}  head {FS_HEAD}  "
         f"cell {FS_CELL}  foot {FS_FOOT} pt",
         "",
         "TITLE",
         "  Rendered title carries no panel ID: 'P3' is an internal label and the",
         "  poster reader never sees it. The stem keeps it for the file and this",
         "  record.",
         "",
         "CLAIM",
         "  Benign < Conflicting ~ VUS < P/LP holds in every method, and",
         "  Conflicting tracks VUS rather than Benign in all of them.",
         "",
         "TABLE (median percentile, 0.5 = median variant)"]
    L.append("  " + f"{'':<14}{'n':>5}" + "".join(f"{m:>12}" for m in avail)
             + f"{'spread':>9}")
    for c in classes:
        L.append(f"  {c:<14}{n_by[c]:>5}"
                 + "".join(f"{med[m][c]:>12.3f}" for m in avail)
                 + f"{spread[c]:>9.3f}")
    L += ["",
          f"MONOTONIC ORDERING: {n_order} of {len(avail)} methods",
          "  test: Benign < min(Conflicting, VUS) and max(Conflicting, VUS) < P/LP",
          "  Conflicting and VUS are deliberately not ordered against each other.",
          "",
          "'YAYILIM' MEANS",
          "  max - min of the four method medians within a class. It measures how",
          "  much the METHODS disagree, not how widely variants spread inside a",
          "  class. The widest spread sits in the smallest class, which is why the",
          "  footer says the medians rest on few variants.",
          ""]
    if reu:
        L.append("ROSETTA MEDIAN ddG (REU, v3)")
        for c in classes:
            L.append(f"  {c:<14}{reu[c]:>8.2f}")
        L.append("")
    L += ["PERCENTILE DEFINITION",
          "  (average rank - 0.5) / n, within the 251 clinical variants.",
          "",
          "NOT CLAIMED",
          "  - the VUS-benign boundary (not significant in any protocol once",
          "    backbone-special variants are removed; FoldX fails outright)",
          "  - that these percentiles are comparable to any other scale; they are",
          "    ranks within this 251-variant set only",
          "  - a consensus/ensemble column (7 positives -> any weighting overfits)"]
    (OUTDIR / f"{STEM}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {(OUTDIR / f'{STEM}.txt').relative_to(ROOT)}")
    return 0


sys.exit(main())
