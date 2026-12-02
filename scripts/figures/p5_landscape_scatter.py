#!/usr/bin/env python3
"""
P5 - Landscape scatter under two classification systems, at POSTER point sizes.

PLOT AREA, AGAIN
  Axes now take 10.7 cm of the 18.0 cm height (was 9.1 of 17.0). Point markers
  drop from s=64 to s=40 and the literature symbols from s=210 to s=140: at 251
  overlapping points the marker size IS the legibility, not the axis size. Panel
  gap 0.10 -> 0.07 and the left margin trimmed, so both panels gain width too.

Both panels mark the seven literature variants with one symbol each. No rings and
no names on the cloud. The legend is ordered LEFT TO RIGHT by Rosetta ddG.

Upper-bound rings are deliberately absent: that flag is marked in the Gly/Pro
negative-control panel. Only one rho is printed; all six live in the record.

NO PANEL ID IN THE RENDERED TITLE.

FIGURE TEXT IS TURKISH. Code documentation stays English.
NO DUNDER LINES - markdown mangles __x__ into bold when the file is pasted.

Env: abd1
Out: out/final/P5_landscape_scatter.png / .pdf / .txt
Run: python scripts/figures/p5_landscape_scatter.py
     python scripts/figures/p5_landscape_scatter.py --width-cm 26 --height-cm 19
     python scripts/figures/p5_landscape_scatter.py --diagnose
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "out" / "final"
STEM = "P5_landscape_scatter"

MAIN_CSV = ROOT / "out" / "esm" / "e02_merged.csv"
AM_CSV = ROOT / "out" / "alphamissense" / "am01_merged.csv"

CM = 2.54
FONT_CANDIDATES = ["Noto Sans", "Liberation Sans", "DejaVu Sans",
                   "Arial", "Helvetica"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = FONT_CANDIDATES
plt.rcParams["axes.unicode_minus"] = False

INK = "#1a1a1a"
GREY = "#4a4a4a"

FS_TITLE, FS_SUB = 16.0, 10.5
FS_PANEL = 12.5
FS_AXIS, FS_TICK = 11.0, 10.5
FS_LEGEND, FS_FOOT = 9.0, 8.5

# marker sizes, in points^2
MS_POINT, MS_LIT, MS_LEGEND = 40, 140, 8

X_COL, Y_COL = "ddg_ros", "ddg_tm"
X_NAME, Y_NAME = "Rosetta", "ThermoMPNN"

CLINVAR_ORDER = ["Benign", "Conflicting", "VUS", "P/LP", "Unknown"]
CLINVAR_COLOR = {"Benign": "#1b7837", "Conflicting": "#e08214",
                 "VUS": "#9e9e9e", "P/LP": "#c0392b", "Unknown": "#2166ac"}
AM_ORDER = ["benign", "ambiguous", "pathogenic"]
AM_COLOR = {"benign": "#1b7837", "ambiguous": "#9e9e9e", "pathogenic": "#c0392b"}

LIT_MARKER = {"A171P": "X", "L54R": "D", "A168D": "s", "L172H": "^",
              "Y231N": "v", "D165V": "P", "K18N": "o"}
LIT = list(LIT_MARKER)

# vertical bands, cm - the axes get the lion's share
BAND_TITLE, BAND_SUB, BAND_PANEL = 0.85, 1.75, 2.62
BAND_AXES_TOP, BAND_AXES_BOT = 2.95, 13.60
BAND_LEGEND = 14.80
BAND_FOOT = (16.40, 17.30)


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


def normalise_class(raw) -> str:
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


def normalise_am(raw) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "other"
    low = str(raw).strip().lower()
    if "ambig" in low:
        return "ambiguous"
    if "benign" in low:
        return "benign"
    if "patho" in low:
        return "pathogenic"
    return "other"


def spearman(a, b) -> float:
    ra = pd.Series(a).rank(method="average").to_numpy()
    rb = pd.Series(b).rank(method="average").to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def load():
    if not MAIN_CSV.exists():
        print(f"[FATAL] {MAIN_CSV.relative_to(ROOT)} missing.")
        return None
    df = pd.read_csv(MAIN_CSV)
    col = "clinvar_sig" if "clinvar_sig" in df.columns else "cls"
    df["_class"] = df[col].map(normalise_class)

    if AM_CSV.exists():
        am = pd.read_csv(AM_CSV)
        am_col = "am_class" if "am_class" in am.columns else None
        key = ["uniprot_pos", "alt"]
        if am_col and set(key) <= set(am.columns) and set(key) <= set(df.columns):
            right = am[key + [am_col]].drop_duplicates(subset=key)
            before = len(df)
            df = df.merge(right, on=key, how="left")
            print(f"[am] joined {before} -> {len(df)} rows, "
                  f"{int(df[am_col].isna().sum())} without a label")
            df["_am"] = df[am_col].map(normalise_am)
        else:
            print("[am] am_class or join keys missing")
    else:
        print(f"[am] {AM_CSV.name} not found - right panel will be skipped")
    return df


def pairs(df):
    cols = [("Rosetta", "ddg_ros"), ("FoldX", "ddg_foldx"),
            ("ThermoMPNN", "ddg_tm"), ("ESM-2", "ddg_esm")]
    cols = [(n, c) for n, c in cols if c in df.columns]
    out = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            out.append((f"{cols[i][0]}–{cols[j][0]}",
                        spearman(df[cols[i][1]].astype(float).to_numpy(),
                                 df[cols[j][1]].astype(float).to_numpy())))
    return out


def diagnose(df):
    report_font()
    print(f"source {MAIN_CSV.relative_to(ROOT)}  rows={len(df)}")
    print("ClinVar:", dict(df["_class"].value_counts()))
    if "_am" in df.columns:
        print("AlphaMissense:", dict(df["_am"].value_counts()))
    present = [v for v in LIT
               if v in set(df.get("variant", pd.Series(dtype=str)).astype(str))]
    print(f"literature variants present: {len(present)}/7 -> {present}")
    if "variant" in df.columns:
        order = sorted((float(df.loc[df["variant"].astype(str) == v, X_COL].iloc[0]), v)
                       for v in present)
        print("legend order, left to right:", " -> ".join(v for _, v in order))
    print("\nSpearman, n = %d:" % len(df))
    for name, r in pairs(df):
        print(f"  {name:<24}{r:.3f}")
    print(f"\nmarker sizes: point {MS_POINT}, literature {MS_LIT}, "
          f"legend {MS_LEGEND}")


def scatter_colors(ax, df, color_map, order):
    for c in order:
        sub = df[df["_col"] == c]
        if sub.empty:
            continue
        ax.scatter(sub[X_COL], sub[Y_COL], s=MS_POINT, color=color_map[c],
                   alpha=0.85, linewidths=0, label=f"{c} ({len(sub)})", zorder=2)


def add_literature(ax, df, color_map):
    if "variant" not in df.columns:
        return []
    rows = []
    for v in LIT:
        r = df[df["variant"].astype(str) == v]
        if r.empty:
            continue
        rows.append((float(r[X_COL].iloc[0]), v, float(r[Y_COL].iloc[0]),
                     color_map[r["_col"].iloc[0]]))
    rows.sort(key=lambda t: t[0])
    handles = []
    for x, v, y, col in rows:
        ax.scatter(x, y, marker=LIT_MARKER[v], s=MS_LIT, color=col,
                   edgecolors="black", linewidths=1.0, zorder=5)
        handles.append(Line2D([], [], marker=LIT_MARKER[v], ls="", markersize=MS_LEGEND,
                              mfc="white", mec="black", mew=1.1, label=v))
    return handles


def style_axis(ax, show_ylabel):
    ax.set_xlabel(f"{X_NAME}  $\\Delta\\Delta$G  (REU)", fontsize=FS_AXIS,
                  labelpad=6)
    if show_ylabel:
        ax.set_ylabel(f"{Y_NAME}  $\\Delta\\Delta$G  (kcal/mol)", fontsize=FS_AXIS)
    ax.tick_params(labelsize=FS_TICK)
    ax.margins(x=0.04, y=0.06)
    ax.grid(ls=":", lw=0.6, alpha=0.45, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-cm", type=float, default=24.0)
    ap.add_argument("--height-cm", type=float, default=18.0)
    ap.add_argument("--diagnose", action="store_true")
    args = ap.parse_args()

    df = load()
    if df is None:
        return 1
    if args.diagnose:
        diagnose(df)
        return 0

    W, H = args.width_cm, args.height_cm
    OUTDIR.mkdir(parents=True, exist_ok=True)
    report_font()
    print(f"[size] {W:.1f} x {H:.1f} cm   axes height "
          f"{BAND_AXES_BOT - BAND_AXES_TOP:.1f} cm")
    if len(df) != 251:
        print(f"[WARN] expected 251 variants, found {len(df)}")

    rho_pairs = pairs(df)
    rho = dict(rho_pairs)
    rho_main = rho.get(f"{X_NAME}–{Y_NAME}", float("nan"))
    lo, hi = min(rho.values()), max(rho.values())
    print(f"rho({X_NAME}, {Y_NAME}) = {rho_main:.3f}   range {lo:.3f}–{hi:.3f}")

    n_panels = 2 if "_am" in df.columns else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(W / CM, H / CM))
    axes = np.atleast_1d(axes)
    df = df.copy()
    yf = lambda cm: 1 - cm / H
    xf = lambda cm: cm / W

    df["_col"] = df["_class"]
    scatter_colors(axes[0], df, CLINVAR_COLOR,
                   [c for c in CLINVAR_ORDER if (df["_col"] == c).any()])
    lit_handles = add_literature(axes[0], df, CLINVAR_COLOR)
    style_axis(axes[0], True)
    axes[0].legend(frameon=False, fontsize=FS_LEGEND, loc="upper left",
                   ncol=2, handletextpad=0.3, borderaxespad=0.4,
                   columnspacing=1.1, labelspacing=0.3)

    if n_panels == 2:
        df["_col"] = df["_am"]
        scatter_colors(axes[1], df, AM_COLOR,
                       [c for c in AM_ORDER if (df["_col"] == c).any()])
        add_literature(axes[1], df, AM_COLOR)
        style_axis(axes[1], False)
        axes[1].legend(frameon=False, fontsize=FS_LEGEND, loc="upper left",
                       ncol=1, handletextpad=0.3, borderaxespad=0.4,
                       labelspacing=0.3)

    fig.subplots_adjust(left=0.068, right=0.988,
                        top=1 - BAND_AXES_TOP / H,
                        bottom=1 - BAND_AXES_BOT / H, wspace=0.07)

    for ax, label in zip(axes, ["A  ClinVar sınıflandırması",
                                "B  AlphaMissense sınıflandırması"]):
        fig.text(ax.get_position().x0, yf(BAND_PANEL), label,
                 fontsize=FS_PANEL, fontweight="bold", color=INK,
                 ha="left", va="center")

    fig.text(xf(0.6), yf(BAND_TITLE),
             "Aynı 251 varyant, iki farklı etiket sistemi",
             fontsize=FS_TITLE, fontweight="bold", color=INK, ha="left", va="center")
    fig.text(xf(0.6), yf(BAND_SUB),
             "Noktalar ve iki skor aynı; değişen tek şey etiket. ClinVar yedi "
             "varyantı patojenik diyor, AlphaMissense 126'sını.",
             fontsize=FS_SUB, color=GREY, ha="left", va="center")

    if lit_handles:
        fig.legend(handles=lit_handles, ncol=len(lit_handles),
                   loc="upper center",
                   bbox_to_anchor=(0.5, 1 - BAND_LEGEND / H),
                   frameon=False, fontsize=FS_LEGEND + 0.5, handletextpad=0.35,
                   columnspacing=2.2, borderaxespad=0.0)

    foot = [
        "Semboller yedi literatür varyantı, soldan sağa $\\Delta\\Delta$G'ye göre "
        f"sıralı; renk = o panelin sınıfı. Spearman ρ = {rho_main:.3f} "
        f"(n = {len(df)}), altı çiftin tamamı {lo:.3f}–{hi:.3f}.",
        "Üst sınır halkaları bilerek çizilmedi (Gly/Pro panelinde ele alınıyor). "
        "Sağ panel AlphaMissense'in görüşüdür, etiketlerin doğrusu değil.",
    ]
    for i, line in enumerate(foot):
        fig.text(xf(0.6), yf(BAND_FOOT[i]), line, fontsize=FS_FOOT, color=GREY,
                 ha="left", va="center")

    for ext in ("png", "pdf"):
        p = OUTDIR / f"{STEM}.{ext}"
        fig.savefig(p, dpi=300)
        print(f"wrote {p.relative_to(ROOT)}")
    plt.close(fig)

    L = [f"{STEM} - figure record",
         f"generated {dt.datetime.now().isoformat(timespec='seconds')}",
         "script    scripts/figures/p5_landscape_scatter.py",
         f"files     {STEM}.png  {STEM}.pdf",
         f"canvas    {W:.1f} x {H:.1f} cm   axes {BAND_AXES_TOP}-"
         f"{BAND_AXES_BOT} cm ({BAND_AXES_BOT - BAND_AXES_TOP:.1f} cm tall)",
         f"          title {FS_TITLE}  panel {FS_PANEL}  axis {FS_AXIS}  "
         f"legend {FS_LEGEND}  foot {FS_FOOT} pt",
         f"markers   point {MS_POINT}  literature {MS_LIT}  legend {MS_LEGEND}",
         "",
         "PLOT AREA",
         "  axes 10.7 of 18.0 cm (was 9.1 of 17.0). Marker sizes were halved: with",
         "  251 overlapping points the marker size, not the axis size, decides",
         "  whether the cloud reads as structure or as a blob.",
         "  panel gap 0.10 -> 0.07 and left margin trimmed for extra width.",
         "",
         "CLAIM",
         "  Four method families rank the same variants similarly, and one of them",
         "  sees no structure.",
         "",
         f"AXES  x = {X_NAME} {X_COL} (REU)   y = {Y_NAME} {Y_COL} (kcal/mol)",
         "  Scales are not comparable and are never merged; the panels are read by",
         "  rank, not by slope.",
         "",
         "SPEARMAN rho, n = %d" % len(df)]
    for name, r in rho_pairs:
        L.append(f"  {name:<24}{r:.3f}")
    L += ["",
          "LEGEND ORDER (left to right by x)"]
    if "variant" in df.columns:
        rows = []
        for v in LIT:
            r = df[df["variant"].astype(str) == v]
            if not r.empty:
                rows.append((float(r[X_COL].iloc[0]), v, float(r[Y_COL].iloc[0])))
        for x, v, y in sorted(rows):
            L.append(f"  {LIT_MARKER[v]:<3}{v:<7} x = {x:7.2f}   y = {y:6.2f}")
    L += ["",
          "REMOVED ON PURPOSE",
          "  upper_bound rings - the flag is marked in the Gly/Pro panel.",
          "  five of the six rho values in the footer - one is printed, the range",
          "  carries the rest.",
          "",
          "NOT CLAIMED",
          "  - that a tight cloud means the two methods measure the same physical",
          "    quantity; they share the 9D58 backbone",
          "  - any slope or scaling relationship: the axes are in different units",
          "  - that AlphaMissense is right where ClinVar is silent; the right panel",
          "    shows its opinion, not a truth"]
    (OUTDIR / f"{STEM}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {(OUTDIR / f'{STEM}.txt').relative_to(ROOT)}")
    return 0


sys.exit(main())
