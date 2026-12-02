#!/usr/bin/env python3
"""
M3 - Scoring protocols, at POSTER point sizes.

WHY THE TEXT WAS STILL SMALL AFTER THE LAST FIX
  Drawing at final size fixed the scaling, not the point size. 8.2 pt is a
  journal figure size; on an A0 poster body text is 24-32 pt and figure labels
  are 12-18 pt. Anything below ~10 pt is unreadable at 1.5 m no matter what the
  file dimensions are. Cells are now 11.5 pt and the text was cut to match:
  <=22 characters per line, <=2 lines per cell.

  Budget check: a 24 cm column leaves ~5 cm per method column after the label
  column. At 11.5 pt an average glyph is ~5.9 pt wide, so 5 cm holds ~24
  characters. Every cell below is inside that.

FIGURE TEXT IS TURKISH. Code documentation stays English.
NO DUNDER LINES - markdown mangles __x__ into bold when the file is pasted.

THE REU LABEL
  Rosetta Commons: arbitrary scale, "sometimes referred to as REU". Alford 2017
  (ref2015): parameterised on kcal/mol data, "now expressed in kcal/mol". A 0.3
  kcal/mol per REU factor is in neither source, and our anchor contradicts it:
  Y231N +7.97 REU vs dTm -15 C (4.5-7.5 kcal/mol) -> 0.6-0.9 per REU.

Env: abd1
Out: out/final/M3_scoring_protocols.png / .pdf / .txt
Run: python scripts/figures/m3_scoring_protocols.py
     python scripts/figures/m3_scoring_protocols.py --width-cm 26 --height-cm 17
     python scripts/figures/m3_scoring_protocols.py --diagnose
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

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "out" / "final"
STEM = "M3_scoring_protocols"

CM = 2.54
FONT_CANDIDATES = ["Noto Sans", "Liberation Sans", "DejaVu Sans",
                   "Arial", "Helvetica"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = FONT_CANDIDATES
plt.rcParams["axes.unicode_minus"] = False

INK = "#1a1a1a"
GREY = "#4a4a4a"
RULE = "#2b2b2b"
BAND = "#f5f3f3"

# POSTER point sizes, not journal sizes
FS_TITLE, FS_SUB = 17.0, 11.5
FS_HEAD, FS_FAM = 13.5, 10.5
FS_LABEL, FS_CELL = 11.5, 11.5
FS_FOOT = 9.5

METHODS = [
    ("Rosetta",    "tüm-atom kuvvet alanı",   "#2166ac"),
    ("FoldX",      "ampirik kuvvet alanı",    "#762a83"),
    ("ThermoMPNN", "yapı tabanlı GNN",        "#1b7837"),
    ("ESM-2",      "dizi tabanlı dil modeli", "#d6604d"),
]

ROWS = [
    ("Enerji fonksiyonu", [
        "ref2015_cart\nmoleküler mekanik",
        "ampirik efektif\nenerji (>1000 ΔΔG)",
        "grafik sinir ağı\n(transfer öğrenme)",
        "maskeli dil modeli\n(esm2_650M)",
    ]),
    ("Girdi", [
        "9D58 A",
        "9D58 A\n(RepairPDB)",
        "9D58 A grafiği",
        "yalnız dizi",
    ]),
    ("Örnekleme", [
        "5 FastRelax\nreplikatı",
        "5 BuildModel\nrun",
        "site-saturation",
        "232 maskeli\ngeçiş",
    ]),
    ("Birim", [
        "REU",
        "kcal/mol",
        "kcal/mol",
        "−LLR",
    ]),
    ("Kapsam", [
        "251 klinik",
        "251 klinik",
        "4.389 + 251",
        "4.389 + 251",
    ]),
]

FOOTER = [
    "ΔΔG = ΔG$_{mut}$ − ΔG$_{WT}$, pozitif = destabilize edici; işaret dört yöntemde de 7/7 literatür varyantıyla doğrulandı.",
    "Dördü de yalnızca sıra ve persentil için kullanıldı: hiçbiri kalibre edilmiş serbest enerji değil, eşik yok.",
    "FoldX onarılmış yapıyı skorluyor (RepairPDB, +56 atom); ESM-2 hiç yapı görmüyor. Birimler karşılaştırılmaz.",
]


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


def diagnose() -> None:
    report_font()
    longest = max((len(l), l) for _, cells in ROWS for c in cells
                  for l in c.split("\n"))
    print(f"\nlongest cell line: {longest[0]} chars -> '{longest[1]}'")
    print(f"point sizes: title {FS_TITLE}  head {FS_HEAD}  label {FS_LABEL}  "
          f"cell {FS_CELL}  footer {FS_FOOT}")
    print("poster rule of thumb: body 24-32 pt, figure text 12-18 pt, never <10")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-cm", type=float, default=24.0)
    ap.add_argument("--height-cm", type=float, default=15.5)
    ap.add_argument("--diagnose", action="store_true")
    args = ap.parse_args()

    if args.diagnose:
        diagnose()
        return 0

    W, H = args.width_cm, args.height_cm
    OUTDIR.mkdir(parents=True, exist_ok=True)
    report_font()
    print(f"[size] {W:.1f} x {H:.1f} cm -> PNG will be "
          f"{int(round(W / CM * 300))} x {int(round(H / CM * 300))} px at 300 dpi")

    fig, ax = plt.subplots(figsize=(W / CM, H / CM))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    x0, x1 = 0.5 / W, 1 - 0.5 / W
    label_w = 3.4 / W
    col_w = (x1 - x0 - label_w) / len(METHODS)
    edges = [x0, x0 + label_w] + [x0 + label_w + col_w * (i + 1)
                                  for i in range(len(METHODS))]
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]

    y_name = 1 - 1.9 / H
    y_fam = 1 - 2.5 / H
    y_rule = 1 - 2.95 / H
    y_top = 1 - 3.25 / H
    y_bot = 3.6 / H

    for i, (name, family, colour) in enumerate(METHODS):
        ax.text(centres[i + 1], y_name, name, ha="center", va="center",
                fontsize=FS_HEAD, fontweight="bold", color=colour)
        ax.text(centres[i + 1], y_fam, family, ha="center", va="center",
                fontsize=FS_FAM, color=GREY)
        ax.plot([edges[i + 1] + 0.004, edges[i + 2] - 0.004], [y_rule, y_rule],
                color=colour, lw=3.0, solid_capstyle="butt", zorder=3)
    ax.text(centres[0], (y_name + y_fam) / 2, "Protokol", ha="center",
            va="center", fontsize=FS_HEAD, fontweight="bold", color=INK)

    row_h = (y_top - y_bot) / len(ROWS)
    for r, (label, cells) in enumerate(ROWS):
        y_hi = y_top - r * row_h
        y_lo = y_hi - row_h
        if r % 2 == 0:
            ax.add_patch(Rectangle((x0, y_lo), x1 - x0, row_h, facecolor=BAND,
                                   edgecolor="none", zorder=0))
        ax.text(x0 + 0.10 / W, (y_hi + y_lo) / 2, label, ha="left", va="center",
                fontsize=FS_LABEL, fontweight="bold", color=INK)
        for j, cell in enumerate(cells):
            ax.text(centres[j + 1], (y_hi + y_lo) / 2, cell, ha="center",
                    va="center", fontsize=FS_CELL, color=INK, linespacing=1.5)
        ax.plot([x0, x1], [y_lo, y_lo], color="#c4c4c4", lw=0.7, zorder=1)

    ax.plot([edges[1], edges[1]], [y_bot, y_top], color="#c4c4c4", lw=0.9, zorder=1)
    ax.plot([x0, x1], [y_top, y_top], color=RULE, lw=1.2, zorder=2)

    for i, line in enumerate(FOOTER):
        ax.text(x0, (2.9 - i * 1.05) / H, line, ha="left", va="center",
                fontsize=FS_FOOT, color=GREY)

    fig.text(x0, 1 - 0.75 / H, "M3  Skorlama protokolleri",
             fontsize=FS_TITLE, fontweight="bold", color=INK, ha="left",
             va="center")
    fig.text(x0, 1 - 1.45 / H,
             "Dört yöntem, dört farklı ölçüm — birimler karşılaştırılmaz.",
             fontsize=FS_SUB, color=GREY, ha="left", va="center")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)

    for ext in ("png", "pdf"):
        p = OUTDIR / f"{STEM}.{ext}"
        fig.savefig(p, dpi=300)
        print(f"wrote {p.relative_to(ROOT)}")
    plt.close(fig)

    L = [f"{STEM} - figure record",
         f"generated {dt.datetime.now().isoformat(timespec='seconds')}",
         "script    scripts/figures/m3_scoring_protocols.py",
         f"files     {STEM}.png  {STEM}.pdf",
         "",
         "PRINT SIZE AND POINT SIZES",
         f"  canvas {W:.1f} x {H:.1f} cm",
         f"  title {FS_TITLE}  head {FS_HEAD}  family {FS_FAM}  label "
         f"{FS_LABEL}  cell {FS_CELL}  footer {FS_FOOT} pt",
         "  these are point sizes on the poster: the canvas is the print size.",
         "  Poster rule: body 24-32 pt, figure text 12-18 pt, never below 10 pt.",
         "",
         "WHY THE PREVIOUS VERSION WAS STILL SMALL",
         "  It was drawn at final size but the cells were 8.2 pt. 8 pt is a",
         "  journal size - readable at 25 cm, not at 1.5 m. Point size, not",
         "  scaling, was the remaining problem.",
         "",
         "TEXT BUDGET",
         "  24 cm column, 3.4 cm label column -> ~5 cm per method column.",
         "  At 11.5 pt a glyph averages ~5.9 pt, so ~24 characters per line.",
         "  Every cell is <=22 characters and <=2 lines.",
         "",
         "UNIT: REU",
         "  Rosetta Commons: arbitrary scale, 'sometimes referred to as REU'.",
         "  Alford 2017 (ref2015): parameterised on kcal/mol data, 'now expressed",
         "  in kcal/mol'. A 0.3 kcal/mol per REU factor is in neither source; our",
         "  anchor (Y231N +7.97 REU vs dTm -15 C) gives 0.6-0.9 per REU.",
         "",
         "TABLE"]
    width = max(len(label) for label, _ in ROWS)
    L.append("  " + f"{'':<{width}}" + "".join(f"{m[0]:>20}" for m in METHODS))
    for label, cells in ROWS:
        L.append(f"  {label:<{width}}"
                 + "".join(f"{c.replace(chr(10), ' / '):>20}" for c in cells))
    L += ["",
          "NOT CLAIMED",
          "  - that any value is a calibrated free energy; all four are rankers",
          "  - that REU can be read as kcal/mol, nor that a 0.3 factor applies",
          "  - that a single absolute ddG threshold means anything"]
    (OUTDIR / f"{STEM}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {(OUTDIR / f'{STEM}.txt').relative_to(ROOT)}")
    return 0


sys.exit(main())
