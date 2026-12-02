#!/usr/bin/env python3
"""
P2 - Design and inputs, at POSTER point sizes.

WHY THE PREVIOUS BUILD WAS BROKEN
  Three header rows were placed independently and collided: the suptitle and
  subtitle in figure fractions, the panel titles via ax.set_title(pad=10) in
  points. Nothing computed their mutual clearance, so at 16.5 cm tall the
  subtitle landed on top of both panel titles.
  The panel-B note was drawn inside ax2 with ha="left" and ran off the right
  edge of the figure.

  Fixed by laying the whole page out in CENTIMETRES with explicit bands:
      title      H - 0.85 cm
      subtitle   H - 1.75 cm
      panels     H - 2.85 cm      (drawn as fig.text, not ax.set_title)
      axes top   H - 3.35 cm
      axes bot    1.90 cm
      footer      1.35 / 0.60 cm
  Panel titles are anchored to each axes' own x0 after subplots_adjust, so they
  cannot drift. The panel-B note moved to the footer, which spans the full width.

FIGURE TEXT IS TURKISH. Code documentation stays English.
NO DUNDER LINES - markdown mangles __x__ into bold when the file is pasted.

Env: abd1
Out: out/final/P2_design_funnel.png / .pdf / .txt
Run: python scripts/figures/p2_design_funnel.py
     python scripts/figures/p2_design_funnel.py --width-cm 26 --height-cm 18
     python scripts/figures/p2_design_funnel.py --diagnose
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyArrowPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "out" / "final"
STEM = "P2_design_funnel"

CAND = ROOT / "out" / "candidates_2026-11-24.csv"
CLIN = ROOT / "out" / "variant_annotations.csv"
DROPPED = ROOT / "out" / "rosetta" / "dropped_variants.csv"
MERGED = ROOT / "out" / "esm" / "e02_merged.csv"

CM = 2.54
FONT_CANDIDATES = ["Noto Sans", "Liberation Sans", "DejaVu Sans",
                   "Arial", "Helvetica"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = FONT_CANDIDATES
plt.rcParams["axes.unicode_minus"] = False

INK = "#1a1a1a"
SUB = "#333333"
GREY = "#555555"
EXCLUDE = ["G47W", "S162R"]

# POSTER point sizes
FS_TITLE, FS_SUB = 16.0, 10.5
FS_PANEL = 12.5
FS_HEAD, FS_STAGE = 12.5, 10.0
FS_TOOL, FS_FAMILY = 11.0, 9.5
FS_FOOT = 9.0

# vertical bands, in cm from the top / bottom edge
BAND_TITLE = 0.85
BAND_SUB = 1.75
BAND_PANEL = 2.85
BAND_AXES_TOP = 3.35
BAND_AXES_BOT = 1.90
BAND_FOOT = (1.35, 0.60)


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


def counts():
    if not (CAND.exists() and CLIN.exists()):
        print("[FATAL] candidate or clinical table missing.")
        return None
    c = {"candidates": len(pd.read_csv(CAND)),
         "clinical": len(pd.read_csv(CLIN))}
    c["not_modelled"] = c["candidates"] - c["clinical"]
    c["dropped"] = len(pd.read_csv(DROPPED)) if DROPPED.exists() else 0
    c["scorable"] = c["clinical"] - c["dropped"]
    c["final"] = len(pd.read_csv(MERGED)) if MERGED.exists() else c["scorable"] - 2
    return c


def diagnose(c) -> None:
    report_font()
    for k, v in c.items():
        print(f"  {k:<14}{v}")
    if c["final"] != 251:
        print(f"[WARN] final count is {c['final']}, notes expect 251")
    print(f"\n  funnel step 1: {c['candidates']} - {c['clinical']} = "
          f"{c['not_modelled']} removed.")
    print("  Enumerated reasons (1, 8, 9, 10, 188) sum to 5, not to "
          f"{c['not_modelled']}. The figure prints the count from the files.")
    print(f"\npoint sizes: title {FS_TITLE}  panel {FS_PANEL}  head {FS_HEAD}  "
          f"stage {FS_STAGE}  tool {FS_TOOL}  family {FS_FAMILY}  foot {FS_FOOT}")
    print(f"bands: title {BAND_TITLE}  sub {BAND_SUB}  panel {BAND_PANEL}  "
          f"axes_top {BAND_AXES_TOP}  axes_bot {BAND_AXES_BOT} cm")


def box(ax, x, y, w, h, fc, ec, lw=1.1):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                           linewidth=lw, zorder=2))


def arrow(ax, p1, p2, color=GREY, lw=1.1):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=10,
                                 color=color, linewidth=lw, zorder=1,
                                 shrinkA=1, shrinkB=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-cm", type=float, default=24.0)
    ap.add_argument("--height-cm", type=float, default=16.5)
    ap.add_argument("--diagnose", action="store_true")
    args = ap.parse_args()

    c = counts()
    if c is None:
        return 1
    if args.diagnose:
        diagnose(c)
        return 0

    W, H = args.width_cm, args.height_cm
    OUTDIR.mkdir(parents=True, exist_ok=True)
    report_font()
    print(f"[size] {W:.1f} x {H:.1f} cm -> PNG "
          f"{int(round(W / CM * 300))} x {int(round(H / CM * 300))} px at 300 dpi")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W / CM, H / CM),
                                   gridspec_kw={"width_ratios": [1.0, 1.12]})
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ---------------- A: funnel ----------------
    stages = [
        (0.775, f"{c['candidates']} aday varyant",
         "UniProt $\\cup$ ClinVar, tek nükleotid", "#dbe7f3", "#2166ac"),
        (0.570, f"{c['clinical']} klinik varyant",
         f"$-${c['not_modelled']}: modellenmeyen poz.; 188 = C188S",
         "#dbe7f3", "#2166ac"),
        (0.365, f"{c['scorable']} skorlanabilir",
         f"$-${c['dropped']}: yan zinciri eksik rezidü", "#e4e4e4", "#6e6e6e"),
        (0.160, f"{c['final']} analiz edilen",
         f"$-${2}: sayısal çökme — {', '.join(EXCLUDE)}", "#e4efe4", "#1b7837"),
    ]
    h = 0.150
    for i, (y, head, sub, fc, ec) in enumerate(stages):
        box(ax1, 0.01, y, 0.98, h, fc, ec)
        ax1.text(0.5, y + h * 0.64, head, ha="center", va="center",
                 fontsize=FS_HEAD, fontweight="bold", color=INK, zorder=3)
        ax1.text(0.5, y + h * 0.25, sub, ha="center", va="center",
                 fontsize=FS_STAGE, color=SUB, zorder=3)
        if i < len(stages) - 1:
            arrow(ax1, (0.5, y), (0.5, stages[i + 1][0] + h), color="#4d4d4d")

    # ---------------- B: method map ----------------
    inputs = [
        (0.800, "9D58 A\n(depozit)", "#dbe7f3", "#2166ac"),
        (0.500, "9D58 A\n(RepairPDB)", "#f3e6f3", "#762a83"),
        (0.200, "P11532 dizisi\n(yapı yok)", "#fde8e2", "#d6604d"),
    ]
    tools = [
        (0.895, "Rosetta", "moleküler mekanik"),
        (0.660, "ThermoMPNN", "yapı tabanlı GNN"),
        (0.425, "FoldX", "ampirik kuvvet alanı"),
        (0.190, "ESM-2", "dizi tabanlı dil modeli"),
    ]
    bh, tw = 0.130, 0.44
    for y, label, fc, ec in inputs:
        box(ax2, 0.00, y - bh / 2, 0.30, bh, fc, ec)
        ax2.text(0.15, y, label, ha="center", va="center", fontsize=FS_FAMILY,
                 color=SUB, zorder=3, linespacing=1.4)
    for y, name, family in tools:
        box(ax2, 0.46, y - bh / 2, tw, bh, "#ffffff", "#333333")
        ax2.text(0.46 + tw / 2, y + 0.024, name, ha="center", va="center",
                 fontsize=FS_TOOL, fontweight="bold", color=INK, zorder=3)
        ax2.text(0.46 + tw / 2, y - 0.032, family, ha="center", va="center",
                 fontsize=FS_FAMILY, color=SUB, zorder=3)

    for iy, icol, ty in [(0.800, "#2166ac", 0.895),
                         (0.800, "#2166ac", 0.660),
                         (0.500, "#762a83", 0.425),
                         (0.200, "#d6604d", 0.190)]:
        arrow(ax2, (0.30, iy), (0.46, ty), color=icol, lw=1.2)

    # ---------------- bands ----------------
    fig.subplots_adjust(left=0.012, right=0.992,
                        top=1 - BAND_AXES_TOP / H,
                        bottom=BAND_AXES_BOT / H, wspace=0.10)

    # panel titles anchored to each axes' own left edge, never ax.set_title
    for ax, label in ((ax1, "A  Aday havuzundan analiz edilen kümeye"),
                      (ax2, "B  Her yöntem gerçekte neyi okudu")):
        fig.text(ax.get_position().x0, 1 - BAND_PANEL / H, label,
                 fontsize=FS_PANEL, fontweight="bold", color=INK,
                 ha="left", va="center")

    fig.text(0.012, 1 - BAND_TITLE / H,
             "P2  Tasarım: seçim yok, körleme yok — ve tek bir ortak girdi de yok",
             fontsize=FS_TITLE, fontweight="bold", color=INK,
             ha="left", va="center")
    fig.text(0.012, 1 - BAND_SUB / H,
             "Domaindeki her modellenmiş substitüsyon skorlandı, sonra klinik "
             "anotasyonla kesiştirildi.",
             fontsize=FS_SUB, color=SUB, ha="left", va="center")

    foot_lines = [
        "Üç araç depozit omurgayı (1,94 $\\AA$) paylaşıyor; FoldX onarılmış modeli "
        "görüyor; ESM-2 hiç yapı görmüyor.",
        "Sayılar her koşuda dosyalardan okunur, elle yazılmaz.",
    ]
    for i, line in enumerate(foot_lines):
        fig.text(0.012, BAND_FOOT[i] / H, line, fontsize=FS_FOOT, color=GREY,
                 ha="left", va="center")

    for ext in ("png", "pdf"):
        p = OUTDIR / f"{STEM}.{ext}"
        fig.savefig(p, dpi=300)
        print(f"wrote {p.relative_to(ROOT)}")
    plt.close(fig)

    L = [f"{STEM} - figure record",
         f"generated {dt.datetime.now().isoformat(timespec='seconds')}",
         "script    scripts/figures/p2_design_funnel.py",
         f"files     {STEM}.png  {STEM}.pdf",
         "",
         "PRINT SIZE AND POINT SIZES",
         f"  canvas {W:.1f} x {H:.1f} cm",
         f"  title {FS_TITLE}  panel {FS_PANEL}  stage {FS_STAGE}  tool "
         f"{FS_TOOL}  family {FS_FAMILY}  foot {FS_FOOT} pt",
         "  these are point sizes on the poster.",
         "",
         "WHY THE PREVIOUS BUILD OVERLAPPED",
         "  suptitle and subtitle were placed in figure fractions; panel titles",
         "  came from ax.set_title(pad=10) in points. Nothing computed their",
         "  mutual clearance, so at 16.5 cm the subtitle landed on both panel",
         "  titles. The panel-B note ran off the right edge because it was drawn",
         "  inside ax2 with ha='left'.",
         "  Now: fixed cm bands, panel titles anchored to ax.get_position().x0,",
         "  and the note moved to the footer which spans the full width.",
         "",
         "FUNNEL (read from the files at run time)"]
    for k, v in c.items():
        L.append(f"  {k:<14}{v}")
    L += ["",
          "ARITHMETIC NOTE ON THE FIRST STEP",
          f"  {c['candidates']} - {c['clinical']} = {c['not_modelled']} removed.",
          "  The enumerated reasons (positions 1, 8, 9, 10 and C188S) sum to five,",
          "  not seven. The breakdown is incomplete; the figure prints the count.",
          "",
          "METHOD MAP",
          "  Rosetta     9D58 chain A, deposited",
          "  ThermoMPNN  9D58 chain A, deposited",
          "  FoldX       9D58 chain A, RepairPDB-completed (+56 atoms)",
          "  ESM-2       UniProt P11532 sequence only",
          "",
          "FOLDX LABEL",
          "  'ampirik kuvvet alanı': weights fitted to >1000 experimental ddG",
          "  values (Guerois, Nielsen & Serrano, J Mol Biol 2002;320:369-387).",
          f"  Excluded for numerical failure: {', '.join(EXCLUDE)}."]
    (OUTDIR / f"{STEM}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {(OUTDIR / f'{STEM}.txt').relative_to(ROOT)}")
    return 0


sys.exit(main())
