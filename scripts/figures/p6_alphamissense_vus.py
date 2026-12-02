#!/usr/bin/env python3
"""
P6 - AlphaMissense cross-check inside the VUS, at POSTER point sizes.

FIXES IN THIS REVISION
  x tick labels were two lines ("benign" / "n = 69") and the median row sat at
  -0.30, so the medians landed on top of the n labels. Tick labels are now one
  line ("benign (n = 69)") and the median row moved to -0.21.
  The subtitle was a single fig.text with no wrapping and ran off the right edge;
  it is two explicit lines now, and the axes top moved down to make room.
  The footer was 0.25 cm above the lower panels' median row; the whole bottom
  band was re-spaced.

The clinical label is sparse: 7 P/LP against 191 VUS. AlphaMissense is NOT a
fifth scoring method - it was trained on ClinVar, so using it as a method would
be circular. It is used as a LABEL SOURCE: the 191 VUS carry no confident clinical
label, so its call on them cannot have come from one. Inside the VUS the
comparison becomes 97 pathogenic vs 69 benign instead of 7 vs 191.

PANEL E IS GONE - the AUC version of the same data is carried by a sentence in the
text. The values are still computed and written to stdout and to the record, so
that sentence stays verifiable.

NO DOTS IN THE METHOD PANELS: bar = median, whisker = IQR, n in the tick label,
Kruskal-Wallis inside the panel.

FOLDX IS JOINED FROM A SECOND FILE and saw a different structure (RepairPDB-
completed), while Rosetta and ThermoMPNN read the deposited chain A and ESM-2
reads no structure. P-VALUES ARE TWO-SIDED.
NO PANEL ID IN THE RENDERED TITLE.

FIGURE TEXT IS TURKISH. Code documentation stays English.
NO DUNDER LINES - markdown mangles __x__ into bold when the file is pasted.

Env: abd1  (no scipy - Kruskal-Wallis uses a permutation null)
Out: out/final/P6_alphamissense_vus.png / .pdf / .txt
Run: python scripts/figures/p6_alphamissense_vus.py
     python scripts/figures/p6_alphamissense_vus.py --width-cm 26 --height-cm 18
     python scripts/figures/p6_alphamissense_vus.py --diagnose
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "out" / "final"
STEM = "P6_alphamissense_vus"

AM_CSV = ROOT / "out" / "alphamissense" / "am01_merged.csv"
MAIN_CSV = ROOT / "out" / "esm" / "e02_merged.csv"

CM = 2.54
FONT_CANDIDATES = ["Noto Sans", "Liberation Sans", "DejaVu Sans",
                   "Arial", "Helvetica"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = FONT_CANDIDATES
plt.rcParams["axes.unicode_minus"] = False

INK = "#1a1a1a"
GREY = "#4a4a4a"

FS_TITLE, FS_SUB = 16.0, 10.0
FS_PANEL = 12.0
FS_AXIS, FS_TICK = 10.5, 10.0
FS_ANNOT, FS_FOOT = 9.5, 8.5

METHODS = [("Rosetta", "ddg_ros", "REU"),
           ("FoldX", "ddg_foldx", "kcal/mol"),
           ("ThermoMPNN", "ddg_tm", "kcal/mol"),
           ("ESM-2", "ddg_esm", "$-$LLR")]
METHOD_COLOR = {"Rosetta": "#2166ac", "FoldX": "#762a83",
                "ThermoMPNN": "#1b7837", "ESM-2": "#d6604d"}
STRATA = ["benign", "ambiguous", "pathogenic"]
STRATUM_LABEL = {"benign": "benign", "ambiguous": "belirsiz",
                 "pathogenic": "patojenik"}
STRATUM_COLOR = {"benign": "#f4a582", "ambiguous": "#d6604d",
                 "pathogenic": "#8c1b13"}

N_BOOT, N_PERM_KW, N_PERM_AUC, SEED = 2000, 5000, 1000, 0

# vertical bands, cm - the subtitle is now two lines, so the axes start lower
BAND_TITLE = 0.85
BAND_SUB = (1.68, 2.10)
BAND_AXES_TOP, BAND_AXES_BOT = 3.10, 13.40
BAND_FOOT = (14.85, 15.70, 16.55)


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


def kruskal_h(groups):
    allv = np.concatenate(groups)
    n = allv.size
    ranks = pd.Series(allv).rank(method="average").to_numpy()
    idx, acc = 0, 0.0
    for g in groups:
        r = ranks[idx:idx + g.size]
        idx += g.size
        acc += g.size * (r.mean() - (n + 1) / 2.0) ** 2
    return 12.0 / (n * (n + 1)) * acc


def kruskal_perm_p(groups, obs):
    rng = np.random.default_rng(SEED)
    sizes = [g.size for g in groups]
    pool = np.concatenate(groups)
    hits = 0
    for _ in range(N_PERM_KW):
        rng.shuffle(pool)
        idx, gs = 0, []
        for s in sizes:
            gs.append(pool[idx:idx + s])
            idx += s
        if kruskal_h(gs) >= obs:
            hits += 1
    return hits / N_PERM_KW


def auc(pos, neg) -> float:
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (pos.size * neg.size))


def boot_ci(pos, neg):
    rng = np.random.default_rng(SEED)
    vals = np.empty(N_BOOT)
    for i in range(N_BOOT):
        vals[i] = auc(rng.choice(pos, pos.size, replace=True),
                      rng.choice(neg, neg.size, replace=True))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def perm_p_two_sided(pos, neg, obs) -> float:
    rng = np.random.default_rng(SEED + 1)
    pool = np.concatenate([pos, neg])
    n1 = pos.size
    hits = 0
    for _ in range(N_PERM_AUC):
        rng.shuffle(pool)
        if abs(auc(pool[:n1], pool[n1:]) - 0.5) >= abs(obs - 0.5):
            hits += 1
    return hits / N_PERM_AUC


def fmt_p(p: float) -> str:
    return "p < 0.002" if p == 0 else f"p = {p:.3f}"


def load():
    if not AM_CSV.exists():
        print(f"[FATAL] {AM_CSV.relative_to(ROOT)} missing.")
        return None
    am = pd.read_csv(AM_CSV)
    col = "clinvar_sig" if "clinvar_sig" in am.columns else "cls"
    if "am_class" not in am.columns:
        print("[FATAL] am01_merged.csv has no am_class column.")
        return None
    am["_class"] = am[col].map(normalise_class)
    am["_am"] = am["am_class"].map(normalise_am)

    if MAIN_CSV.exists() and "ddg_foldx" not in am.columns:
        main = pd.read_csv(MAIN_CSV)
        key = ["uniprot_pos", "alt"]
        if "ddg_foldx" in main.columns and set(key) <= set(main.columns):
            right = main[key + ["ddg_foldx"]].drop_duplicates(subset=key)
            before = len(am)
            am = am.merge(right, on=key, how="left")
            print(f"[foldx] joined {before} -> {len(am)} rows, "
                  f"{int(am['ddg_foldx'].isna().sum())} without a value")
    return am


def diagnose(df):
    report_font()
    print(f"source {AM_CSV.relative_to(ROOT)}  rows={len(df)}")
    print("ClinVar:", dict(df["_class"].value_counts()))
    vus = df[df["_class"] == "VUS"]
    print(f"VUS rows: {len(vus)}")
    print("  strata:", dict(vus["_am"].value_counts()))
    print("\nmethod columns")
    for name, col, unit in METHODS:
        n = int(vus[col].notna().sum()) if col in vus.columns else 0
        print(f"  {name:<12}{col:<12}VUS values = {n:<4}[{unit}]")
    print(f"\npoint sizes: title {FS_TITLE}  panel {FS_PANEL}  axis {FS_AXIS}  "
          f"foot {FS_FOOT}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-cm", type=float, default=24.0)
    ap.add_argument("--height-cm", type=float, default=17.2)
    ap.add_argument("--diagnose", action="store_true")
    args = ap.parse_args()

    df = load()
    if df is None:
        return 1
    if args.diagnose:
        diagnose(df)
        return 0

    vus = df[df["_class"] == "VUS"].copy()
    if len(vus) != 191:
        print(f"[WARN] expected 191 VUS, found {len(vus)}")

    avail = []
    for name, col, unit in METHODS:
        if col not in vus.columns:
            print(f"[{name}] skipped - no {col}")
            continue
        avail.append((name, col, unit))
    if not avail:
        print("[FATAL] no method had a usable column.")
        return 1

    strata = [s for s in STRATA if (vus["_am"] == s).any()]
    print("strata inside the VUS:",
          {s: int((vus["_am"] == s).sum()) for s in strata})

    stats = {}
    for name, col, _ in avail:
        groups = [vus.loc[vus["_am"] == s, col].dropna().to_numpy() for s in strata]
        med = {s: float(np.median(g)) for s, g in zip(strata, groups)}
        q1 = {s: float(np.percentile(g, 25)) for s, g in zip(strata, groups)}
        q3 = {s: float(np.percentile(g, 75)) for s, g in zip(strata, groups)}
        h = kruskal_h(groups)
        p = kruskal_perm_p(groups, h)
        fold = (med["pathogenic"] / med["benign"]
                if med.get("benign") not in (None, 0) else float("nan"))
        stats[name] = dict(med=med, q1=q1, q3=q3, h=h, p=p, fold=fold,
                           n={s: int(g.size) for s, g in zip(strata, groups)})
        print(f"  {name:<12}" + "  ".join(f"{s} {med[s]:7.3f}" for s in strata)
              + f"   H {h:6.2f}  {fmt_p(p)}  x{fold:.1f}")

    # computed for the record and for the sentence in the text - NOT plotted
    aucs = {}
    if "pathogenic" in strata and "benign" in strata:
        print("\nAUC within the VUS (not plotted; carried by a sentence):")
        for name, col, _ in avail:
            pos = vus.loc[vus["_am"] == "pathogenic", col].dropna().to_numpy()
            neg = vus.loc[vus["_am"] == "benign", col].dropna().to_numpy()
            if pos.size < 2 or neg.size < 2:
                continue
            a = auc(pos, neg)
            lo, hi = boot_ci(pos, neg)
            aucs[name] = dict(auc=a, lo=lo, hi=hi,
                              p=perm_p_two_sided(pos, neg, a),
                              n_pos=int(pos.size), n_neg=int(neg.size))
            print(f"  {name:<12}{a:.3f} [{lo:.3f}, {hi:.3f}]  "
                  f"{fmt_p(aucs[name]['p'])}  n = {pos.size} vs {neg.size}")
        if aucs:
            v = [d["auc"] for d in aucs.values()]
            print(f"  range {min(v):.3f}-{max(v):.3f}")

    W, H = args.width_cm, args.height_cm
    OUTDIR.mkdir(parents=True, exist_ok=True)
    report_font()
    print(f"[size] {W:.1f} x {H:.1f} cm")

    fig = plt.figure(figsize=(W / CM, H / CM))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0],
                          height_ratios=[1.0, 1.0],
                          wspace=0.30, hspace=0.80,
                          left=0.085, right=0.985,
                          top=1 - BAND_AXES_TOP / H,
                          bottom=1 - BAND_AXES_BOT / H)

    yf = lambda cm: 1 - cm / H
    xf = lambda cm: cm / W
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

    for idx, (name, col, unit) in enumerate(avail):
        r, c = positions[idx]
        ax = fig.add_subplot(gs[r, c])
        xs = np.arange(len(strata))
        vals = [stats[name]["med"][s] for s in strata]
        ax.bar(xs, vals, width=0.58,
               color=[STRATUM_COLOR[s] for s in strata],
               edgecolor="black", linewidth=0.6, zorder=2)
        ax.errorbar(
            xs, vals,
            yerr=[[vals[i] - stats[name]["q1"][s] for i, s in enumerate(strata)],
                  [stats[name]["q3"][s] - vals[i] for i, s in enumerate(strata)]],
            fmt="none", ecolor="black", elinewidth=1.2, capsize=5, zorder=4)

        # ONE line per tick label: two lines collided with the median row
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{STRATUM_LABEL[s]} (n = {stats[name]['n'][s]})"
                            for s in strata], fontsize=FS_TICK)
        ax.set_ylabel(f"$\\Delta\\Delta$G  ({unit})", fontsize=FS_AXIS)
        ax.set_title(f"{'ABCD'[idx]}  {name}", fontsize=FS_PANEL, loc="left",
                     fontweight="bold", color=METHOD_COLOR[name], pad=6)
        ax.axhline(0, color="black", lw=0.8)
        ax.margins(y=0.20)
        ax.grid(axis="y", ls=":", lw=0.6, alpha=0.5, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        ax.text(0.03, 0.97,
                f"Kruskal-Wallis {fmt_p(stats[name]['p'])}\n"
                f"x{stats[name]['fold']:.1f} benign $\\rightarrow$ patojenik",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=FS_ANNOT, color=GREY, linespacing=1.5)

        # median row, clear of the single-line tick labels
        tr = ax.get_xaxis_transform()
        for j, s in enumerate(strata):
            ax.text(j, -0.21, f"{stats[name]['med'][s]:.2f}", transform=tr,
                    ha="center", va="center", fontsize=FS_ANNOT,
                    fontweight="bold", color=INK)

    fig.text(xf(0.6), yf(BAND_TITLE),
             "191 VUS içinde: klinik etiketi olmayan varyantlarda da aynı yön",
             fontsize=FS_TITLE, fontweight="bold", color=INK, ha="left", va="center")
    # two explicit lines: a single fig.text does not wrap and ran off the edge
    fig.text(xf(0.6), yf(BAND_SUB[0]),
             "AlphaMissense beşinci bir yöntem değil, harici bir patojenite referansı.",
             fontsize=FS_SUB, color=GREY, ha="left", va="center")
    fig.text(xf(0.6), yf(BAND_SUB[1]),
             "VUS'ların güvenilir ClinVar etiketi taşımaması karşılaştırmayı "
             "dairesellikten koruyor.",
             fontsize=FS_SUB, color=GREY, ha="left", va="center")

    foot = [
        "Çubuk = medyan, çizgi = çeyrekler arası aralık; her yöntem kendi biriminde. "
        "Birimler yöntemler arasında karşılaştırılmaz.",
        "AlphaMissense VUS'umuzun %51'ini patojenik sayıyor — seçici değil; bireysel "
        "uyum mütevazı (AM-patojenik VUS'lar persentil 0.01–0.99).",
        "FoldX onarılmış yapıda skorlandı; Rosetta ve ThermoMPNN depozit A zincirini "
        "okur, ESM-2 hiç yapı görmez.",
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
         "script    scripts/figures/p6_alphamissense_vus.py",
         f"files     {STEM}.png  {STEM}.pdf",
         f"canvas    {W:.1f} x {H:.1f} cm   title {FS_TITLE}  panel {FS_PANEL}  "
         f"axis {FS_AXIS}  foot {FS_FOOT} pt",
         "",
         "LAYOUT FIXES",
         "  tick labels one line ('benign (n = 69)'); median row moved -0.30 ->",
         "  -0.21. Two-line tick labels and the median row occupied the same band.",
         "  subtitle split into two explicit lines: a single fig.text does not wrap",
         "  and ran off the right edge at 24 cm.",
         "  footer re-spaced; it was 0.25 cm above the lower panels' median row.",
         "",
         "CLAIM",
         "  Within the 191 VUS - variants with no clinical label - predicted",
         "  destabilization separates an external pathogenicity predictor's benign,",
         "  ambiguous and pathogenic calls.",
         "",
         "PANEL E REMOVED",
         "  The AUC version of the same data is carried by a sentence in the text.",
         "  Values are still computed and recorded below so that sentence stays",
         "  verifiable. Dropping the panel let the method panels grow to ~11 cm.",
         "",
         "SENTENCE FOR THE TEXT",
         "  'Ayni veri AUC dilinde de ayni yone gidiyor: VUS icinde",
         "   AlphaMissense-patojenik (n = 97) ile benign (n = 69) varyantlari",
         "   ayiran AUC dort yontemde 0.840-0.873 arasinda.'",
         "",
         f"VUS n = {len(vus)}   strata: "
         + ", ".join(f"{s} {int((vus['_am'] == s).sum())}" for s in strata),
         "",
         "MEDIAN ddG BY STRATUM (units differ by method)"]
    for name, col, unit in avail:
        L.append(f"  {name}   [{unit}]")
        for s in strata:
            L.append(f"    {s:<12}{stats[name]['med'][s]:>9.3f}   "
                     f"IQR {stats[name]['q1'][s]:.3f}-{stats[name]['q3'][s]:.3f}   "
                     f"n = {stats[name]['n'][s]}")
        L.append(f"    Kruskal-Wallis H = {stats[name]['h']:.2f}   "
                 f"{fmt_p(stats[name]['p'])}   x{stats[name]['fold']:.1f}")
    L += ["", "AUC WITHIN THE VUS (computed, not plotted)"]
    for m, d in aucs.items():
        L.append(f"  {m:<12}{d['auc']:.3f}  [{d['lo']:.3f}, {d['hi']:.3f}]  "
                 f"{fmt_p(d['p'])}  n = {d['n_pos']} vs {d['n_neg']}")
    L += ["",
          "STATISTICS",
          f"  Kruskal-Wallis with a permutation null, {N_PERM_KW} shuffles",
          "  (no scipy in this environment; ties handled by the permutation)",
          f"  bootstrap {N_BOOT}; AUC permutation {N_PERM_AUC}, TWO-SIDED",
          "",
          "NOT CLAIMED",
          "  - that AlphaMissense validates magnitudes; it validates direction on a",
          "    group, not individual variants, and not kcal/mol",
          "  - that it is selective here: 40.4% of all DMD substitutions and 51% of",
          "    our VUS are called pathogenic",
          "  - anything about the Conflicting class: AlphaMissense puts it with",
          "    Benign, our methods put it with VUS, and the data cannot separate the",
          "    two readings",
          "  - that disagreement would refute the hypothesis"]
    (OUTDIR / f"{STEM}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {(OUTDIR / f'{STEM}.txt').relative_to(ROOT)}")
    return 0


sys.exit(main())
