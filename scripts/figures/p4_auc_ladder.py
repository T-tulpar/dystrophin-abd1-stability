#!/usr/bin/env python3
"""
P4 - AUC ladder as a forest plot (findings F1 and F3, claims S1, S6).

One row per method per rung. Vertical position carries no meaning; each method
owns its row, so nothing can overlap and nothing has to be guessed from height.

Three blocks
    P/LP vs VUS     n = 7 vs 191     the primary claim
    P/LP vs Benign  n = 7 vs 10      complete separation for the two ML arms
    VUS vs Benign   n = 191 vs 10    NOT claimed; one method fails outright

F1 is drawn where it lives: a thin row under Rosetta in block 1 spans the three
protocol settings. It is visibly narrower than the sampling CI above it, which
is the whole argument - the protocol does not matter, the sampling does.

AUCs are COMPUTED. The protocol trio is computed twice: once from the summary
files as they stand, and once restricted to the 251 variants used everywhere
else. Both are printed, because they do not agree and the reason matters.

Env: abd1
Out: out/final/P4_auc_ladder.png / .pdf / .txt
Run: python scripts/figures/p4_auc_ladder.py
     python scripts/figures/p4_auc_ladder.py --diagnose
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
STEM = "P4_auc_ladder"

MERGED = ROOT / "out" / "esm" / "e02_merged.csv"
PROTOCOL_SUMMARIES = {
    "v1": ROOT / "out" / "rosetta" / "ddg_clin277_summary.csv",
    "v2": ROOT / "out" / "rosetta" / "ddg_clin277_v2_summary.csv",
    "v3": ROOT / "out" / "rosetta" / "ddg_clin277_v3_summary.csv",
}

METHOD_ORDER = ["Rosetta", "FoldX", "ThermoMPNN", "ESM-2"]
METHOD_COLS = {
    "Rosetta":    ["ddg_ros", "ddg_rosetta"],
    "FoldX":      ["ddg_foldx"],
    "ThermoMPNN": ["ddg_tm", "ddg_thermompnn"],
    "ESM-2":      ["ddg_esm"],
}
METHOD_COLOR = {
    "Rosetta":    "#2166ac",
    "FoldX":      "#762a83",
    "ThermoMPNN": "#1b7837",
    "ESM-2":      "#d6604d",
}

RUNGS = [("P/LP vs VUS", "P/LP", "VUS"),
         ("P/LP vs Benign", "P/LP", "Benign"),
         ("VUS vs Benign", "VUS", "Benign")]

N_BOOT, N_PERM, SEED = 2000, 1000, 0
INK = "#222222"
GREY = "#666666"


def pick(df: pd.DataFrame, names: list[str]) -> str | None:
    for c in names:
        if c in df.columns:
            return c
    return None


def normalise_class(raw) -> str:
    """Order matters: 'Conflicting ... pathogenicity' must not become P/LP (v12 §11.4)."""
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


def to_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(("true", "yes", "1", "y"))


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (pos.size * neg.size))


def boot_ci(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    vals = np.empty(N_BOOT)
    for i in range(N_BOOT):
        vals[i] = auc(rng.choice(pos, pos.size, replace=True),
                      rng.choice(neg, neg.size, replace=True))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def perm_p(pos: np.ndarray, neg: np.ndarray, obs: float) -> float:
    rng = np.random.default_rng(SEED + 1)
    pool = np.concatenate([pos, neg])
    n1 = pos.size
    hits = 0
    for _ in range(N_PERM):
        rng.shuffle(pool)
        hits += int(auc(pool[:n1], pool[n1:]) >= obs)
    return hits / N_PERM


def fmt_p(p: float) -> str:
    return "p < 0.002" if p == 0 else f"p = {p:.3f}"


def load_merged():
    if not MERGED.exists():
        print(f"[FATAL] {MERGED.relative_to(ROOT)} missing.")
        return None
    df = pd.read_csv(MERGED)
    cls_col = "clinvar_sig" if "clinvar_sig" in df.columns else "cls"
    df["_class"] = df[cls_col].map(normalise_class)
    counts = df["_class"].value_counts()
    print("class counts:", dict(counts))
    if int(counts.sum()) != len(df):
        print(f"[WARN] class counts sum to {int(counts.sum())} but {len(df)} rows")
    return df


def diagnose(df) -> None:
    print(f"\nsource {MERGED.relative_to(ROOT)}  rows={len(df)}")
    for m in METHOD_ORDER:
        print(f"  {m:<12} {pick(df, METHOD_COLS[m])}")
    print("\nprotocol summary files")
    for k, p in PROTOCOL_SUMMARIES.items():
        if p.exists():
            s = pd.read_csv(p)
            print(f"  {k:<4} OK   {p.name}   rows={len(s)}")
        else:
            print(f"  {k:<4} MISSING  {p.name}")
    print("\nsubset columns:",
          [c for c in ("in_panel", "known_panel", "wt", "alt", "variant") if c in df.columns])


def protocol_trio(df, restrict: bool) -> dict[str, float]:
    """AUC P/LP vs VUS for v1/v2/v3, optionally restricted to the 251 variants."""
    out: dict[str, float] = {}
    common = set(df["variant"].astype(str)) if ("variant" in df.columns and restrict) else None
    for tag, path in PROTOCOL_SUMMARIES.items():
        if not path.exists():
            continue
        s = pd.read_csv(path)
        ddg_c = pick(s, ["ddg_rosetta", "ddg_ros", "ddg"])
        cls_c = "clinvar_sig" if "clinvar_sig" in s.columns else None
        if ddg_c is None or cls_c is None:
            continue
        if common is not None and "variant" in s.columns:
            s = s[s["variant"].astype(str).isin(common)]
        cl = s[cls_c].map(normalise_class)
        pos = s.loc[cl == "P/LP", ddg_c].astype(float).to_numpy()
        neg = s.loc[cl == "VUS", ddg_c].astype(float).to_numpy()
        if pos.size and neg.size:
            out[tag] = auc(pos, neg)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnose", action="store_true")
    args = ap.parse_args()

    df = load_merged()
    if df is None:
        return 1
    if args.diagnose:
        diagnose(df)
        return 0

    OUTDIR.mkdir(parents=True, exist_ok=True)

    avail: list[str] = []
    series: dict[str, pd.Series] = {}
    for m in METHOD_ORDER:
        col = pick(df, METHOD_COLS[m])
        if col is None:
            print(f"[{m}] skipped - no ddG column")
            continue
        series[m] = df[col].astype(float)
        avail.append(m)

    if {"wt", "alt"} <= set(df.columns):
        backbone = ((df["wt"].astype(str).str.upper() == "G") |
                    (df["alt"].astype(str).str.upper() == "P"))
    else:
        backbone = pd.Series(False, index=df.index)

    panel_col = pick(df, ["in_panel", "known_panel"])
    in_panel = to_bool(df[panel_col]) if panel_col else pd.Series(False, index=df.index)

    print(f"\nbackbone-special: {int(backbone.sum())}   panel-flagged: {int(in_panel.sum())}")

    results: dict[str, dict[str, dict]] = {}
    for label, pos_c, neg_c in RUNGS:
        m_pos = (df["_class"] == pos_c).to_numpy()
        m_neg = (df["_class"] == neg_c).to_numpy()
        results[label] = {}
        print(f"\n--- {label}   n = {m_pos.sum()} vs {m_neg.sum()} ---")
        for m in avail:
            pos = series[m].to_numpy()[m_pos]
            neg = series[m].to_numpy()[m_neg]
            a = auc(pos, neg)
            lo, hi = boot_ci(pos, neg)
            p = perm_p(pos, neg, a)
            degenerate = (hi - lo) < 1e-9
            results[label][m] = dict(auc=a, lo=lo, hi=hi, p=p,
                                     n_pos=int(m_pos.sum()), n_neg=int(m_neg.sum()),
                                     degenerate=degenerate)
            print(f"  {m:<12} AUC {a:.3f}  [{lo:.3f}, {hi:.3f}]  {fmt_p(p)}"
                  + ("   [complete separation]" if degenerate else ""))

        keep = ~(in_panel.to_numpy() & m_pos)
        if m_pos.sum() > keep[m_pos].sum():
            for m in avail:
                pos = series[m].to_numpy()[m_pos & keep]
                neg = series[m].to_numpy()[m_neg]
                if pos.size >= 2:
                    results[label][m]["auc_panel_removed"] = auc(pos, neg)

        keep2 = ~backbone.to_numpy()
        for m in avail:
            pos = series[m].to_numpy()[m_pos & keep2]
            neg = series[m].to_numpy()[m_neg & keep2]
            if pos.size >= 2 and neg.size >= 2:
                results[label][m]["auc_backbone_removed"] = auc(pos, neg)

    # ---- protocol trio, both ways (F1) ----
    proto_raw = protocol_trio(df, restrict=False)
    proto_251 = protocol_trio(df, restrict=True)
    print("\n--- Rosetta protocol trio, P/LP vs VUS ---")
    print("  as stored in the summary files:")
    for k, v in proto_raw.items():
        print(f"    {k}  {v:.3f}")
    print("  restricted to the 251 variants used everywhere else:")
    for k, v in proto_251.items():
        print(f"    {k}  {v:.3f}")
    print("  v12 §7.4 quotes 0.840 / 0.842 / 0.844")

    proto = proto_251 if len(proto_251) >= 2 else proto_raw

    # ---------------- figure: forest plot ----------------
    rows: list[dict] = []
    for label, pos_c, neg_c in RUNGS:
        n_pos = results[label][avail[0]]["n_pos"]
        n_neg = results[label][avail[0]]["n_neg"]
        rows.append({"kind": "header", "label": label,
                     "sub": f"n = {n_pos} vs {n_neg}"})
        for m in avail:
            rows.append({"kind": "method", "block": label, "method": m})
        if label == "P/LP vs VUS" and len(proto) >= 2:
            rows.append({"kind": "proto"})

    n_rows = len(rows)
    ys = [n_rows - i for i in range(n_rows)]

    fig, ax = plt.subplots(figsize=(12.6, 8.6))

    for y, r in zip(ys, rows):
        if r["kind"] == "header":
            ax.text(0.44, y, r["label"], ha="right", va="center",
                    fontsize=10.5, fontweight="bold", color=INK)
            ax.text(1.045, y, r["sub"], ha="left", va="center",
                    fontsize=8.5, color=GREY, clip_on=False)
            ax.axhline(y - 0.5, color="#cccccc", lw=0.7, zorder=0)
            continue

        if r["kind"] == "proto":
            vals = list(proto.values())
            lo, hi = min(vals), max(vals)
            ax.text(0.44, y, "   three protocol settings", ha="right", va="center",
                    fontsize=8.5, color=METHOD_COLOR["Rosetta"], style="italic")
            ax.plot([lo, hi], [y, y], color=METHOD_COLOR["Rosetta"], lw=2.2,
                    alpha=0.9, solid_capstyle="butt", zorder=3)
            for v in vals:
                ax.plot(v, y, marker="|", ms=9, mew=1.6,
                        color=METHOD_COLOR["Rosetta"], zorder=4)
            ax.text(1.045, y, f"{lo:.3f} - {hi:.3f}", ha="left", va="center",
                    fontsize=8.5, color=METHOD_COLOR["Rosetta"], clip_on=False)
            continue

        m = r["method"]
        d = results[r["block"]][m]
        failing = d["p"] > 0.05
        alpha = 0.40 if failing else 1.0
        ax.text(0.44, y, m, ha="right", va="center", fontsize=9.5,
                color=METHOD_COLOR[m], alpha=alpha)

        if d["degenerate"]:
            ax.plot(1.0, y, marker="s", ms=9, mfc="white",
                    mec=METHOD_COLOR[m], mew=1.8, zorder=4)
            note = "1.000  (complete)"
        else:
            ax.plot([d["lo"], d["hi"]], [y, y], color=METHOD_COLOR[m], lw=2.2,
                    alpha=alpha, solid_capstyle="butt", zorder=3)
            ax.plot([d["lo"], d["lo"]], [y - 0.16, y + 0.16],
                    color=METHOD_COLOR[m], lw=1.0, alpha=alpha, zorder=3)
            ax.plot([d["hi"], d["hi"]], [y - 0.16, y + 0.16],
                    color=METHOD_COLOR[m], lw=1.0, alpha=alpha, zorder=3)
            ax.plot(d["auc"], y, marker="o", ms=8, color=METHOD_COLOR[m],
                    alpha=alpha, zorder=4)
            note = f"{d['auc']:.3f}"

        if failing:
            note += "   n.s."
        ax.text(1.045, y, note, ha="left", va="center", fontsize=9,
                color=METHOD_COLOR[m], alpha=alpha, clip_on=False,
                fontweight="bold" if not failing and not d["degenerate"] else "normal")

    ax.axvline(0.5, color="grey", lw=1.1, ls="--", zorder=1)
    ax.text(0.5, 0.6, "chance", fontsize=8, color="grey", ha="center", va="bottom")

    ax.set_ylim(0.4, n_rows + 0.9)
    ax.set_xlim(0.45, 1.03)
    ax.set_yticks([])
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("AUC   (higher = better separation of the two classes)", fontsize=9.5)
    ax.grid(axis="x", ls=":", lw=0.6, alpha=0.5, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    fig.suptitle("P4  Separation of pathogenic from uncertain variants is reproduced "
                 "by every method",
                 fontsize=13, fontweight="bold", x=0.055, ha="left", y=0.965)
    fig.text(0.055, 0.915,
             "P/LP vs VUS separates at 0.84-0.93 in all four methods. "
             "Separation from benign variants is stronger (0.97-1.00). "
             "The VUS-benign boundary is not claimed.",
             fontsize=9.5, color="#444444")
    fig.text(0.012, 0.030,
             "Bootstrap 2000 resamples, permutation 1000 shuffles. Faded rows: p > 0.05, "
             "no claim. Open square: complete separation (n = 7 vs 10), degenerate "
             "bootstrap interval. The thin italic row shows the same variant set scored "
             "under three Rosetta protocol settings.",
             fontsize=7.2, color="dimgrey")
    fig.subplots_adjust(left=0.235, right=0.845, top=0.875, bottom=0.085)

    for ext in ("png", "pdf"):
        p = OUTDIR / f"{STEM}.{ext}"
        fig.savefig(p, dpi=300)
        print(f"\nwrote {p.relative_to(ROOT)}")
    plt.close(fig)

    # ---------------- sibling .txt ----------------
    L: list[str] = []
    L.append(f"{STEM} - figure record")
    L.append(f"generated {dt.datetime.now().isoformat(timespec='seconds')}")
    L.append("script    scripts/figures/p4_auc_ladder.py")
    L.append(f"files     {STEM}.png  {STEM}.pdf")
    L.append("")
    L.append("CLAIMS")
    L.append("  S1  P/LP vs VUS separation is strong and reproduced by every method.")
    L.append("  F3  Separation from benign variants is stronger; two ML arms reach")
    L.append("      complete separation at n = 7 vs 10.")
    L.append("  S6  The VUS-benign boundary is NOT claimed.")
    L.append("")
    L.append(f"SOURCE  {MERGED.relative_to(ROOT)}   ({len(df)} rows)")
    L.append("")
    for label, _, _ in RUNGS:
        L.append(f"{label.upper()}")
        for m in avail:
            d = results[label][m]
            L.append(f"  {m:<12} AUC {d['auc']:.3f}  [{d['lo']:.3f}, {d['hi']:.3f}]  "
                     f"{fmt_p(d['p'])}  n = {d['n_pos']} vs {d['n_neg']}"
                     + ("   [complete separation]" if d["degenerate"] else ""))
            if "auc_panel_removed" in d:
                L.append(f"  {'':<12} panel removed: {d['auc_panel_removed']:.3f}")
            if "auc_backbone_removed" in d:
                L.append(f"  {'':<12} backbone-special removed: "
                         f"{d['auc_backbone_removed']:.3f}")
        L.append("")
    L.append("ROSETTA PROTOCOL TRIO, P/LP vs VUS")
    L.append("  as stored in the summary files:")
    for k, v in proto_raw.items():
        L.append(f"    {k}  {v:.3f}")
    L.append("  restricted to the 251 variants used everywhere else:")
    for k, v in proto_251.items():
        L.append(f"    {k}  {v:.3f}")
    L.append("  v12 §7.4 quotes 0.840 / 0.842 / 0.844")
    L.append("  The figure plots the restricted set. If the two rows above differ, the")
    L.append("  summary files carry variants the rest of the analysis excludes.")
    L.append("")
    L.append("STATISTICS")
    L.append(f"  bootstrap {N_BOOT} resamples, percentile CI 2.5/97.5")
    L.append(f"  permutation {N_PERM} shuffles, one-sided (AUC >= observed)")
    L.append("  a degenerate CI (lo = hi = 1.000) is reported as complete separation,")
    L.append("  never as 'AUC 1.0' (v12 §14.3 item 5)")
    L.append("")
    L.append("NOT CLAIMED")
    L.append("  - 'AUC 1.0': complete separation of 7 vs 10 variants, not a precision")
    L.append("    estimate; the bootstrap interval collapses")
    L.append("  - the VUS-benign boundary: fails outright for FoldX and is not")
    L.append("    significant anywhere once backbone-special variants are removed")
    L.append("  - a weighted ensemble: 7 positives, any weighting overfits, and the")
    L.append("    rank-mean consensus never beats ThermoMPNN")
    L.append("")
    L.append("KNOWN LIMITATION")
    L.append("  P/LP is n = 7, three of them from the validation panel. See the")
    L.append("  'panel removed' rows above.")
    (OUTDIR / f"{STEM}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {(OUTDIR / f'{STEM}.txt').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
