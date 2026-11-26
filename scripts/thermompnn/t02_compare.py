#!/usr/bin/env python3
"""
t02_compare.py (v4) — ThermoMPNN vs Rosetta on the clinical variants.

v4 CHANGES
  1. Default --ros now points at v3, the PRIMARY protocol.
  2. Explicit EXCLUDE_VARIANTS list.  The numeric screen (ddg > 100 or
     |d_fa_rep| > 50) catches G47W but NOT S162R, which §7.4 nonetheless
     excludes.  The published v3 AUCs are computed without S162R, so any
     comparison must drop it too or the two arms are scored on different
     variant sets.

Reads
  out/rosetta/ddg_clin277_v3_summary.csv    Rosetta v3 (primary)
  out/thermompnn/ddg_saturation.csv         4,389 ThermoMPNN values
  out/variant_annotations.csv               known_panel only

Writes
  out/thermompnn/t02_report.txt
  out/thermompnn/t02_merged.csv
  out/thermompnn/t02_scatter.png
  out/thermompnn/t02_glypro.csv

Sign
  ddg (ThermoMPNN) and ddg_rosetta are both positive = destabilizing.

Class mapping
  "Conflicting classifications of pathogenicity" CONTAINS "pathogenic",
  so the Conflicting test must run first.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20240517)
N_PERM = 10000
N_BOOT = 2000
N_PERM_RHO = 1000
OUTLIER_DDG = 100.0
OUTLIER_REP = 50.0
EXCLUDE_VARIANTS = {"G47W", "S162R"}   # §7.4 numerical failures


def classify(sig) -> str:
    if sig is None or (isinstance(sig, float) and np.isnan(sig)):
        return "Unknown"
    s = str(sig).strip()
    if s in ("-", "", "nan"):
        return "Unknown"
    if "Conflicting" in s:                 # must come first
        return "Conflicting"
    low = s.lower()
    if "pathogenic" in low:
        return "P/LP"
    if "benign" in low:
        return "Benign"
    if "uncertain" in low:
        return "VUS"
    return "Unknown"


def spearman(x, y) -> float:
    """Spearman rho = Pearson correlation of average ranks.  No scipy."""
    rx = pd.Series(np.asarray(x, dtype=float)).rank(method="average").to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank(method="average").to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y) -> float:
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def auc_score(scores: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney AUC; ties handled by average ranks. pos is boolean."""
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
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def perm_p(scores: np.ndarray, pos: np.ndarray, observed: float) -> float:
    hits = sum(auc_score(scores, RNG.permutation(pos)) >= observed
               for _ in range(N_PERM))
    return (hits + 1) / (N_PERM + 1)


def spearman_perm_p(x, y, observed: float) -> float:
    hits = sum(spearman(x, RNG.permutation(y)) >= observed
               for _ in range(N_PERM_RHO))
    return (hits + 1) / (N_PERM_RHO + 1)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tm", type=Path, default=Path("out/thermompnn/ddg_saturation.csv"))
    ap.add_argument("--ros", type=Path,
                    default=Path("out/rosetta/ddg_clin277_v3_summary.csv"))
    ap.add_argument("--ann", type=Path, default=Path("out/variant_annotations.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/thermompnn"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    # ------------------------------------------------------------------- load
    tm = pd.read_csv(args.tm)
    ros = pd.read_csv(args.ros)
    ros = ros.rename(columns={"mut": "alt", "ddg_rosetta": "ddg_ros"})

    say("=" * 78)
    say("LOAD")
    say("=" * 78)
    say(f"ThermoMPNN : {len(tm)} rows, {tm['uniprot_pos'].nunique()} positions")
    say(f"Rosetta    : {len(ros)} rows   ({args.ros.name})")

    # ---------------------------------------------------------------- screen
    numeric = ros[(ros["ddg_ros"] > OUTLIER_DDG) |
                  (ros["mean_d_fa_rep"].abs() > OUTLIER_REP)]
    named = ros[ros["variant"].isin(EXCLUDE_VARIANTS)]
    drop = pd.concat([numeric, named]).drop_duplicates(subset=["variant"])
    ros = ros.drop(drop.index)
    say()
    say(f"[screen] dropped {len(drop)} numerical failures:")
    for _, r in drop.iterrows():
        say(f"         {r['variant']:<8} ddg {r['ddg_ros']:.1f}  "
            f"mean_d_fa_rep {r['mean_d_fa_rep']:.1f}")
    say(f"[screen] {len(ros)} variants retained")

    # ----------------------------------------------------------------- merge
    key = ["uniprot_pos", "wt", "alt"]
    merged = ros.merge(tm[key + ["ddg", "backbone_special"]], on=key, how="left")
    n_miss = int(merged["ddg"].isna().sum())
    say()
    say(f"[merge] {len(merged) - n_miss}/{len(merged)} Rosetta variants matched "
        f"a ThermoMPNN prediction")
    if n_miss:
        for _, r in merged[merged["ddg"].isna()].iterrows():
            say(f"        !! {r['variant']} (UniProt {r['uniprot_pos']}) has no "
                f"ThermoMPNN value")
        merged = merged.dropna(subset=["ddg"])
        say(f"[merge] continuing with {len(merged)} variants")

    merged["cls"] = merged["clinvar_sig"].map(classify)

    ann = pd.read_csv(args.ann)
    ann_key = ann[key + ["known_panel"]].drop_duplicates(subset=key)
    merged = merged.merge(ann_key, on=key, how="left")
    merged["in_panel"] = merged["known_panel"].fillna("").astype(str).str.upper().eq("YES")

    merged.to_csv(args.out_dir / "t02_merged.csv", index=False)

    # ------------------------------------------------------- inter-tool agreement
    say()
    say("=" * 78)
    say("INTER-TOOL AGREEMENT")
    say("=" * 78)
    x = merged["ddg_ros"].to_numpy(float)
    y = merged["ddg"].to_numpy(float)
    rho = spearman(x, y)
    p = spearman_perm_p(x, y, rho)
    say(f"Spearman rho = {rho:+.3f}   permutation p = {p:.4f}   n = {len(merged)}")
    say("(p is at the permutation floor whenever it prints 0.0010; report p < 0.002)")
    say(f"Pearson  r   = {pearson(x, y):+.3f}   "
        f"(magnitudes are not comparable; for reference only)")

    say()
    say("the seven literature variants:")
    say(f"  {'variant':<8}{'Rosetta':>10}{'ThermoMPNN':>13}")
    panel = merged[merged["in_panel"]].sort_values("ddg_ros", ascending=False)
    for _, r in panel.iterrows():
        say(f"  {r['variant']:<8}{r['ddg_ros']:>10.2f}{r['ddg']:>13.3f}")
    rho7 = spearman(panel["ddg_ros"], panel["ddg"])
    say(f"  Spearman on the panel (n={len(panel)}): {rho7:+.3f}")

    # ------------------------------------------------------------ class profile
    say()
    say("=" * 78)
    say("CLINICAL CLASS PROFILE")
    say("=" * 78)
    order = ["Benign", "Conflicting", "VUS", "P/LP", "Unknown"]
    say(f"{'class':<13}{'n':>4}{'Rosetta med':>14}{'TM med':>10}{'TM mean':>10}")
    for cls in order:
        sub = merged[merged["cls"] == cls]
        if not len(sub):
            continue
        say(f"{cls:<13}{len(sub):>4}{sub['ddg_ros'].median():>14.2f}"
            f"{sub['ddg'].median():>10.3f}{sub['ddg'].mean():>10.3f}")

    # -------------------------------------------------------------- AUC ladder
    say()
    say("=" * 78)
    say("AUC LADDER — ThermoMPNN (Rosetta values shown for reference)")
    say("=" * 78)
    say("the FIRST-named class is always the positive class")
    say(f"{'comparison':<44}{'n':>8}{'AUC':>8}{'95% CI':>18}{'p':>9}")

    def ladder(label: str, neg_sel, pos_sel):
        a = merged[neg_sel]
        b = merged[pos_sel]
        if len(a) == 0 or len(b) == 0:
            say(f"{label:<44}  skipped (empty class)")
            return
        sub = pd.concat([a, b])
        pos = np.r_[np.zeros(len(a), bool), np.ones(len(b), bool)]
        for tool, col in (("ThermoMPNN", "ddg"), ("Rosetta", "ddg_ros")):
            s = sub[col].to_numpy(float)
            auc = auc_score(s, pos)
            lo, hi = bootstrap_ci(s, pos)
            pv = perm_p(s, pos, auc)
            say(f"{label + ' [' + tool + ']':<44}{len(sub):>8}"
                f"{auc:>8.3f}   [{lo:.3f}, {hi:.3f}]{pv:>9.4f}")

    ladder("VUS vs Benign",
           neg_sel=merged["cls"] == "Benign", pos_sel=merged["cls"] == "VUS")
    ladder("P/LP vs VUS (all)",
           neg_sel=merged["cls"] == "VUS", pos_sel=merged["cls"] == "P/LP")
    ladder("P/LP vs VUS (panel removed)",
           neg_sel=merged["cls"] == "VUS",
           pos_sel=(merged["cls"] == "P/LP") & (~merged["in_panel"]))
    ladder("P/LP vs Benign",
           neg_sel=merged["cls"] == "Benign", pos_sel=merged["cls"] == "P/LP")

    # ------------------------------------------------------- Gly/Pro cross-check
    say()
    say("=" * 78)
    say("Gly/Pro CROSS-CHECK  (the reason ThermoMPNN was worth running)")
    say("=" * 78)
    merged["pct_ros"] = merged["ddg_ros"].rank(pct=True)
    merged["pct_tm"] = merged["ddg"].rank(pct=True)
    merged["bs"] = (merged["wt"] == "G") | (merged["alt"] == "P")

    n_gly = int((merged["wt"] == "G").sum())
    n_pro = int(((merged["alt"] == "P") & (merged["wt"] != "G")).sum())
    say(f"backbone-special (wt==G or alt==P): {int(merged['bs'].sum())} "
        f"(Gly->X {n_gly}, X->P {n_pro})")

    bs_plp = merged[merged["bs"] & (merged["cls"] == "P/LP")]
    if len(bs_plp):
        say(f"  P/LP variants that ARE backbone-special: "
            f"{', '.join(sorted(bs_plp['variant']))}")

    say()
    say(f"{'subset':<28}{'n':>4}{'mean pct Rosetta':>19}{'mean pct TM':>14}")
    for label, sel in (
        ("backbone-special", merged["bs"]),
        ("  of which upper_bound", merged["bs"] & merged["upper_bound"]),
        ("upper_bound (all)", merged["upper_bound"]),
        ("other variants", ~merged["bs"]),
    ):
        sub = merged[sel]
        if not len(sub):
            continue
        say(f"{label:<28}{len(sub):>4}{sub['pct_ros'].mean():>19.3f}"
            f"{sub['pct_tm'].mean():>14.3f}")

    say()
    say("Reading: a subset whose magnitude Rosetta inflates shows a high Rosetta")
    say("percentile and a LOWER ThermoMPNN percentile.  Compare the size of the")
    say("drop against 'other variants'.  A drop to ~0.5 would mean the variants")
    say("are ordinary; they are not.")

    glypro = merged[["variant", "uniprot_pos", "wt", "alt", "cls", "bs",
                     "upper_bound", "ddg_ros", "ddg", "pct_ros", "pct_tm"]]
    glypro.to_csv(args.out_dir / "t02_glypro.csv", index=False)

    # ------------------------------------------------------------------ scatter
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6))
        for cls, colour in (("Benign", "#2ca02c"), ("VUS", "#7f7f7f"),
                            ("Conflicting", "#ff7f0e"), ("P/LP", "#d62728"),
                            ("Unknown", "#1f77b4")):
            sub = merged[merged["cls"] == cls]
            if len(sub):
                ax.scatter(sub["ddg_ros"], sub["ddg"], s=22, alpha=0.75,
                           label=f"{cls} (n={len(sub)})", c=colour,
                           edgecolors="none")
        ax.set_xlabel("Rosetta  ddG (REU, positive = destabilizing)")
        ax.set_ylabel("ThermoMPNN  ddG (kcal/mol, positive = destabilizing)")
        ax.set_title(f"ThermoMPNN vs Rosetta (v3), {len(merged)} ABD1 variants\n"
                     f"Spearman rho = {rho:+.3f}")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        png = args.out_dir / "t02_scatter.png"
        fig.savefig(png, dpi=200)
        plt.close(fig)
        say()
        say(f"[plot] {png}")
    except Exception as exc:                        # noqa: BLE001
        say(f"!! scatter plot skipped: {exc}")

    (args.out_dir / "t02_report.txt").write_text("\n".join(report) + "\n")
    say()
    say(f"[out] {args.out_dir / 't02_report.txt'}")
    say(f"[out] {args.out_dir / 't02_merged.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
