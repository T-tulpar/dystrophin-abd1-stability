#!/usr/bin/env python3
"""
e02_three_way.py (v2) — Rosetta vs ThermoMPNN vs ESM-2 on the clinical variants.

v2 CHANGES
  1. Default --ros now points at v3, the PRIMARY protocol.
  2. Explicit EXCLUDE_VARIANTS list, because the numeric screen does not catch
     S162R while §7.4 excludes it.  The published v3 AUCs are computed without
     it, so every arm must drop it or the tools are scored on different sets.

The three tools are not equally independent:
  Rosetta     uses 9D58 chain A coordinates
  ThermoMPNN  uses 9D58 chain A coordinates
  ESM-2       uses the sequence only
So the Rosetta-ThermoMPNN correlation is partly a shared-input effect; the
ESM-2 correlations are the only ones that test an independent signal.

Reads
  out/rosetta/ddg_clin277_v3_summary.csv
  out/thermompnn/ddg_saturation.csv
  out/esm/ddg_esm.csv
  out/variant_annotations.csv        (known_panel only)

Writes
  out/esm/e02_report.txt
  out/esm/e02_merged.csv
  out/esm/e02_corr.png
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

TOOLS = {"Rosetta": "ddg_ros", "ThermoMPNN": "ddg_tm", "ESM2": "ddg_esm"}


def classify(sig) -> str:
    if sig is None or (isinstance(sig, float) and np.isnan(sig)):
        return "Unknown"
    s = str(sig).strip()
    if s in ("-", "", "nan"):
        return "Unknown"
    if "Conflicting" in s:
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
    rx = pd.Series(np.asarray(x, dtype=float)).rank(method="average").to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank(method="average").to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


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
    ap.add_argument("--ros", type=Path,
                    default=Path("out/rosetta/ddg_clin277_v3_summary.csv"))
    ap.add_argument("--tm", type=Path, default=Path("out/thermompnn/ddg_saturation.csv"))
    ap.add_argument("--esm", type=Path, default=Path("out/esm/ddg_esm.csv"))
    ap.add_argument("--ann", type=Path, default=Path("out/variant_annotations.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/esm"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    # ------------------------------------------------------------------- load
    ros = pd.read_csv(args.ros).rename(columns={"mut": "alt", "ddg_rosetta": "ddg_ros"})
    tm = pd.read_csv(args.tm).rename(columns={"ddg": "ddg_tm"})
    esm = pd.read_csv(args.esm).rename(columns={"ddg": "ddg_esm"})

    say("=" * 78)
    say("LOAD")
    say("=" * 78)
    say(f"Rosetta    {len(ros):>5} rows   ({args.ros.name})")
    say(f"ThermoMPNN {len(tm):>5} rows, {tm['uniprot_pos'].nunique()} positions")
    say(f"ESM-2      {len(esm):>5} rows, {esm['uniprot_pos'].nunique()} positions")

    numeric = ros[(ros["ddg_ros"] > OUTLIER_DDG) |
                  (ros["mean_d_fa_rep"].abs() > OUTLIER_REP)]
    named = ros[ros["variant"].isin(EXCLUDE_VARIANTS)]
    drop = pd.concat([numeric, named]).drop_duplicates(subset=["variant"])
    ros = ros.drop(drop.index)
    say()
    say(f"[screen] dropped {len(drop)} numerical failures -> {len(ros)} clinical variants")
    for _, r in drop.iterrows():
        say(f"         {r['variant']:<8} ddg {r['ddg_ros']:.1f}  "
            f"mean_d_fa_rep {r['mean_d_fa_rep']:.1f}")

    # ----------------------------------------------------------------- merge
    key = ["uniprot_pos", "wt", "alt"]
    merged = ros.merge(tm[key + ["ddg_tm"]], on=key, how="left")
    merged = merged.merge(esm[key + ["ddg_esm"]], on=key, how="left")

    for tool, col in TOOLS.items():
        n_miss = int(merged[col].isna().sum())
        say(f"[merge] {tool:<11} {len(merged) - n_miss}/{len(merged)} matched")
        if n_miss:
            for _, r in merged[merged[col].isna()].iterrows():
                say(f"        !! {r['variant']} (UniProt {r['uniprot_pos']}) missing")

    merged = merged.dropna(subset=list(TOOLS.values()))
    say(f"[merge] {len(merged)} variants with all three predictions")

    merged["cls"] = merged["clinvar_sig"].map(classify)
    ann = pd.read_csv(args.ann)
    ann_key = ann[key + ["known_panel"]].drop_duplicates(subset=key)
    merged = merged.merge(ann_key, on=key, how="left")
    merged["in_panel"] = merged["known_panel"].fillna("").astype(str).str.upper().eq("YES")

    for tool in TOOLS:
        merged[f"pct_{tool}"] = merged[TOOLS[tool]].rank(pct=True)
    merged["consensus"] = merged[[f"pct_{t}" for t in TOOLS]].mean(axis=1)

    merged.to_csv(args.out_dir / "e02_merged.csv", index=False)

    # ------------------------------------------------------- agreement matrix
    say()
    say("=" * 78)
    say("PAIRWISE AGREEMENT  (Spearman, n = %d)" % len(merged))
    say("=" * 78)
    names = list(TOOLS)
    say(f"{'':<13}" + "".join(f"{n:>14}" for n in names))
    for a in names:
        row = f"{a:<13}"
        for b in names:
            row += f"{'-' if a == b else f'{spearman(merged[TOOLS[a]], merged[TOOLS[b]]):.3f}':>14}"
        say(row)

    say()
    say("permutation p for each pair (0.0010 is the 1/1001 floor -> p < 0.002):")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rho = spearman(merged[TOOLS[a]], merged[TOOLS[b]])
            p = spearman_perm_p(merged[TOOLS[a]].to_numpy(float),
                                merged[TOOLS[b]].to_numpy(float), rho)
            say(f"  {a:<11} vs {b:<11} rho {rho:+.3f}   p {p:.4f}")

    say()
    say("on the seven literature variants only:")
    panel = merged[merged["in_panel"]]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            say(f"  {a:<11} vs {b:<11} "
                f"rho {spearman(panel[TOOLS[a]], panel[TOOLS[b]]):+.3f}   (n={len(panel)})")

    # ------------------------------------------------------------ class profile
    say()
    say("=" * 78)
    say("CLINICAL CLASS PROFILE  (median percentile rank; 0.5 = average variant)")
    say("=" * 78)
    order = ["Benign", "Conflicting", "VUS", "P/LP", "Unknown"]
    say(f"{'class':<13}{'n':>4}" + "".join(f"{n:>13}" for n in names) + f"{'consensus':>12}")
    for cls in order:
        sub = merged[merged["cls"] == cls]
        if not len(sub):
            continue
        row = f"{cls:<13}{len(sub):>4}"
        for tool in names:
            row += f"{sub[f'pct_{tool}'].median():>13.3f}"
        row += f"{sub['consensus'].median():>12.3f}"
        say(row)

    # -------------------------------------------------------------- AUC ladder
    say()
    say("=" * 78)
    say("AUC LADDER  (the FIRST-named class is the positive class)")
    say("=" * 78)
    say(f"{'comparison':<40}" + "".join(f"{n:>11}" for n in names) + f"{'consensus':>11}")

    scores = {t: merged[TOOLS[t]].to_numpy(float) for t in names}
    scores["consensus"] = merged["consensus"].to_numpy(float)
    all_names = list(names) + ["consensus"]

    def ladder(label: str, neg_sel, pos_sel):
        a, b = merged[neg_sel], merged[pos_sel]
        if len(a) == 0 or len(b) == 0:
            say(f"{label:<40}  skipped")
            return
        idx = np.r_[np.where(neg_sel)[0], np.where(pos_sel)[0]]
        pos = np.r_[np.zeros(len(a), bool), np.ones(len(b), bool)]
        row = f"{label:<40}"
        for name in all_names:
            row += f"{auc_score(scores[name][idx], pos):>11.3f}"
        say(row)

    ladder("VUS vs Benign",
           neg_sel=(merged["cls"] == "Benign").to_numpy(),
           pos_sel=(merged["cls"] == "VUS").to_numpy())
    ladder("P/LP vs VUS (all)",
           neg_sel=(merged["cls"] == "VUS").to_numpy(),
           pos_sel=(merged["cls"] == "P/LP").to_numpy())
    ladder("P/LP vs VUS (panel removed)",
           neg_sel=(merged["cls"] == "VUS").to_numpy(),
           pos_sel=((merged["cls"] == "P/LP") & (~merged["in_panel"])).to_numpy())
    ladder("P/LP vs Benign",
           neg_sel=(merged["cls"] == "Benign").to_numpy(),
           pos_sel=(merged["cls"] == "P/LP").to_numpy())

    say()
    say("CI and p for the two hardest rungs:")
    for label, neg_sel, pos_sel in (
        ("VUS vs Benign",
         (merged["cls"] == "Benign").to_numpy(),
         (merged["cls"] == "VUS").to_numpy()),
        ("P/LP vs VUS",
         (merged["cls"] == "VUS").to_numpy(),
         (merged["cls"] == "P/LP").to_numpy()),
    ):
        idx = np.r_[np.where(neg_sel)[0], np.where(pos_sel)[0]]
        pos = np.r_[np.zeros(int(neg_sel.sum()), bool), np.ones(int(pos_sel.sum()), bool)]
        for name in all_names:
            s = scores[name][idx]
            auc = auc_score(s, pos)
            lo, hi = bootstrap_ci(s, pos)
            pv = perm_p(s, pos, auc)
            say(f"  {label:<20} {name:<11} AUC {auc:.3f}  "
                f"[{lo:.3f}, {hi:.3f}]  p {pv:.4f}")

    # ------------------------------------------------------- Gly/Pro cross-check
    say()
    say("=" * 78)
    say("Gly/Pro CROSS-CHECK  (mean percentile rank within the clinical set)")
    say("=" * 78)
    merged["bs"] = (merged["wt"] == "G") | (merged["alt"] == "P")
    say(f"backbone-special: {int(merged['bs'].sum())} of {len(merged)}")
    say()
    say(f"{'subset':<26}{'n':>4}" + "".join(f"{n:>13}" for n in names))
    for label, sel in (
        ("backbone-special", merged["bs"]),
        ("  of which upper_bound", merged["bs"] & merged["upper_bound"]),
        ("upper_bound (all)", merged["upper_bound"]),
        ("other variants", ~merged["bs"]),
    ):
        sub = merged[sel]
        if not len(sub):
            continue
        row = f"{label:<26}{len(sub):>4}"
        for tool in names:
            row += f"{sub[f'pct_{tool}'].mean():>13.3f}"
        say(row)

    say()
    say("Rosetta and ThermoMPNN share the 9D58 backbone; ESM-2 does not.  If the")
    say("inflation were purely a rigid-backbone artefact, only the first two would")
    say("be high and ESM-2 would sit near 0.5.  A graded pattern")
    say("Rosetta > ThermoMPNN > ESM-2 means the inflation is real but partial:")
    say("all three still rank these variants above the median.")

    # ------------------------------------------------------------------ heatmap
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        mat = np.array([[spearman(merged[TOOLS[a]], merged[TOOLS[b]]) for b in names]
                        for a in names])
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                txt = "-" if i == j else f"{mat[i, j]:.3f}"
                ax.text(j, i, txt, ha="center", va="center",
                        color="white" if mat[i, j] < 0.6 else "black", fontsize=10)
        ax.set_title(f"Spearman agreement, {len(merged)} ABD1 variants (Rosetta v3)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        png = args.out_dir / "e02_corr.png"
        fig.savefig(png, dpi=200)
        plt.close(fig)
        say()
        say(f"[plot] {png}")
    except Exception as exc:                        # noqa: BLE001
        say(f"!! heatmap skipped: {exc}")

    (args.out_dir / "e02_report.txt").write_text("\n".join(report) + "\n")
    say()
    say(f"[out] {args.out_dir / 'e02_report.txt'}")
    say(f"[out] {args.out_dir / 'e02_merged.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
