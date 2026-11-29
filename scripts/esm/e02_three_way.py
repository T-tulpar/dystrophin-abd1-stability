#!/usr/bin/env python3
"""
e02_three_way.py (v3) — Rosetta vs ThermoMPNN vs ESM-2 vs FoldX on the clinical variants.

v3 CHANGES (FoldX arm added)
  1. FoldX is a fourth column. Rename of the file is deliberately NOT done:
     v12 §9.4 lists it as e02_three_way.py, and a rename must be a coordinated
     note+code change (v12 §11.32). Naming debt recorded in the amendment log.
  2. The Gly/Pro commentary is now DATA-DRIVEN instead of asserting
     "Rosetta > ThermoMPNN > ESM-2". With FoldX in the table that sentence was
     no longer true: FoldX sits with the sequence-only model (0.793 vs 0.796),
     which falsifies v12 §7.5.6's "physics > GNN > sequence" ladder.
  3. spearman_perm_p is now two-sided. The v2 version used `>= observed`, which
     is wrong for any negative correlation.
  4. Reads out/foldx/ddg_foldx.csv (251 rows, 10 columns, v3 f02 schema).

v2 CHANGES (kept)
  1. Default --ros points at v3, the PRIMARY protocol.
  2. Explicit EXCLUDE_VARIANTS list, because the numeric screen does not catch
     S162R while §7.4 excludes it.

The four tools are not equally independent:
  Rosetta     uses 9D58 chain A coordinates
  ThermoMPNN  uses 9D58 chain A coordinates
  FoldX       uses 9D58 chain A coordinates (RepairPDB-completed)
  ESM-2       uses the sequence only
So Rosetta-ThermoMPNN-FoldX correlations are partly a shared-input effect; the
ESM-2 correlations are the only ones that test an independent signal.

Reads
  out/rosetta/ddg_clin277_v3_summary.csv
  out/thermompnn/ddg_saturation.csv
  out/esm/ddg_esm.csv
  out/foldx/ddg_foldx.csv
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

TOOLS = {
    "Rosetta": "ddg_ros",
    "ThermoMPNN": "ddg_tm",
    "ESM2": "ddg_esm",
    "FoldX": "ddg_foldx",
}
SHARED_9D58 = {"Rosetta", "ThermoMPNN", "FoldX"}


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
    """Two-sided (v3). v2 compared with >= only, which is invalid for rho < 0."""
    hits = sum(abs(spearman(x, RNG.permutation(y))) >= abs(observed)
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
    ap.add_argument("--foldx", type=Path, default=Path("out/foldx/ddg_foldx.csv"))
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
    fx = pd.read_csv(args.foldx).rename(columns={"ddg": "ddg_foldx"})

    say("=" * 78)
    say("LOAD")
    say("=" * 78)
    say(f"Rosetta    {len(ros):>5} rows   ({args.ros.name})")
    say(f"ThermoMPNN {len(tm):>5} rows, {tm['uniprot_pos'].nunique()} positions")
    say(f"ESM-2      {len(esm):>5} rows, {esm['uniprot_pos'].nunique()} positions")
    say(f"FoldX      {len(fx):>5} rows   ({args.foldx.name})")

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

    # FoldX must cover exactly the same clinical set; report any gap loudly.
    fx_keys = set(zip(fx["uniprot_pos"], fx["wt"], fx["alt"]))
    ros_keys = set(zip(ros["uniprot_pos"], ros["wt"], ros["alt"]))
    only_ros = ros_keys - fx_keys
    only_fx = fx_keys - ros_keys
    if only_ros:
        say(f"!! {len(only_ros)} Rosetta variants have no FoldX value: "
            f"{sorted(only_ros)[:5]}")
    if only_fx:
        say(f"!! {len(only_fx)} FoldX variants are not in the Rosetta set: "
            f"{sorted(only_fx)[:5]}")
    if not only_ros and not only_fx:
        say("[screen] FoldX and Rosetta cover the same clinical set")

    # ----------------------------------------------------------------- merge
    key = ["uniprot_pos", "wt", "alt"]
    merged = ros.merge(tm[key + ["ddg_tm"]], on=key, how="left")
    merged = merged.merge(esm[key + ["ddg_esm"]], on=key, how="left")
    merged = merged.merge(fx[key + ["ddg_foldx"]], on=key, how="left")

    for tool, col in TOOLS.items():
        n_miss = int(merged[col].isna().sum())
        say(f"[merge] {tool:<11} {len(merged) - n_miss}/{len(merged)} matched")
        if n_miss:
            for _, r in merged[merged[col].isna()].iterrows():
                say(f"        !! {r['variant']} (UniProt {r['uniprot_pos']}) missing")

    merged = merged.dropna(subset=list(TOOLS.values()))
    say(f"[merge] {len(merged)} variants with all four predictions")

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
    say("permutation p for each pair, two-sided (0.0010 is the 1/1001 floor -> p < 0.002):")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rho = spearman(merged[TOOLS[a]], merged[TOOLS[b]])
            p = spearman_perm_p(merged[TOOLS[a]].to_numpy(float),
                                merged[TOOLS[b]].to_numpy(float), rho)
            tag = "  (shared 9D58)" if a in SHARED_9D58 and b in SHARED_9D58 else ""
            say(f"  {a:<11} vs {b:<11} rho {rho:+.3f}   p {p:.4f}{tag}")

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
    gp: dict[str, dict[str, float]] = {}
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
        gp[label.strip()] = {}
        for tool in names:
            v = float(sub[f"pct_{tool}"].mean())
            gp[label.strip()][tool] = round(v, 3)
            row += f"{v:>13.3f}"
        say(row)

    # ---- interpretation, computed rather than asserted ---------------------
    say()
    ub_key = "of which upper_bound"
    if ub_key in gp:
        ranked = sorted(gp[ub_key].items(), key=lambda kv: -kv[1])
        say("  upper-bound subset, ranked: "
            + " > ".join(f"{k} {v:.3f}" for k, v in ranked))
        fx_v = gp[ub_key].get("FoldX")
        ro_v = gp[ub_key].get("Rosetta")
        es_v = gp[ub_key].get("ESM2")
        if fx_v is not None and ro_v is not None:
            if fx_v >= ro_v - 0.03:
                say("  -> FoldX reproduces Rosetta's inflation: the ordering survives "
                    "a change of FORCE FIELD, not only of method family.")
            elif es_v is not None and abs(fx_v - es_v) <= 0.05:
                say("  -> FoldX sits with the sequence-only model, NOT with Rosetta.")
                say("     The Gly/Pro inflation is therefore specific to the Rosetta")
                say("     cartesian protocol, not to physics-based scoring in general.")
                say("     v12 §7.5.6's 'physics > GNN > sequence' ladder is FALSIFIED.")
            else:
                say("  -> FoldX is intermediate: the ordering is neither reproduced "
                    "nor flatly contradicted. Report the three values and say so.")
    say()
    say("Rosetta, ThermoMPNN and FoldX share the 9D58 backbone; ESM-2 does not.")
    say("A high value in all four means the inflation is not a shared-structure")
    say("artefact. A high value in Rosetta alone means it is a protocol artefact.")

    # ------------------------------------------------------------------ heatmap
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        mat = np.array([[spearman(merged[TOOLS[a]], merged[TOOLS[b]]) for b in names]
                        for a in names])
        fig, ax = plt.subplots(figsize=(5.8, 5.0))
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20)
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
