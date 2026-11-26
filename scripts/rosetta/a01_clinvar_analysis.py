#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clinical-class analysis of the Rosetta ddG landscape.  (v3)

v3 changes:
  * VERDICT LOGIC FIXED. v2 compared d_fa_rep against |d_fa_dun| and, when the
    inequality failed, concluded "same mechanism as L54R". That inference is
    invalid: the term *profiles* are opposite (L54R is desolvation-driven,
    fa_sol +10.4; Gly->X is rotamer/steric-driven, fa_dun +6.0 / fa_rep +3.5
    with fa_sol -1.1). v3 reports the full profile and classifies by the share
    of "backbone" terms (strain, repulsion, phi/psi) versus "physical" terms
    (solvation, packing, electrostatics).
  * BACKBONE_SPECIAL FLAG. A variant is backbone-special if the WILD TYPE is
    glycine OR the MUTANT is proline -- both positions need backbone freedom a
    rigid scaffold cannot provide. Note the asymmetry: Gly->X is about losing
    glycine's unique phi/psi range, X->P is about introducing proline's.
  * THREE-WAY PROFILE COMPARISON (Gly->X vs X->P vs the rest). If the two
    backbone-special classes share a signature that the rest lack, the
    rigid-backbone hypothesis is supported; if they differ, it is not.
  * The ladder is recomputed with backbone-special variants removed.

No scipy dependency. Run in the abd1 environment:

    conda activate abd1
    python scripts/rosetta/a01_clinvar_analysis.py

    # after the upgraded protocol run:
    python scripts/rosetta/a01_clinvar_analysis.py \
        --summary out/rosetta/ddg_clin277_v2_summary.csv \
        --rows    out/rosetta/ddg_clin277_v2.csv \
        --json    out/rosetta/a01_results_v2.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "rosetta"
DEFAULT_SUMMARY = OUT / "ddg_clin277_summary.csv"
DEFAULT_ROWS = OUT / "ddg_clin277.csv"

# Explicit sets -- "Conflicting classifications of pathogenicity" contains the
# substring "pathogenic" and must never be matched naively (contract invariant 5).
PLP = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
VUS = {"Uncertain significance"}
CONFLICTING = {"Conflicting classifications of pathogenicity"}
BENIGN = {"Benign", "Likely benign", "Benign/Likely benign"}

LITERATURE = {"K18N", "L54R", "D165V", "A168D", "A171P", "L172H", "Y231N"}

ORDINAL = {"Benign": 0, "VUS": 1, "P/LP": 2}

NUMERIC_FAILURE_DDG = 100.0
NUMERIC_FAILURE_FA_REP = 50.0
UPPER_BOUND_FA_REP = 5.0

TERMS = ("fa_atr", "fa_rep", "fa_sol", "fa_elec", "fa_dun",
         "cart_bonded", "hbond_sr_bb", "hbond_lr_bb", "rama", "omega",
         "p_aa_pp", "ref")

# Terms that indicate the rigid scaffold is straining rather than the mutation
# being physically costly. p_aa_pp is the phi/psi term and is the single most
# diagnostic one for glycine positions.
BACKBONE_TERMS = ("fa_dun", "fa_rep", "p_aa_pp", "omega", "cart_bonded")
PHYSICAL_TERMS = ("fa_sol", "fa_atr", "fa_elec", "hbond_sr_bb", "hbond_lr_bb", "ref")


# --------------------------------------------------------------------------- #
# Classification and statistics
# --------------------------------------------------------------------------- #

def classify(sig) -> str:
    s = "" if pd.isna(sig) else str(sig).strip()
    if s in PLP:
        return "P/LP"
    if s in VUS:
        return "VUS"
    if s in CONFLICTING:
        return "Conflicting"
    if s in BENIGN:
        return "Benign"
    return "Unknown"


def auc(pos, neg) -> float:
    """Rank-based AUC: P(a random positive scores higher than a random negative)."""
    n1, n2 = len(pos), len(neg)
    if n1 == 0 or n2 == 0:
        return float("nan")
    ranks = pd.Series(list(pos) + list(neg)).rank()
    u = ranks.iloc[:n1].sum() - n1 * (n1 + 1) / 2.0
    return u / (n1 * n2)


def bootstrap_ci(pos, neg, n_boot=2000, seed=0):
    rng = random.Random(seed)
    pos, neg = list(pos), list(neg)
    if len(pos) < 2 or len(neg) < 2:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n_boot):
        p = [pos[rng.randrange(len(pos))] for _ in pos]
        q = [neg[rng.randrange(len(neg))] for _ in neg]
        vals.append(auc(p, q))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def permutation_p_auc(pos, neg, n_perm=5000, seed=0):
    rng = random.Random(seed)
    obs = auc(pos, neg)
    pooled = list(pos) + list(neg)
    n1 = len(pos)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if auc(pooled[:n1], pooled[n1:]) >= obs:
            ge += 1
    return obs, ge / n_perm


def spearman(x, y) -> float:
    rx = pd.Series(list(x)).rank()
    ry = pd.Series(list(y)).rank()
    return float(rx.corr(ry))


def permutation_p_spearman(values, groups, n_perm=5000, seed=0):
    obs = spearman(values, groups)
    rng = random.Random(seed)
    v, g = list(values), list(groups)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(v)
        if spearman(v, g) >= obs:
            ge += 1
    return obs, ge / n_perm


def describe(label, values) -> str:
    s = pd.Series(list(values)).dropna()
    if len(s) == 0:
        return f"  {label:<12} n=0"
    return (f"  {label:<12} n={len(s):>4}   median {s.median():+8.2f}   "
            f"mean {s.mean():+8.2f}   IQR [{s.quantile(.25):+.2f}, "
            f"{s.quantile(.75):+.2f}]   max {s.max():+.2f}")


def compare(name, pos, neg, n_boot, n_perm, note=""):
    print(f"\n--- {name} ---")
    print(describe("positive", pos))
    print(describe("negative", neg))
    if len(pos) < 2 or len(neg) < 2:
        print("  too few variants for an AUC")
        return None
    a = auc(pos, neg)
    lo, hi = bootstrap_ci(pos, neg, n_boot)
    _, p = permutation_p_auc(pos, neg, n_perm)
    print(f"  AUC = {a:.3f}   95% CI [{lo:.3f}, {hi:.3f}]   "
          f"permutation p = {p:.4f}")
    if note:
        print(f"  {note}")
    return {"a": a, "lo": lo, "hi": hi, "p": p}


def ladder(d: pd.DataFrame, label: str, n_boot: int, n_perm: int) -> dict:
    """The three pairwise comparisons that form the discrimination ladder."""
    print("\n" + "-" * 78)
    print(f" LADDER -- {label}  (n = {len(d)})")
    print("-" * 78)

    def vals(mask):
        return d.loc[mask, "ddg"].tolist()

    res = {}
    res["vus_vs_benign"] = compare("VUS vs Benign",
                                   vals(d["cls"] == "VUS"),
                                   vals(d["cls"] == "Benign"),
                                   n_boot, n_perm)
    res["plp_vs_vus"] = compare("P/LP vs VUS",
                                vals(d["cls"] == "P/LP"),
                                vals(d["cls"] == "VUS"),
                                n_boot, n_perm)
    res["plp_vs_benign"] = compare("P/LP vs Benign",
                                   vals(d["cls"] == "P/LP"),
                                   vals(d["cls"] == "Benign"),
                                   n_boot, n_perm)

    xs = [res[k]["a"] for k in ("vus_vs_benign", "plp_vs_vus", "plp_vs_benign")
          if res.get(k)]
    if len(xs) == 3:
        mono = xs[0] < xs[1] < xs[2]
        print(f"\n  ladder monotone (0.695 < 0.840 < 0.957 shape): {mono}")
        res["monotone"] = mono
    return res


# --------------------------------------------------------------------------- #
# Term profiles and the backbone-special hypothesis
# --------------------------------------------------------------------------- #

def term_profiles(rows: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Mean delta per energy term for every variant."""
    deltas = {}
    for _, r in rows.iterrows():
        d = {}
        for t in TERMS:
            wt_c, mu_c = f"{t}_wt", f"{t}_mut"
            if wt_c in rows.columns and mu_c in rows.columns:
                try:
                    d[t] = float(r[mu_c]) - float(r[wt_c])
                except (TypeError, ValueError):
                    d[t] = None
        deltas.setdefault(r["variant"], []).append(d)

    prof = {}
    for v, ds in deltas.items():
        acc = {}
        for t in TERMS:
            vals = [x[t] for x in ds if x.get(t) is not None]
            if vals:
                acc[t] = sum(vals) / len(vals)
        prof[v] = acc
    return prof


def group_mean(prof: dict, members) -> dict:
    out = {}
    for t in TERMS:
        vals = [prof[v][t] for v in members if t in prof[v]]
        if vals:
            out[t] = sum(vals) / len(vals)
    return out


def signature(profile: dict) -> dict:
    """Share of the positive energy contributions coming from backbone vs physics."""
    back = sum(max(profile.get(t, 0.0), 0.0) for t in BACKBONE_TERMS)
    phys = sum(max(profile.get(t, 0.0), 0.0) for t in PHYSICAL_TERMS)
    tot = back + phys
    if tot <= 0:
        return {"backbone_share": float("nan"), "physical_share": float("nan")}
    return {"backbone_share": back / tot, "physical_share": phys / tot,
            "backbone_sum": back, "physical_sum": phys}


def report_backbone(prof: dict, meta: pd.DataFrame) -> dict:
    print("\n" + "=" * 78)
    print(" BACKBONE-SPECIAL RESIDUES  (Gly->X and X->P)")
    print("=" * 78)

    gly = [v for v in prof if v in meta.index and meta.loc[v, "wt"] == "G"]
    pro = [v for v in prof if v in meta.index and meta.loc[v, "mut"] == "P"
           and meta.loc[v, "wt"] != "G"]
    other = [v for v in prof if v in meta.index
             and meta.loc[v, "wt"] != "G" and meta.loc[v, "mut"] != "P"]

    groups = {"Gly->X": gly, "X->P": pro, "other": other}
    means = {k: group_mean(prof, v) for k, v in groups.items()}

    print(f"  group sizes: " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()))

    print(f"\n  mean delta per term (REU; positive = mutant penalised):")
    hdr = "".join(f"{k:>12}" for k in groups)
    print(f"    {'term':<14}{hdr}")
    for t in TERMS:
        line = f"    {t:<14}"
        for k in groups:
            val = means[k].get(t)
            line += f"{val:>12.2f}" if val is not None else f"{'-':>12}"
        print(line)

    print(f"\n  mechanism signature (share of positive contributions):")
    sigs = {}
    for k in groups:
        s = signature(means[k])
        sigs[k] = s
        if s["backbone_share"] == s["backbone_share"]:      # not NaN
            print(f"    {k:<10} backbone {s['backbone_share']:5.1%}   "
                  f"physical {s['physical_share']:5.1%}")

    ref = prof.get("L54R")
    if ref:
        s = signature(ref)
        print(f"    {'L54R':<10} backbone {s['backbone_share']:5.1%}   "
              f"physical {s['physical_share']:5.1%}   (known-real X->R reference)")

    print("\n  VERDICT")
    gb, pb, ob = (sigs["Gly->X"]["backbone_share"],
                  sigs["X->P"]["backbone_share"],
                  sigs["other"]["backbone_share"])
    lb = signature(ref)["backbone_share"] if ref else float("nan")
    shared = (gb == gb and pb == pb and gb > ob + 0.10 and pb > ob + 0.10)
    if shared:
        print(f"    Both backbone-special classes are backbone-dominated "
              f"(Gly {gb:.0%}, Pro {pb:.0%}) relative to the rest ({ob:.0%}).")
        print("    -> the rigid scaffold IS the limiting factor for these two")
        print("       classes. Treat their ddG as upper bounds, not free energies.")
    else:
        print(f"    The two classes do NOT share a signature "
              f"(Gly {gb:.0%}, Pro {pb:.0%}, other {ob:.0%}).")
        print("    -> the rigid-backbone explanation is not supported as stated;")
        print("       inspect each class separately before flagging anything.")
    if lb == lb:
        print(f"    Reference check: L54R is {lb:.0%} backbone / "
              f"{1 - lb:.0%} physical -- if either class sits far from this, its")
        print("    penalty is arriving through a different route than a real")
        print("    buried-charge mutation.")

    return {"n_gly": len(gly), "n_pro": len(pro), "n_other": len(other),
            "means": means, "signatures": sigs, "shared_signature": bool(shared)}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    ap.add_argument("--rows", default=str(DEFAULT_ROWS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--json", default=str(OUT / "a01_results.json"))
    args = ap.parse_args()

    spath, rpath = Path(args.summary), Path(args.rows)
    for p in (spath, rpath):
        if not p.exists():
            print(f"missing input: {p}", file=sys.stderr)
            return 2

    d = pd.read_csv(spath)
    rows = pd.read_csv(rpath)
    d["cls"] = d["clinvar_sig"].map(classify)
    d["ddg"] = pd.to_numeric(d["ddg_rosetta"], errors="coerce")
    d["fa_rep"] = pd.to_numeric(d.get("mean_d_fa_rep"), errors="coerce")
    d["in_lit"] = d["variant"].isin(LITERATURE)
    d["ub"] = d["upper_bound"].astype(str).str.lower() == "true"
    # backbone-special: glycine backbone lost, OR proline backbone introduced
    d["bb_special"] = (d["wt"] == "G") | (d["mut"] == "P")

    print(f"loaded {len(d)} variants ({len(rows)} rows) from {spath.name}")

    fail = d[(d["ddg"] > NUMERIC_FAILURE_DDG) | (d["fa_rep"] > NUMERIC_FAILURE_FA_REP)]
    if len(fail):
        print(f"\n=== excluded as failed minimisations ===")
        for _, r in fail.iterrows():
            print(f"  {r['variant']:<10} ddg={r['ddg']:+12.2f}  "
                  f"d_fa_rep={r['fa_rep']:+.2f}")
    d = d.drop(fail.index)
    rows = rows[~rows["variant"].isin(fail["variant"])]

    print("\n=== class counts ===")
    for cls, n in d["cls"].value_counts().items():
        print(f"  {cls:<12} {n:>4}")

    print("\n=== ddG_rosetta by clinical class (REU; >0 = destabilising) ===")
    for cls in ("P/LP", "Conflicting", "VUS", "Benign", "Unknown"):
        print(describe(cls, d.loc[d["cls"] == cls, "ddg"]))

    print("\n=== upper bounds per class ===")
    for cls in d["cls"].unique():
        sub = d[d["cls"] == cls]
        print(f"  {cls:<12} {int(sub['ub'].sum()):>3} / {len(sub):<4} "
              f"({100.0 * int(sub['ub'].sum()) / max(len(sub), 1):.0f}%)")

    res = {}

    # ---- ladder, all variants ---------------------------------------------- #
    print("\n" + "=" * 78)
    print(" 1. DISCRIMINATION LADDER")
    print("=" * 78)
    res["ladder_all"] = ladder(d, "all variants", args.n_boot, args.n_perm)

    # ---- backbone-special --------------------------------------------------- #
    prof = term_profiles(rows, d)
    meta = d.set_index("variant")
    res["backbone"] = report_backbone(prof, meta)

    # ---- ladder without backbone-special ------------------------------------ #
    dnb = d[~d["bb_special"]]
    print(f"\n  backbone-special removed: {len(d) - len(dnb)} variants "
          f"({len(dnb)} remain)")
    res["ladder_no_bb"] = ladder(dnb, "backbone-special removed",
                                 args.n_boot, args.n_perm)

    # ---- ordinal trend ------------------------------------------------------ #
    print("\n" + "=" * 78)
    print(" 2. ORDINAL TREND  (Benign < VUS < P/LP; Conflicting excluded)")
    print("=" * 78)
    for tag, sub in (("all", d), ("no backbone-special", dnb)):
        tr = sub[sub["cls"].isin(ORDINAL)].copy()
        tr["rank"] = tr["cls"].map(ORDINAL)
        rho, p = permutation_p_spearman(tr["ddg"].tolist(), tr["rank"].tolist(),
                                        args.n_perm)
        shift = (tr.loc[tr["cls"] == "P/LP", "ddg"].median()
                 - tr.loc[tr["cls"] == "Benign", "ddg"].median())
        print(f"  [{tag}]  n={len(tr)}  rho={rho:.3f}  p={p:.4f}  "
              f"median shift Benign->P/LP = {shift:+.2f} REU")
        res[f"trend_{tag.replace(' ', '_').replace('-', '_')}"] = {
            "rho": rho, "p": p, "n": len(tr), "median_shift": float(shift)}

    # ---- dump --------------------------------------------------------------- #
    outp = Path(args.json)
    outp.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nwritten: {outp.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
