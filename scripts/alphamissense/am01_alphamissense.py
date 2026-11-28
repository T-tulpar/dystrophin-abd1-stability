#!/usr/bin/env python3
"""
am01_alphamissense.py — cross-check our stability predictions against AlphaMissense.

THE QUESTION
  AlphaMissense predicts pathogenicity, we predict stability. On the 191 VUS
  neither has a ClinVar label to lean on, so agreement there is evidence and not
  circularity. On P/LP vs Benign both models have seen ClinVar, so that comparison
  is contaminated and is reported only for completeness.

  Note the asymmetry: AlphaMissense predicts pathogenicity, not stability. A
  variant can be pathogenic without being destabilizing. Agreement supports H1;
  disagreement does NOT refute it — it may just be a different mechanism.

TWO FILE QUIRKS HANDLED HERE
  1. The Zenodo file opens with copyright lines, and a naive awk filter drops the
     header. The header is located by content; if it is absent, the columns are
     read positionally.
  2. The published documentation names the classes 'likely_benign' and
     'likely_pathogenic', but the file actually contains 'benign' and
     'pathogenic'. Both spellings are normalised.

Reads
  data/alphamissense/dmd_alphamissense.tsv
  out/esm/e02_merged.csv
  out/thermompnn/ddg_saturation.csv
  out/esm/ddg_esm.csv
Writes
  out/alphamissense/am01_merged.csv
  out/alphamissense/am01_report.txt
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20240517)
N_PERM = 10000
UNIPROT = "P11532"
VARIANT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")
AM_ORDER = ["benign", "ambiguous", "pathogenic"]
CLASS_MAP = {
    "likely_benign": "benign", "benign": "benign",
    "ambiguous": "ambiguous",
    "likely_pathogenic": "pathogenic", "pathogenic": "pathogenic",
}


def read_am(path: Path) -> pd.DataFrame:
    """Read the AlphaMissense table; header located by content, else positional."""
    header_row = None
    with open(path) as fh:
        for i, line in enumerate(fh):
            if line.startswith("uniprot_id"):
                header_row = i
                break

    if header_row is not None:
        df = pd.read_csv(path, sep="\t", skiprows=header_row)
    else:
        df = pd.read_csv(path, sep="\t", comment="#", header=None,
                         names=["uniprot_id", "protein_variant",
                                "am_pathogenicity", "am_class"])
    df.columns = [str(c).strip() for c in df.columns]
    return df


def spearman(x, y) -> float:
    a = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    b = pd.Series(np.asarray(y, float)).rank(method="average").to_numpy()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman_perm_p(x, y, observed: float, n: int = 1000) -> float:
    hits = sum(spearman(x, RNG.permutation(y)) >= observed for _ in range(n))
    return (hits + 1) / (n + 1)


def kruskal_h(groups: list[np.ndarray]) -> float:
    sizes = [len(g) for g in groups]
    allv = np.concatenate(groups)
    n = len(allv)
    ranks = pd.Series(allv).rank(method="average").to_numpy()
    idx, acc = 0, 0.0
    for k in sizes:
        acc += ranks[idx:idx + k].sum() ** 2 / k
        idx += k
    return float(12.0 / (n * (n + 1)) * acc - 3 * (n + 1))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--am", type=Path,
                    default=Path("data/alphamissense/dmd_alphamissense.tsv"))
    ap.add_argument("--clin", type=Path, default=Path("out/esm/e02_merged.csv"))
    ap.add_argument("--tm", type=Path, default=Path("out/thermompnn/ddg_saturation.csv"))
    ap.add_argument("--esm", type=Path, default=Path("out/esm/ddg_esm.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/alphamissense"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    # ---------------------------------------------------------------- load AM
    am = read_am(args.am)
    say("=" * 74)
    say("ALPHAMISSENSE")
    say("=" * 74)
    say(f"[columns] {list(am.columns)}")
    if "uniprot_id" not in am.columns:
        raise SystemExit(f"unexpected AM columns: {list(am.columns)}")

    am["uniprot_id"] = am["uniprot_id"].astype(str).str.strip()
    am = am[am["uniprot_id"] == UNIPROT].copy()

    parsed = am["protein_variant"].astype(str).str.strip().str.extract(VARIANT_RE)
    parsed.columns = ["wt", "uniprot_pos", "alt"]
    am["wt"] = parsed["wt"]
    am["alt"] = parsed["alt"]
    am["uniprot_pos"] = pd.to_numeric(parsed["uniprot_pos"], errors="coerce")
    am = am.dropna(subset=["uniprot_pos"])
    am["uniprot_pos"] = am["uniprot_pos"].astype(int)

    raw_classes = am["am_class"].astype(str).str.strip().value_counts().to_dict()
    say(f"[raw am_class values in the file] {raw_classes}")
    am["am_class"] = am["am_class"].astype(str).str.strip().map(CLASS_MAP)
    unmapped = int(am["am_class"].isna().sum())
    if unmapped:
        say(f"!! {unmapped} rows with an unrecognised am_class; check CLASS_MAP")
    am = am.dropna(subset=["am_class"])

    say(f"[load] {len(am)} substitutions for {UNIPROT}")
    say(f"       positions {am['uniprot_pos'].min()}-{am['uniprot_pos'].max()}")
    say(f"       am_class: {am['am_class'].value_counts().to_dict()}")

    anchors = {"K18N", "L54R", "D165V", "A168D", "A171P", "L172H", "Y231N"}
    have = set(am["wt"] + am["uniprot_pos"].astype(str) + am["alt"])
    missing = anchors - have
    say(f"[anchors] {7 - len(missing)}/7 literature variants present"
        + (f"  MISSING: {sorted(missing)}" if missing else ""))

    key = ["uniprot_pos", "wt", "alt"]

    # ------------------------------------------------------- clinical variants
    clin = pd.read_csv(args.clin)
    merged = clin.merge(am[key + ["am_pathogenicity", "am_class"]], on=key, how="left")
    n_miss = int(merged["am_pathogenicity"].isna().sum())
    say()
    say(f"[merge] clinical: {len(merged) - n_miss}/{len(merged)} variants have an "
        f"AlphaMissense score")
    if n_miss:
        say("        missing: " + ", ".join(
            merged.loc[merged["am_pathogenicity"].isna(), "variant"].tolist()))

    merged.to_csv(args.out_dir / "am01_merged.csv", index=False)

    # ------------------------------------------------ AM vs clinical labels
    say()
    say("=" * 74)
    say("SANITY CHECK — does AlphaMissense reproduce the ClinVar ordering?")
    say("=" * 74)
    say(f"{'class':<13}{'n':>4}{'median am_pathogenicity':>26}")
    for cls in ["Benign", "Conflicting", "VUS", "P/LP", "Unknown"]:
        sub = merged.loc[merged["cls"] == cls, "am_pathogenicity"].dropna()
        if len(sub):
            say(f"{cls:<13}{len(sub):>4}{sub.median():>26.4f}")

    # --------------------------------------------------- THE VUS analysis
    say()
    say("=" * 74)
    say("PRIMARY — stratification WITHIN the VUS class")
    say("=" * 74)
    vus = merged[(merged["cls"] == "VUS") & merged["am_pathogenicity"].notna()].copy()
    say(f"VUS with an AlphaMissense score: {len(vus)}")
    say()
    say(f"{'am_class':<14}{'n':>5}{'Rosetta med':>14}{'TM med':>10}{'ESM-2 med':>12}")
    groups = {}
    for label in AM_ORDER:
        sub = vus[vus["am_class"] == label]
        groups[label] = sub
        if len(sub):
            say(f"{label:<14}{len(sub):>5}{sub['ddg_ros'].median():>14.3f}"
                f"{sub['ddg_tm'].median():>10.3f}{sub['ddg_esm'].median():>12.3f}")

    say()
    tools = [("Rosetta", "ddg_ros"), ("ThermoMPNN", "ddg_tm"), ("ESM-2", "ddg_esm")]
    if all(len(g) >= 3 for g in groups.values() if len(g)):
        for name, col in tools:
            arrs = [groups[l][col].to_numpy(float) for l in AM_ORDER if len(groups[l])]
            if len(arrs) < 2:
                continue
            obs = kruskal_h(arrs)
            sizes = [len(a) for a in arrs]
            pool = np.concatenate(arrs)
            hits = 0
            for _ in range(N_PERM):
                perm = RNG.permutation(pool)
                idx, split = 0, []
                for k in sizes:
                    split.append(perm[idx:idx + k])
                    idx += k
                if kruskal_h(split) >= obs:
                    hits += 1
            p = (hits + 1) / (N_PERM + 1)
            say(f"Kruskal-Wallis  {name:<11}H = {obs:6.2f}   p = {p:.4f}"
                f"   (n = {', '.join(str(s) for s in sizes)})")
    else:
        say("!! a stratum has fewer than 3 variants; the test is not meaningful")

    # ------------------------------------------------------ top-N overlap
    say()
    say("=" * 74)
    say("TOP-N OVERLAP among the VUS")
    say("=" * 74)
    for n in (10, 20):
        top_tm = set(vus.nlargest(n, "ddg_tm")["variant"])
        top_am = set(vus.nlargest(n, "am_pathogenicity")["variant"])
        say(f"top {n:>2}: {len(top_tm & top_am):>2}/{n} shared"
            f"   (expected by chance ~{n * n / len(vus):.1f})")

    am_lp = vus[vus["am_class"] == "pathogenic"]
    say(f"\nVUS AlphaMissense calls pathogenic: {len(am_lp)}"
        + (f" -> {sorted(am_lp['variant'])}" if len(am_lp) else ""))
    if len(am_lp):
        pct = merged["ddg_tm"].rank(pct=True)
        say(f"  their ThermoMPNN percentiles: "
            f"{sorted(np.round(pct[am_lp.index].to_numpy(), 2).tolist())}")

    # ------------------------------------------------------ global (footnote)
    say()
    say("=" * 74)
    say("FOOTNOTE — global correlation, CONTAMINATED by shared ClinVar training")
    say("=" * 74)
    for name, col in tools:
        sub = merged.dropna(subset=["am_pathogenicity", col])
        rho = spearman(sub["am_pathogenicity"], sub[col])
        p = spearman_perm_p(sub["am_pathogenicity"].to_numpy(float),
                            sub[col].to_numpy(float), rho)
        say(f"  {name:<11} rho = {rho:+.3f}   p = {p:.4f}   n = {len(sub)}")

    # ------------------------------------------------------ full 4,389 space
    say()
    say("=" * 74)
    say("SECONDARY — the full 4,389 missense space")
    say("=" * 74)
    tm = pd.read_csv(args.tm)[key + ["ddg"]].rename(columns={"ddg": "ddg_tm"})
    esm = pd.read_csv(args.esm)[key + ["ddg"]].rename(columns={"ddg": "ddg_esm"})
    full = tm.merge(esm, on=key, how="inner").merge(
        am[key + ["am_pathogenicity", "am_class"]], on=key, how="left")
    n_have = int(full["am_pathogenicity"].notna().sum())
    say(f"{n_have}/{len(full)} cells of the 4,389 space have an AlphaMissense score")
    for name, col in (("ThermoMPNN", "ddg_tm"), ("ESM-2", "ddg_esm")):
        sub = full.dropna(subset=["am_pathogenicity", col])
        say(f"  {name:<11} rho = {spearman(sub['am_pathogenicity'], sub[col]):+.3f}"
            f"   n = {len(sub)}")
    say("  (most of this space is not a real variant; the correlation is a")
    say("   property of the two scoring functions, not of disease)")

    (args.out_dir / "am01_report.txt").write_text("\n".join(report) + "\n")
    say()
    say(f"[out] {args.out_dir / 'am01_report.txt'}")
    say(f"[out] {args.out_dir / 'am01_merged.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
