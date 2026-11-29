#!/usr/bin/env python3
"""
f03_compare.py — FoldX against Rosetta / ThermoMPNN / ESM-2 (v12 §7.5)

ANSWERS THREE QUESTIONS
  1. Spearman matrix on n = 251 (the 4 x 4 table v12 §7.5.3 only has 3 x 3).
  2. Class profile and AUC ladder with FoldX as a fourth column.
  3. THE POINT OF THE WHOLE ARM — the Gly/Pro percentile. v12 §7.5.6 reports a
     clean monotonic ordering among the upper-bound subset:
         Rosetta 0.929 > ThermoMPNN 0.836 > ESM-2 0.798   (control 0.453-0.470)
     That ordering currently rests on ONE physics method. FoldX is a second,
     different all-atom force field. If FoldX lands near 0.93 the ordering
     survives a change of FORCE FIELD, not merely of method family. If it lands
     near 0.80, the inference is a single-point observation and §7.5.6 must say so.

DEFINITIONS (stated because they change the third decimal)
  * Percentile rank within the 251 clinical variants, centred at 0.5:
        pct = (average_rank - 0.5) / n
    v12 does not state its exact definition, so compare the ORDERING and the
    gaps, not the third decimal against the note.
  * AUC by the rank (Mann-Whitney) identity — no scipy (v12 §11.22).
  * Bootstrap: 2000 resamples within each class, fixed seed.
  * Permutation p: 1000 label shuffles; a zero count is reported as p < 0.002
    (v12 §7.2), never as p = 0.001.

INPUTS
  out/foldx/ddg_foldx.csv                    (f02)
  out/rosetta/ddg_clin277_v3_summary.csv     ddg_rosetta + upper_bound flag
  out/thermompnn/ddg_saturation.csv          4,389 rows, filtered to the 251
  out/esm/ddg_esm.csv                        4,389 rows, filtered to the 251
  out/variant_annotations.csv                class labels

OUTPUTS
  out/foldx/f03_compare.json
  out/foldx/glypro_percentiles.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

OFFSET = -2
SKIP_POSITIONS = {188}
TRUNCATED_UNIPROT = {14, 35, 38, 68, 88, 90, 105, 125, 126, 127,
                     131, 132, 133, 138, 139, 149, 241, 242}
EXCLUDE_VARIANTS = {"G47W", "S162R"}
N_BOOT = 2000
N_PERM = 1000


def find_repo_root(start: Path) -> Path:
    env = os.environ.get("ABD1_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for cand in [start, *start.parents]:
        if (cand / "scripts").is_dir() and (cand / "structures").is_dir():
            return cand
    raise SystemExit(f"FATAL: could not locate the project root from {start}")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def class_of(sig: str) -> str:
    s = (sig or "").strip().lower()
    if "conflicting" in s:
        return "Conflicting"
    if "pathogenic" in s and "benign" not in s:
        return "P/LP"
    if "benign" in s:
        return "Benign"
    if "uncertain" in s or "vus" in s:
        return "VUS"
    return "Unknown"


# ---------------------------------------------------------------- stats
def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = ranks(a), ranks(b)
    n = len(ra)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da and db else float("nan")


def auc(pos: list[float], neg: list[float]) -> float:
    """Rank identity for the Mann-Whitney AUC."""
    if not pos or not neg:
        return float("nan")
    allv = pos + neg
    r = ranks(allv)
    r_pos = sum(r[:len(pos)])
    n1, n0 = len(pos), len(neg)
    return (r_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def bootstrap_auc(pos, neg, n_boot=N_BOOT, seed=20261129):
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        p = [pos[rng.randrange(len(pos))] for _ in range(len(pos))]
        q = [neg[rng.randrange(len(neg))] for _ in range(len(neg))]
        vals.append(auc(p, q))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def perm_p(pos, neg, n_perm=N_PERM, seed=20261129):
    rng = random.Random(seed)
    obs = auc(pos, neg)
    allv, n1 = pos + neg, len(pos)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(allv)
        if abs(auc(allv[:n1], allv[n1:]) - 0.5) >= abs(obs - 0.5):
            hits += 1
    return (0.0, "p < 0.002") if hits == 0 else (hits / (n_perm + 1),
                                                 f"p = {hits/(n_perm+1):.3f}")


def percentiles(values: dict[str, float]) -> dict[str, float]:
    keys = list(values)
    r = ranks([values[k] for k in keys])
    n = len(keys)
    return {k: (ri - 0.5) / n for k, ri in zip(keys, r)}


# ---------------------------------------------------------------- loading
def load_tool(path: Path, name: str):
    """-> {variant: ddg}. Tolerates the column-name differences between arms."""
    if not path.exists():
        print(f"  ! {name}: {path} missing -> skipped", file=sys.stderr)
        return {}
    out = {}
    for r in read_csv(path):
        wt = (r.get("wt") or "").strip()
        alt = (r.get("alt") or r.get("mut") or "").strip()
        try:
            pos = int(r["uniprot_pos"])
        except (KeyError, ValueError):
            continue
        raw = r.get("ddg") or r.get("ddg_rosetta")
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        out[f"{wt}{pos}{alt}"] = val
    print(f"  {name:<11} {len(out)} rows")
    return out


def load_upper_bound(path: Path) -> dict[str, bool]:
    if not path.exists():
        return {}
    ub = {}
    for r in read_csv(path):
        v = (r.get("variant") or "").strip()
        flag = (r.get("upper_bound") or "").strip().lower()
        ub[v] = flag in ("true", "1", "y", "yes")
    return ub


def main() -> None:
    ap = argparse.ArgumentParser(description="FoldX vs the other three methods")
    ap.add_argument("--foldx", default="out/foldx/ddg_foldx.csv")
    ap.add_argument("--rosetta", default="out/rosetta/ddg_clin277_v3_summary.csv")
    ap.add_argument("--thermompnn", default="out/thermompnn/ddg_saturation.csv")
    ap.add_argument("--esm", default="out/esm/ddg_esm.csv")
    ap.add_argument("--annotations", default="out/variant_annotations.csv")
    ap.add_argument("--outdir", default="out/foldx")
    args = ap.parse_args()

    root = find_repo_root(Path(__file__).resolve())
    outdir = root / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    def p(s):
        q = Path(s)
        return q if q.is_absolute() else root / q

    # ---- clinical set: 251, with class labels -------------------------------
    cls, kept = {}, set()
    for a in read_csv(p(args.annotations)):
        wt = (a.get("wt") or "").strip()
        alt = (a.get("alt") or "").strip()
        try:
            pos = int(a["uniprot_pos"])
        except (KeyError, ValueError):
            continue
        v = f"{wt}{pos}{alt}"
        if v in EXCLUDE_VARIANTS or pos in TRUNCATED_UNIPROT or pos in SKIP_POSITIONS:
            continue
        kept.add(v)
        cls[v] = class_of(a.get("clinvar_sig", ""))
    print(f"  clinical set: {len(kept)} variants")

    tools = {
        "FoldX": load_tool(p(args.foldx), "FoldX"),
        "Rosetta": load_tool(p(args.rosetta), "Rosetta"),
        "ThermoMPNN": load_tool(p(args.thermompnn), "ThermoMPNN"),
        "ESM2": load_tool(p(args.esm), "ESM2"),
    }
    ub = load_upper_bound(p(args.rosetta))

    # restrict every tool to the clinical set
    data = {t: {v: d[v] for v in kept if v in d} for t, d in tools.items()}
    for t, d in data.items():
        if len(d) < len(kept):
            print(f"  ! {t}: {len(d)}/{len(kept)} clinical variants scored",
                  file=sys.stderr)
    common = [v for v in sorted(kept)
              if all(v in data[t] for t in data) and data["FoldX"]]
    print(f"  common set for the matrix: {len(common)} variants")

    # ---- 1. Spearman matrix ------------------------------------------------
    names = [t for t in data if data[t]]
    print("\n=== Spearman (n = %d) ===" % len(common))
    header = f"{'':<12}" + "".join(f"{t:>12}" for t in names)
    print(header)
    mat = {}
    for a in names:
        row = f"{a:<12}"
        for b in names:
            if a == b:
                row += f"{'—':>12}"
                mat[f"{a}|{b}"] = None
            else:
                rho = spearman([data[a][v] for v in common],
                               [data[b][v] for v in common])
                mat[f"{a}|{b}"] = round(rho, 4)
                row += f"{rho:>12.3f}"
        print(row)

    # ---- 2. class profile --------------------------------------------------
    pct = {t: percentiles(data[t]) for t in names}
    classes = ["Benign", "Conflicting", "VUS", "P/LP", "Unknown"]
    print("\n=== median percentile rank within the clinical set (0.5 = average) ===")
    print(f"{'class':<12}{'n':>5}" + "".join(f"{t:>12}" for t in names))
    profile = {}
    for c in classes:
        vs = [v for v in common if cls.get(v) == c]
        if not vs:
            continue
        row = f"{c:<12}{len(vs):>5}"
        profile[c] = {"n": len(vs)}
        for t in names:
            vals = sorted(pct[t][v] for v in vs)
            med = vals[len(vals) // 2]
            profile[c][t] = round(med, 3)
            row += f"{med:>12.3f}"
        print(row)

    # ---- 3. AUC ladder -----------------------------------------------------
    print("\n=== AUC ladder (FoldX in bold position; bootstrap 2000, perm 1000) ===")
    contrasts = [
        ("VUS vs Benign", "VUS", "Benign", False),
        ("P/LP vs VUS", "P/LP", "VUS", False),
        ("P/LP vs VUS, panel removed", "P/LP", "VUS", True),
        ("P/LP vs Benign", "P/LP", "Benign", False),
    ]
    ladder = {}
    for label, c1, c0, drop_panel in contrasts:
        pos_v = [v for v in common if cls.get(v) == c1]
        neg_v = [v for v in common if cls.get(v) == c0]
        if drop_panel:
            panel = {"K18N", "L54R", "Y231N"}
            pos_v = [v for v in pos_v if v not in panel]
        if not pos_v or not neg_v:
            continue
        row = f"{label:<30}n={len(pos_v):>2}v{len(neg_v):<3}"
        ladder[label] = {"n_pos": len(pos_v), "n_neg": len(neg_v)}
        for t in names:
            a = [data[t][v] for v in pos_v]
            b = [data[t][v] for v in neg_v]
            point = auc(a, b)
            lo, hi = bootstrap_auc(a, b)
            _, ptxt = perm_p(a, b)
            ladder[label][t] = {"auc": round(point, 3),
                                "ci": [round(lo, 3), round(hi, 3)],
                                "p": ptxt}
            row += f"  {t}={point:.3f}"
        print(row)
        for t in names:
            d = ladder[label][t]
            print(f"      {t:<11} {d['auc']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}] {d['p']}")

    # ---- 4. THE POINT: Gly/Pro percentile ----------------------------------
    bs = {v: (v[0] == "G" or v[-1] == "P") for v in common}
    subsets = {
        "backbone_special": [v for v in common if bs[v]],
        "intersect_upper_bound": [v for v in common if bs[v] and ub.get(v)],
        "upper_bound_all": [v for v in common if ub.get(v)],
        "other": [v for v in common if not bs[v]],
    }
    print("\n=== Gly/Pro percentile (v12 §7.5.6) ===")
    print(f"{'subset':<24}{'n':>5}" + "".join(f"{t:>12}" for t in names))
    gp_rows, gp = [], {}
    for sname, vs in subsets.items():
        if not vs:
            continue
        row = f"{sname:<24}{len(vs):>5}"
        gp[sname] = {"n": len(vs)}
        for t in names:
            m = sum(pct[t][v] for v in vs) / len(vs)
            gp[sname][t] = round(m, 3)
            row += f"{m:>12.3f}"
        print(row)
        gp_rows.append({"subset": sname, "n": len(vs),
                        **{t: round(gp[sname][t], 3) for t in names}})
    if "intersect_upper_bound" in gp:
        g = gp["intersect_upper_bound"]
        print(f"\n  upper-bound subset: Rosetta {g.get('Rosetta')} | "
              f"ThermoMPNN {g.get('ThermoMPNN')} | ESM2 {g.get('ESM2')} | "
              f"**FoldX {g.get('FoldX')}**")
        print("  v12 §7.5.6 reference: 0.929 / 0.836 / 0.798, control 0.453-0.470")
        fx = g.get("FoldX")
        if fx is not None:
            if fx >= 0.90:
                print("  -> FoldX sits with Rosetta: the ordering survives a change "
                      "of FORCE FIELD, not only of method family.")
            elif fx >= 0.78:
                print("  -> FoldX sits with the structure-ML methods: the 'physics > "
                      "GNN' step is NOT reproduced by a second physics engine. "
                      "§7.5.6 must be rewritten.")
            else:
                print("  -> FoldX attenuates most: the method ordering breaks and "
                      "§7.5.6 must be rewritten.")

    write_csv(outdir / "glypro_percentiles.csv", gp_rows)
    print(f"\n-> {outdir / 'glypro_percentiles.csv'}")

    payload = {"n_common": len(common), "tools": names, "spearman": mat,
               "class_profile": profile, "auc_ladder": ladder,
               "glypro": gp, "percentile_definition":
               "(average_rank - 0.5)/n within the 251 clinical variants",
               "note": "v12 does not state its percentile definition, so compare "
                       "the ordering and gaps, not the third decimal."}
    (outdir / "f03_compare.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"-> {outdir / 'f03_compare.json'}")


if __name__ == "__main__":
    main()
