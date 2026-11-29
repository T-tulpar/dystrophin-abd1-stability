#!/usr/bin/env python3
"""
f02_postprocess.py — FoldX raw table -> project schema (v12 §7.2)

INPUT   out/foldx/ddg_foldx_raw.csv   (f01_run.py; ddg = mean over runs)
OUTPUT  out/foldx/ddg_foldx.csv       exactly the 10 contract columns
        out/foldx/foldx_qc.csv        per-variant QC (sd, check, first run, time)
        out/foldx/f02_qc.json

SCHEMA (task contract — do not extend it here)
  pdb_resnum, uniprot_pos, wt, alt, ddg, ddg_stability, ddg_foldx_raw,
  sd, n_runs, backbone_special

SIGN
  FoldX's total energy difference is already E_mut - E_WT, i.e. positive =
  destabilising, which IS this project's convention (v12 §7.2). So
  ddg_foldx_raw == ddg and ddg_stability == -ddg; the raw column exists only for
  schema uniformity with the ThermoMPNN/ESM tables. The sign is nevertheless
  re-verified on the seven literature variants, never assumed.

QC THAT MUST BE LOOKED AT, NOT SKIPPED
  * check_mean ~ 0 for every row (Raw_ recomputation vs Average_ mean)
  * n_runs_observed == n_runs
  * the count of variants with sd ~ 0 ("SD = 0" is a red flag, v12 §11.11)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

OFFSET = -2
SKIP_POSITIONS = {188}
TRUNCATED_UNIPROT = {14, 35, 38, 68, 88, 90, 105, 125, 126, 127,
                     131, 132, 133, 138, 139, 149, 241, 242}
EXCLUDE_VARIANTS = {"G47W", "S162R"}
PANEL = ["K18N", "L54R", "D165V", "A168D", "A171P", "L172H", "Y231N"]
SCHEMA = ["pdb_resnum", "uniprot_pos", "wt", "alt", "ddg", "ddg_stability",
          "ddg_foldx_raw", "sd", "n_runs", "backbone_special"]
SD_ZERO_TOL = 1e-6


def find_repo_root(start: Path) -> Path:
    env = os.environ.get("ABD1_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for cand in [start, *start.parents]:
        if (cand / "scripts").is_dir() and (cand / "structures").is_dir():
            return cand
    raise SystemExit(f"FATAL: could not locate the project root from {start}")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="FoldX raw -> project schema")
    ap.add_argument("--raw", default="out/foldx/ddg_foldx_raw.csv")
    ap.add_argument("--outdir", default="out/foldx")
    args = ap.parse_args()

    root = find_repo_root(Path(__file__).resolve())
    raw_path = Path(args.raw) if Path(args.raw).is_absolute() else root / args.raw
    outdir = root / args.outdir
    if not raw_path.exists():
        raise SystemExit(f"FATAL: {raw_path} missing — run f01_run.py first")

    rows = read_csv(raw_path)
    print(f"  read {len(rows)} rows from {raw_path.relative_to(root)}")
    if len(rows) != 251:
        print(f"  ! WARNING: {len(rows)} rows, v12 §7.4 expects 251. "
              f"Continuing, but do not quote downstream numbers.", file=sys.stderr)

    out, qc = [], []
    seen, problems = set(), []

    for r in rows:
        v = (r.get("variant") or "").strip()
        wt, alt = (r.get("wt") or "").strip(), (r.get("alt") or "").strip()
        pos = fnum(r.get("uniprot_pos"))
        ddg = fnum(r.get("ddg"))
        sd = fnum(r.get("sd"))
        if not v or pos is None or ddg is None:
            problems.append(f"unparsable row: {r}")
            continue
        pos = int(pos)

        if v in EXCLUDE_VARIANTS:
            problems.append(f"{v}: in EXCLUDE_VARIANTS but present in the run")
            continue
        if pos in TRUNCATED_UNIPROT or pos in SKIP_POSITIONS:
            problems.append(f"{v}: position {pos} must never be scored")
            continue
        if v in seen:
            problems.append(f"{v}: duplicate row")
            continue
        seen.add(v)

        out.append({
            "pdb_resnum": pos - OFFSET,
            "uniprot_pos": pos,
            "wt": wt,
            "alt": alt,
            "ddg": round(ddg, 4),
            "ddg_stability": round(-ddg, 4),
            "ddg_foldx_raw": round(ddg, 4),
            "sd": "" if sd is None else round(sd, 4),
            "n_runs": r.get("n_runs", ""),
            "backbone_special": "Y" if (wt == "G" or alt == "P") else "",
        })
        qc.append({
            "variant": v,
            "uniprot_pos": pos,
            "ddg": round(ddg, 4),
            "sd": "" if sd is None else round(sd, 4),
            "ddg_first_run": r.get("ddg_first_run", ""),
            "check_mean": r.get("check_mean", ""),
            "sd_from_raw": r.get("sd_from_raw", ""),
            "n_runs_observed": r.get("n_runs_observed", ""),
            "elapsed_s": r.get("elapsed_s", ""),
            "sd_is_zero": "Y" if (sd is not None and abs(sd) < SD_ZERO_TOL) else "",
        })

    out.sort(key=lambda x: (x["uniprot_pos"], x["alt"]))
    qc.sort(key=lambda x: x["variant"])

    bad_check = [q["variant"] for q in qc
                 if q["check_mean"] not in ("", None)
                 and abs(float(q["check_mean"])) > 1e-3]
    bad_n = [q["variant"] for q in qc
             if q["n_runs_observed"] not in ("", None)
             and int(float(q["n_runs_observed"])) != 5]
    sd_zero = [q["variant"] for q in qc if q["sd_is_zero"] == "Y"]
    sds = [float(q["sd"]) for q in qc if q["sd"] not in ("", None)]
    times = [float(q["elapsed_s"]) for q in qc if q["elapsed_s"] not in ("", None)]

    print("\n  --- QC ---")
    print(f"  rows written              : {len(out)}")
    print(f"  unique variants           : {len(seen)}")
    print(f"  backbone-special (Gly/X->P): "
          f"{sum(1 for r in out if r['backbone_special'] == 'Y')}")
    print(f"  check_mean > 1e-3         : {len(bad_check)} {bad_check[:5]}")
    print(f"  n_runs_observed != 5      : {len(bad_n)} {bad_n[:5]}")
    print(f"  sd ~ 0 (< {SD_ZERO_TOL:g})         : {len(sd_zero)} "
          f"({100*len(sd_zero)/max(1,len(qc)):.1f} %) {sd_zero[:8]}")
    if sds:
        s = sorted(sds)
        print(f"  sd median / max           : {s[len(s)//2]:.4f} / {s[-1]:.4f}")
    if times:
        print(f"  measured total            : {sum(times):.0f} s over "
              f"{len(times)} variants ({sum(times)/len(times):.1f} s/variant)")

    # ---- sign re-check on the seven (read from qc, which carries 'variant') --
    by_var = {q["variant"]: q for q in qc}
    print("\n  --- sign check on the seven literature variants ---")
    panel_ok, missing = 0, []
    for v in PANEL:
        if v not in by_var:
            missing.append(v)
            print(f"    {v:<6} MISSING")
            continue
        d = by_var[v]["ddg"]
        if d > 0:
            panel_ok += 1
        print(f"    {v:<6} ddg={d:>9}  sd={by_var[v]['sd']:>8}  "
              f"{'destabilising' if d > 0 else 'STABILISING'}")
    print(f"  -> {panel_ok}/7 positive")
    if panel_ok != 7:
        print("  ! the sign convention does NOT hold on the full set — stop and "
              "investigate before writing any ddg column into a comparison.",
              file=sys.stderr)
    if missing:
        problems.append(f"panel variants missing: {missing}")

    write_csv(outdir / "ddg_foldx.csv", out, SCHEMA)
    print(f"\n-> {outdir / 'ddg_foldx.csv'} ({len(out)} rows, {len(SCHEMA)} columns)")
    write_csv(outdir / "foldx_qc.csv", qc)
    print(f"-> {outdir / 'foldx_qc.csv'} ({len(qc)} rows)")

    meta = {"raw_input": str(raw_path), "n_rows": len(out), "schema": SCHEMA,
            "offset": OFFSET, "excluded": sorted(EXCLUDE_VARIANTS),
            "sign": "ddg = Average_ mean total energy, positive = destabilising; "
                    "ddg_foldx_raw == ddg because FoldX already uses this "
                    "convention (v12 §7.2)",
            "qc": {"bad_check": bad_check, "bad_n_runs": bad_n,
                   "sd_zero": sd_zero,
                   "sd_zero_pct": round(100 * len(sd_zero) / max(1, len(qc)), 1),
                   "panel_positive": panel_ok},
            "problems": problems}
    (outdir / "f02_qc.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"-> {outdir / 'f02_qc.json'}")
    if problems:
        print(f"\n  {len(problems)} problem(s) recorded in f02_qc.json", file=sys.stderr)


if __name__ == "__main__":
    main()
