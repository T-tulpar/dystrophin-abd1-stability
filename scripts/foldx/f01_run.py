#!/usr/bin/env python3
"""
f01_run.py — FoldX BuildModel driver (D8)

VERIFIED ON THIS MACHINE — FoldX 5.1, binary foldx_20261231
(sha256 in out/foldx/install_manifest.txt; licence expires 2026-12-31)

CLI FACTS (measured)
  * no rotabase.txt is needed; parameters are embedded in the binary
  * --pdb takes a BARE FILENAME; cwd must be the PDB's directory
  * --mutant-file works although `foldx --help` never lists it
  * --fixSideChains defaults to true (side chains completed at read time)
  * --water defaults to -IGNORE
  * naming: Dif_<output-file>_<pdb-stem>.fxout, Average_…, Raw_…, PdbList_…
  * numberOfRuns=5 really runs 5 times: Raw_ holds input_1_0..4 AND WT_input_1_0..4
  * FoldX is SINGLE-THREADED. Parallelism means separate processes with
    --shard i/N and a distinct --outdir per shard.

THE BUG THIS FILE FIXES
  Dif_ is NOT the mean over runs; it is the FIRST run's difference.
  Measured on L54R: per-run 7.8512/6.6651/5.5558/7.3507/3.8844, mean 6.2614.
  Dif_ reported 7.85116 (= run 0); Average_ gave SD 1.41597 (= population SD).
  => ddG and SD come from Average_ (columns 2 and 3); Dif_ is kept as
     ddg_first_run; Raw_ is the independent recomputation (check_mean ≈ 0).
  FoldX's SD is the POPULATION SD (÷n), not the sample SD.

OUTPUTS (out/foldx/)
  work/<variant>/     input.pdb, individual_list.txt, fxout files, mutant+WT PDBs
  ddg_foldx_raw.csv   one row per variant: ddg (mean), sd, check, timings
  f01_meta.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

OFFSET = -2
SKIP_POSITIONS = {188}
TRUNCATED_UNIPROT = {14, 35, 38, 68, 88, 90, 105, 125, 126, 127,
                     131, 132, 133, 138, 139, 149, 241, 242}
EXCLUDE_VARIANTS = {"G47W", "S162R"}
RES1to3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
    "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
    "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
    "Y": "TYR", "V": "VAL",
}


def find_repo_root(start: Path) -> Path:
    env = os.environ.get("ABD1_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for cand in [start, *start.parents]:
        if (cand / "scripts").is_dir() and (cand / "structures").is_dir():
            return cand
    raise SystemExit(f"FATAL: could not locate the project root from {start}")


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


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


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


def data_rows(path: Path):
    if not path.exists():
        return
    seen = False
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if not seen:
            if parts[0] == "Pdb":
                seen = True
            continue
        if parts[0].startswith("---"):
            continue
        yield parts


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def pop_sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def parse_run(dif: Path, avg: Path, raw: Path):
    out = {"ddg": "", "sd": "", "ddg_first_run": "", "check_mean": "",
           "sd_from_raw": "", "n_runs_observed": "", "energy_mut_mean": "",
           "energy_wt_mean": ""}
    for parts in data_rows(avg):
        if len(parts) >= 3:
            out["sd"] = parts[1]
            out["ddg"] = parts[2]
        break
    for parts in data_rows(dif):
        out["ddg_first_run"] = parts[1]
        break
    mut, wt = {}, {}
    for parts in data_rows(raw):
        name = parts[0]
        key = name.rsplit("_", 1)[-1].replace(".pdb", "")
        try:
            val = float(parts[1])
        except (IndexError, ValueError):
            continue
        (wt if name.startswith("WT_") else mut)[key] = val
    keys = sorted(set(mut) & set(wt))
    if keys:
        diffs = [mut[k] - wt[k] for k in keys]
        out["n_runs_observed"] = len(diffs)
        out["energy_mut_mean"] = round(mean([mut[k] for k in keys]), 4)
        out["energy_wt_mean"] = round(mean([wt[k] for k in keys]), 4)
        out["sd_from_raw"] = round(pop_sd(diffs), 4)
        try:
            out["check_mean"] = round(mean(diffs) - float(out["ddg"]), 6)
        except (TypeError, ValueError):
            pass
    return out


def build_variants(root: Path, spec: str | None, csv_path: Path):
    out, seen, ann = [], set(), {}
    if csv_path.exists():
        for a in read_csv(csv_path):
            try:
                ann[(a["wt"].strip(), int(a["uniprot_pos"]), a["alt"].strip())] = a
            except (KeyError, ValueError):
                continue
    if spec:
        for v in [x.strip() for x in spec.split(",") if x.strip()]:
            wt, rest = v[0], v[1:]
            alt, pos = rest[-1], int(rest[:-1])
            a = ann.get((wt, pos, alt), {})
            out.append({"variant": v, "wt": wt, "alt": alt, "uniprot_pos": pos,
                        "pdb_resnum": pos - OFFSET,
                        "cls": class_of(a.get("clinvar_sig", ""))})
        return out
    for (wt, pos, alt), a in ann.items():
        variant = f"{wt}{pos}{alt}"
        if variant in seen or variant in EXCLUDE_VARIANTS:
            continue
        if pos in TRUNCATED_UNIPROT or pos in SKIP_POSITIONS:
            continue
        if wt not in RES1to3 or alt not in RES1to3:
            continue
        seen.add(variant)
        out.append({"variant": variant, "wt": wt, "alt": alt, "uniprot_pos": pos,
                    "pdb_resnum": pos - OFFSET,
                    "cls": class_of(a.get("clinvar_sig", ""))})
    return out


def merge_shards(root: Path, outdir: Path) -> None:
    rows, seen = [], {}
    for f in sorted(outdir.glob("shard*/ddg_foldx_raw.csv")):
        for r in read_csv(f):
            v = r["variant"]
            if v in seen:
                if seen[v].get("ddg") != r.get("ddg"):
                    print(f"  ! CONFLICT for {v}: {seen[v].get('ddg')} vs {r.get('ddg')}",
                          file=sys.stderr)
                continue
            seen[v] = r
            rows.append(r)
    write_csv(outdir / "ddg_foldx_raw.csv", rows)
    print(f"-> {outdir / 'ddg_foldx_raw.csv'} ({len(rows)} rows merged from shards)")


def main() -> None:
    ap = argparse.ArgumentParser(description="FoldX BuildModel driver")
    ap.add_argument("--foldx", default="tools/foldx/foldx_20261231")
    ap.add_argument("--repaired", default="out/foldx/repaired/9D58_chainA_Repair.pdb")
    ap.add_argument("--variants", help="comma list, UniProt numbering")
    ap.add_argument("--variants-csv", default="out/variant_annotations.csv")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--chain", default="A")
    ap.add_argument("--outdir", default="out/foldx")
    ap.add_argument("--shard", help="i/N — this process takes variants[i::N]")
    ap.add_argument("--merge", action="store_true", help="merge outdir/shard*/ CSVs")
    ap.add_argument("--list-benign", action="store_true")
    ap.add_argument("--reparse", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = find_repo_root(Path(__file__).resolve())
    foldx = Path(args.foldx) if Path(args.foldx).is_absolute() else root / args.foldx
    repaired = Path(args.repaired) if Path(args.repaired).is_absolute() else root / args.repaired
    outdir = root / args.outdir
    workroot = outdir / "work"
    workroot.mkdir(parents=True, exist_ok=True)
    raw_csv = outdir / "ddg_foldx_raw.csv"

    if args.merge:
        merge_shards(root, outdir)
        return

    if args.reparse:
        rows = []
        for wd in sorted(p for p in workroot.iterdir() if p.is_dir()):
            stem = f"{wd.name}_input"
            parsed = parse_run(wd / f"Dif_{stem}.fxout", wd / f"Average_{stem}.fxout",
                               wd / f"Raw_{stem}.fxout")
            if not parsed["ddg"]:
                continue
            variant = wd.name
            rest = variant[1:]
            rows.append({"variant": variant, "wt": variant[0], "alt": rest[-1],
                         "uniprot_pos": int(rest[:-1]),
                         "pdb_resnum": int(rest[:-1]) - OFFSET, **parsed})
        write_csv(raw_csv, rows)
        print(f"-> {raw_csv} ({len(rows)} rows, re-parsed)")
        return

    if not foldx.exists():
        raise SystemExit(f"FATAL: {foldx} missing")
    if not repaired.exists():
        raise SystemExit(f"FATAL: {repaired} missing — run RepairPDB first")

    letters = {}
    with repaired.open() as fh:
        for line in fh:
            if line.startswith("ATOM") and line[21] == args.chain:
                try:
                    letters[int(line[22:26])] = line[17:20].strip().upper()
                except ValueError:
                    pass
    print(f"  repaired structure: {len(letters)} residues, chain {args.chain}")

    if args.list_benign:
        v3 = root / "out" / "rosetta" / "ddg_clin277_v3_summary.csv"
        rosetta = {}
        if v3.exists():
            for r in read_csv(v3):
                try:
                    rosetta[r["variant"]] = float(r["ddg_rosetta"])
                except (KeyError, ValueError):
                    continue
        rows = []
        for a in read_csv(root / args.variants_csv):
            wt, alt = a.get("wt", "").strip(), a.get("alt", "").strip()
            try:
                pos = int(a["uniprot_pos"])
            except (KeyError, ValueError):
                continue
            if class_of(a.get("clinvar_sig", "")) != "Benign":
                continue
            if wt == "G" or alt == "P":
                continue
            v = f"{wt}{pos}{alt}"
            rows.append({"variant": v, "pdb_resnum": pos - OFFSET,
                         "ddg_rosetta": rosetta.get(v, "")})
        write_csv(outdir / "benign_candidates.csv", rows)
        print(f"-> {outdir / 'benign_candidates.csv'} ({len(rows)} rows)")
        return

    variants = build_variants(root, args.variants, root / args.variants_csv)
    if args.shard:
        try:
            i, n = (int(x) for x in args.shard.split("/"))
        except ValueError:
            raise SystemExit("FATAL: --shard must look like 0/4")
        variants = variants[i::n]
        print(f"  shard {i}/{n}: {len(variants)} variants")
    else:
        print(f"  variants: {len(variants)} scorable")
    if len(variants) != 251 and not args.shard:
        print(f"  ! WARNING: {len(variants)} != 251 (v12 §7.4)", file=sys.stderr)

    bad = [v["variant"] for v in variants
           if letters.get(v["pdb_resnum"]) != RES1to3.get(v["wt"])]
    if bad:
        print(f"FATAL: {len(bad)} variants whose WT letter disagrees with the "
              f"repaired structure: {bad[:10]} — numbering bug, stopping.",
              file=sys.stderr)
        raise SystemExit(3)

    done = {}
    if raw_csv.exists() and not args.force:
        for r in read_csv(raw_csv):
            done[r["variant"]] = r
        print(f"  resume: {len(done)} variants already done in this outdir")
    results = list(done.values())

    for v in variants:
        if v["variant"] in done and not args.force:
            continue
        wd = workroot / v["variant"]
        wd.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repaired, wd / "input.pdb")
        code = f"{v['wt']}{args.chain}{v['pdb_resnum']}{v['alt']};"
        (wd / "individual_list.txt").write_text(code + "\n")

        cmd = [str(foldx), "--command=BuildModel", "--pdb=input.pdb",
               "--mutant-file=individual_list.txt",
               f"--numberOfRuns={args.runs}",
               f"--output-file={v['variant']}", "--output-dir=.", "--screen=1"]
        print(f"  [{v['variant']}] {code} runs={args.runs}", end="", flush=True)
        if args.dry_run:
            print(f"  [dry-run] cwd={wd.relative_to(root)}")
            continue
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=wd, capture_output=True, text=True)
        elapsed = round(time.time() - t0, 1)
        (wd / "buildmodel.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
        if proc.returncode != 0:
            print(f"  FAILED exit={proc.returncode}, see buildmodel.log")
            continue

        stem = f"{v['variant']}_input"
        parsed = parse_run(wd / f"Dif_{stem}.fxout", wd / f"Average_{stem}.fxout",
                           wd / f"Raw_{stem}.fxout")
        row = {"variant": v["variant"], "uniprot_pos": v["uniprot_pos"],
               "pdb_resnum": v["pdb_resnum"], "wt": v["wt"], "alt": v["alt"],
               "cls": v.get("cls", ""), "n_runs": args.runs, **parsed,
               "elapsed_s": elapsed}
        results = [r for r in results if r["variant"] != v["variant"]] + [row]
        write_csv(raw_csv, results)
        print(f"  ddg={parsed['ddg']} sd={parsed['sd']} "
              f"check={parsed['check_mean']} n={parsed['n_runs_observed']} {elapsed}s")

    write_csv(raw_csv, results)
    print(f"-> {raw_csv} ({len(results)} rows)")
    times = [float(r["elapsed_s"] or 0) for r in results if r.get("elapsed_s")]
    if times:
        print(f"  measured: {len(times)} variants, {sum(times):.1f} s, "
              f"{sum(times)/len(times):.1f} s/variant")

    meta = {"foldx": str(foldx), "repaired": str(repaired), "runs": args.runs,
            "shard": args.shard, "n_variants": len(variants), "n_rows": len(results),
            "offset": OFFSET,
            "ddg_source": "Average_ column 3 (mean over runs)",
            "sd_source": "Average_ column 2 (population SD, ÷n)",
            "dif_note": "Dif_ is the FIRST run's difference, not the mean",
            "sign": "positive = destabilising (v12 §7.2)", "units": "kcal/mol",
            "threads": "single-threaded; parallelism = separate processes"}
    (outdir / "f01_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"-> {outdir / 'f01_meta.json'}")


if __name__ == "__main__":
    main()
