#!/usr/bin/env python3
"""
d05_aggrescan.py — D5: per-residue aggregation propensity from Aggrescan3D.

VERIFIED ON THIS MACHINE (not assumed)
  * install : conda install -c lcbio aggrescan3d   -> aggrescan3d-1.0.2-py27
  * binary  : `aggrescan`   (Python 2.7 -> MUST run in the aggrescan27 env)
  * syntax  : aggrescan -i <pdb|pdbid> -w <workdir> -v 4
  * output  : <workdir>/<chain>3D.csv, header
              protein,chain,residue,residue_name,score
              residue = PDB number, residue_name = one-letter
  * 232 rows for 9D58 chain A; A3D needs NO FoldX licence for static mode
  * A3D minimises the input (output.pdb) but does NOT rebuild missing side
    chains: 9D58 chain A stays at 1830 heavy atoms. Provenance, not a fix.
  * config.ini on this run: distance=10, n_models=12

WHY D5
  Master Plan §1 states the hypothesis as destabilisation "(and aggregation)",
  and the poster has zero aggregation data. A3D opens that axis with no licence.
  It also gives a second handle on §2 rule 5: L172H causes mild BMD yet
  aggregates like L54R, while its ddG ranks far below L54R.

WHAT THIS IS NOT
  A3D score is an aggregation propensity (higher = more prone), NOT a ddG.
  It must never enter the ddG rank tables of §7.5.3.

OUTPUTS (out/aggrescan/)
  work/<tag>/            A3D's own tree, untouched
  raw/<tag>_a3d.csv      copy of <chain>3D.csv
  raw/<tag>_config.ini   copy of A3D's config.ini
  a3d_residues.csv       tag,pdb_resnum,uniprot_pos,resname,a3d_score
  a3d_variants.csv       variant-level join (--join)
  a3d_class_summary.csv  median propensity per clinical class (--summary)
  a3d_panel.csv          the seven literature variants (--summary)
  d05_meta.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

OFFSET = -2
SKIP_POSITIONS = {188}
TRUNCATED_UNIPROT = {14, 35, 38, 68, 88, 90, 105, 125, 126, 127,
                     131, 132, 133, 138, 139, 149, 241, 242}
EXCLUDE_VARIANTS = {"G47W", "S162R"}
PANEL = ["K18N", "L54R", "D165V", "A168D", "A171P", "L172H", "Y231N"]
WATER = {"HOH", "WAT", "DOD"}
N_PERM = 1000                     # + the observed = 1/1001 floor (Master Plan §7.2)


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


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
        return (rd.fieldnames or []), rows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def median(xs):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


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


def residue_atom_counts(path: Path, chain: str) -> dict[int, int]:
    counts: dict[int, int] = {}
    with path.open() as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[21] != chain:
                continue
            if line[17:20].strip().upper() in WATER:
                continue
            element = (line[76:78].strip() or line[12:16].strip()[0]).upper()
            if element in ("H", "D"):
                continue
            try:
                resnum = int(line[22:26])
            except ValueError:
                continue
            counts[resnum] = counts.get(resnum, 0) + 1
    return counts


def parse_a3d(csv_path: Path, tag: str, chain: str):
    """Exact column names first (verified on this machine), discovery as fallback."""
    header, rows = read_csv(csv_path)
    if not rows:
        raise SystemExit(f"FATAL: {csv_path} is empty")

    def col(*cands):
        for c in cands:
            if c in header:
                return c
        for h in header:
            for c in cands:
                if c in h.lower():
                    return h
        return None

    num_col = col("residue", "residue_number", "resnum")
    name_col = col("residue_name", "resname")
    score_col = col("score", "a3d_score")
    chain_col = col("chain")
    if not (num_col and score_col):
        print(f"FATAL: cannot map columns in {csv_path}", file=sys.stderr)
        print(f"  header: {header}", file=sys.stderr)
        raise SystemExit(2)

    out, skipped_chain = [], 0
    for r in rows:
        if chain_col and (r.get(chain_col) or "").strip() not in ("", chain):
            skipped_chain += 1
            continue
        try:
            resnum = int(float((r.get(num_col) or "").strip()))
            score = float(r.get(score_col))
        except (TypeError, ValueError):
            continue
        resname = (r.get(name_col) or "").strip().upper() if name_col else ""
        out.append({
            "tag": tag, "pdb_resnum": resnum, "uniprot_pos": resnum + OFFSET,
            "resname": resname[:1] if resname else "",
            "a3d_score": round(score, 4),
        })
    if not out:
        raise SystemExit(f"FATAL: parsed 0 residues from {csv_path}")
    return out, {"num_col": num_col, "name_col": name_col, "score_col": score_col,
                 "chain_col": chain_col, "skipped_other_chains": skipped_chain}


def permutation_p(values: list[float], labels: list[bool], n_perm: int = N_PERM):
    """Two-sided permutation test on a median difference. No scipy (§11.22)."""
    obs = abs(median([v for v, g in zip(values, labels) if g])
              - median([v for v, g in zip(values, labels) if not g]))
    rng = random.Random(20260601)
    hits = 0
    for _ in range(n_perm):
        perm = labels[:]
        rng.shuffle(perm)
        d = abs(median([v for v, g in zip(values, perm) if g])
                - median([v for v, g in zip(values, perm) if not g]))
        if d >= obs:
            hits += 1
    if hits == 0:
        return 0.0, f"p < {1.0 / (n_perm + 1):.3f}"
    return hits / (n_perm + 1), f"p = {hits / (n_perm + 1):.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="D5: Aggrescan3D per-residue scores")
    ap.add_argument("--pdb", action="append", required=True,
                    help="repeatable; 'path[=tag]' e.g. structures/9D58_chainA.pdb=9d58")
    ap.add_argument("--a3d-cmd",
                    default="aggrescan -i {pdb} -w {workdir} -v 4",
                    help="template; {pdb} and {workdir} substituted. Run it under "
                         "`conda run -n aggrescan27 ...` or use the absolute path, "
                         "because d05 is Python 3 and aggrescan is Python 2.7.")
    ap.add_argument("--chain", default="A")
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--workdir-root", default="out/aggrescan/work")
    ap.add_argument("--outdir", default="out/aggrescan")
    ap.add_argument("--join", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if <chain>3D.csv exists")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    root = find_repo_root(Path(__file__).resolve())
    outdir = root / args.outdir
    workroot = root / args.workdir_root
    (outdir / "raw").mkdir(parents=True, exist_ok=True)
    workroot.mkdir(parents=True, exist_ok=True)

    all_rows, runs = [], []
    for spec in args.pdb:
        pdb_s, tag = (spec.split("=", 1) if "=" in spec else (spec, Path(spec).stem))
        pdb_path = Path(pdb_s) if Path(pdb_s).is_absolute() else root / pdb_s
        if not pdb_path.exists():
            raise SystemExit(f"FATAL: missing structure {pdb_path}")
        workdir = workroot / tag
        target_csv = workdir / f"{args.chain}3D.csv"
        cmd = args.a3d_cmd.format(pdb=pdb_path, workdir=workdir)

        print(f"[{tag}] workdir {workdir.relative_to(root)}")
        if target_csv.exists() and not args.force:
            print(f"  reuse: {target_csv.name} already exists (use --force to re-run)")
        else:
            print(f"  run: {cmd}")
            if args.dry_run:
                continue
            proc = subprocess.run(shlex.split(cmd), capture_output=True, text=True)
            log = outdir / "raw" / f"{tag}_a3d.log"
            log.write_text(f"$ {cmd}\n\n--- stdout ---\n{proc.stdout}\n"
                           f"--- stderr ---\n{proc.stderr}\n")
            if proc.returncode != 0:
                print(f"  ! exit {proc.returncode}; log: {log.relative_to(root)}",
                      file=sys.stderr)
                print((proc.stderr or proc.stdout).strip()[:1500], file=sys.stderr)
                continue
        if args.dry_run:
            continue
        if not target_csv.exists():
            print(f"  ! expected {target_csv} not produced. Files: "
                  f"{[p.name for p in workdir.rglob('*')][:20]}", file=sys.stderr)
            continue

        raw_copy = outdir / "raw" / f"{tag}_a3d.csv"
        shutil.copyfile(target_csv, raw_copy)
        rows, cols = parse_a3d(raw_copy, tag, args.chain)
        all_rows += rows

        prov = {"tag": tag, "pdb": str(pdb_path), "pdb_sha256": sha256(pdb_path),
                "raw_csv": str(raw_copy), "raw_sha256": sha256(raw_copy),
                "n_residues": len(rows), "columns": cols,
                "score_range": [min(r["a3d_score"] for r in rows),
                                max(r["a3d_score"] for r in rows)]}
        cfg = workdir / "config.ini"
        if cfg.exists():
            shutil.copyfile(cfg, outdir / "raw" / f"{tag}_config.ini")
            prov["config_ini"] = cfg.read_text().strip().splitlines()
        out_pdb = workdir / "output.pdb"
        in_pdb = workdir / "input.pdb"
        if out_pdb.exists() and in_pdb.exists():
            cin = residue_atom_counts(in_pdb, args.chain)
            cout = residue_atom_counts(out_pdb, args.chain)
            changed = [k for k in cin if cout.get(k, 0) != cin[k]]
            prov["atoms_input"] = sum(cin.values())
            prov["atoms_output"] = sum(cout.values())
            prov["residues_with_changed_atom_count"] = len(changed)
            prov["sidechains_completed"] = "no" if not changed else f"{len(changed)} residues"
        runs.append(prov)
        print(f"  {len(rows)} residues, score {prov['score_range'][0]} .. "
              f"{prov['score_range'][1]}")
        expected = 232
        if len(rows) != expected:
            print(f"  ! {len(rows)} residues, expected {expected} for 9D58 chain A",
                  file=sys.stderr)

    if args.dry_run:
        print("\n--dry-run: nothing executed, nothing written")
        return
    if not all_rows:
        raise SystemExit("FATAL: no usable score table produced")

    write_csv(outdir / "a3d_residues.csv", all_rows)
    print(f"-> {outdir / 'a3d_residues.csv'} ({len(all_rows)} rows)")

    # WT letter check against the structure itself (offset tripwire)
    mism = [r for r in all_rows if r["resname"] and r["resname"] not in "ACDEFGHIKLMNPQRSTVWY"]
    if mism:
        print(f"  ! {len(mism)} rows with a non-standard residue letter", file=sys.stderr)

    variant_rows = []
    if args.join or args.summary:
        vpath = root / "out" / "variant_annotations.csv"
        if not vpath.exists():
            raise SystemExit(f"FATAL: {vpath} missing")
        by_tag_pos: dict[tuple[str, int], float] = {
            (r["tag"], r["uniprot_pos"]): r["a3d_score"] for r in all_rows}
        all_scores: dict[str, list[float]] = {}
        for r in all_rows:
            all_scores.setdefault(r["tag"], []).append(r["a3d_score"])

        def pct(tag: str, value: float) -> float:
            xs = all_scores[tag]
            return round(100.0 * sum(1 for x in xs if x <= value) / len(xs), 1)

        n_kept = 0
        for a in read_csv(vpath)[1]:
            wt, alt = (a.get("wt") or "").strip(), (a.get("alt") or "").strip()
            try:
                pos = int(a["uniprot_pos"])
            except (KeyError, ValueError):
                continue
            variant = f"{wt}{pos}{alt}"
            if variant in EXCLUDE_VARIANTS or pos in SKIP_POSITIONS \
                    or pos in TRUNCATED_UNIPROT:
                continue
            n_kept += 1
            for tag in all_scores:
                at_pos = by_tag_pos.get((tag, pos))
                if at_pos is None:
                    continue
                win = [by_tag_pos[(tag, p)] for p in
                       range(pos - args.window, pos + args.window + 1)
                       if (tag, p) in by_tag_pos]
                variant_rows.append({
                    "variant": variant, "uniprot_pos": pos, "pdb_resnum": pos - OFFSET,
                    "wt": wt, "alt": alt, "tag": tag,
                    "cls": class_of(a.get("clinvar_sig", "")),
                    "known_panel": a.get("known_panel", ""),
                    "a3d_at_position": at_pos,
                    "a3d_position_pct": pct(tag, at_pos),
                    "a3d_window_mean": round(sum(win) / len(win), 4) if win else "",
                    "a3d_window_max": max(win) if win else "",
                    "truncated_sidechain": "Y" if pos in TRUNCATED_UNIPROT else "",
                })
        if n_kept != 251:
            print(f"  ! WARNING: {n_kept} scorable variants, §7.4 says 251",
                  file=sys.stderr)
        write_csv(outdir / "a3d_variants.csv", variant_rows)
        print(f"-> {outdir / 'a3d_variants.csv'} ({len(variant_rows)} rows)")

    if args.summary and variant_rows:
        for tag in sorted({r["tag"] for r in variant_rows}):
            sub = [r for r in variant_rows if r["tag"] == tag]
            srows = []
            for cls in ["P/LP", "Conflicting", "VUS", "Benign", "Unknown"]:
                grp = [r for r in sub if r["cls"] == cls]
                if not grp:
                    continue
                vals = [float(r["a3d_window_mean"]) for r in grp
                        if r["a3d_window_mean"] != ""]
                is_cls = [r["cls"] == cls for r in sub if r["a3d_window_mean"] != ""]
                p, ptxt = permutation_p(vals, [False] * len(vals)) if len(grp) < 2 else (0, "")
                if len(grp) >= 5:
                    allv = [float(r["a3d_window_mean"]) for r in sub
                            if r["a3d_window_mean"] != ""]
                    p, ptxt = permutation_p(allv, is_cls)
                srows.append({
                    "tag": tag, "class": cls, "n": len(grp),
                    "median_a3d_window_mean": round(median(vals), 4) if vals else "",
                    "median_a3d_position_pct": round(
                        median([float(r["a3d_position_pct"]) for r in grp]), 1),
                    "perm_p": ptxt if len(grp) >= 5 else "n<5",
                })
            write_csv(outdir / f"a3d_class_summary_{tag}.csv", srows)
            print(f"\n[{tag}] aggregation propensity by clinical class "
                  f"(window ±{args.window}):")
            for r in srows:
                print(f"   {r['class']:<12} n={r['n']:<3} "
                      f"median window mean={r['median_a3d_window_mean']:>8}  "
                      f"pct={r['median_a3d_position_pct']:>5}  {r['perm_p']}")

            prow = [r for r in sub if r["variant"] in PANEL]
            prow.sort(key=lambda r: -float(r["a3d_window_mean"] or 0))
            write_csv(outdir / f"a3d_panel_{tag}.csv", prow)
            print(f"   seven literature variants, ranked by window mean:")
            for r in prow:
                print(f"     {r['variant']:<6} pos {r['a3d_at_position']:>7}  "
                      f"pct={r['a3d_position_pct']:>5}  "
                      f"window={r['a3d_window_mean']:>7}  "
                      f"{'truncated' if r['truncated_sidechain'] else ''}")

    meta = {"a3d_cmd": args.a3d_cmd, "chain": args.chain, "window": args.window,
            "offset": OFFSET, "n_perm": N_PERM, "runs": runs,
            "note": "A3D score is an aggregation propensity, NOT a ddG. It never "
                    "enters the ddG rank tables of §7.5.3.",
            "verified_columns": "protein,chain,residue,residue_name,score"}
    (outdir / "d05_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"\n-> {outdir / 'd05_meta.json'}")


if __name__ == "__main__":
    main()
