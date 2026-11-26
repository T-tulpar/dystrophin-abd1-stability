#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ABD1 (dystrophin N-terminal actin-binding domain) -- Rosetta ddG.

Location: scripts/rosetta/r01_smoke.py     (Rosetta arm; outside the 00-10
                                            main pipeline, hence the "r" prefix)

v6 changes (after the relax_rounds comparison on 5 replicates):
  * RELAX CACHE REMOVED. v5 wrote relaxed WT structures to out/rosetta/relaxed/
    and reloaded them on resume. Reloading a pose from PDB re-runs
    pack_missing_sidechains and re-optimises hydrogens, so the reloaded pose is
    NOT the relaxed pose. Evidence: the same seed and the same site gave
    ddg = +1.87 for K18N from a fresh relax and +8.58 from the cached file.
    Every run now re-relaxes from the monomer (deterministic, ~5 min for 3
    replicates). Row-level resume is unchanged, so a restarted run reproduces an
    uninterrupted one exactly.
  * CLASH IS INFORMATIONAL, NOT A FAILURE. A helix-breaking proline in a rigid
    backbone legitimately clashes; the value is an upper bound, not a bug.
    Reported in a dedicated block instead of the pass/fail checks.
  * relax_rounds default stays 2, now with the decision recorded: on 5
    replicates the ranking was identical at 1 and 2 rounds, Y231N was identical
    (7.81 vs 7.97), mean SD was better at 2 (1.89 vs 2.07), and L54R clashed in
    one 1-round replicate (+10.19 REU) but never at 2 rounds.

v5: real relax replicates, batch mode, sharding, resumable rows, full term set.
v4: global minimisation (an 8 A move map left buried L->R with a +25 REU clash).
v3: paired WT/mutant at the same site and seed. v2: side-chain completeness.

Sign convention (read this once, then never again)
--------------------------------------------------
dG_fold(mut) - dG_fold(WT) = E_mut - E_wt, so a POSITIVE ddg_rosetta means the
mutant is less stable. ThermoMPNN/ESM/DDGun report the opposite sign; both
columns are written so the two arms cannot silently disagree.

Stages
------
    --stage audit   : per-chain completeness of 9D58.pdb (no PyRosetta)
    --stage probe   : import PyRosetta, print API availability
    --stage prep    : monomer, numbering, truncated side chains
    --stage run     : relax replicates + paired ddG (default)

Exit code is 0 unless --strict is given and a check fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

def _find_repo_root(start: Path) -> Path:
    env = os.environ.get("ABD1_ROOT")
    if env:
        cand = Path(env).expanduser().resolve()
        if not cand.is_dir():
            raise SystemExit(f"FATAL: ABD1_ROOT is not a directory: {cand}")
        return cand
    for cand in [start, *start.parents]:
        if (cand / "scripts").is_dir() and (cand / "structures").is_dir():
            return cand
    raise SystemExit(
        "FATAL: could not locate the project root.\n"
        f"  Searched upwards from: {start}\n"
        "  Fix: run inside ~/abd1_project, or set ABD1_ROOT (fish):\n"
        "    set -gx ABD1_ROOT $HOME/abd1_project")


REPO_ROOT = _find_repo_root(Path(__file__).resolve().parent)
STRUCT_DIR = REPO_ROOT / "structures"
OUT_DIR = REPO_ROOT / "out" / "rosetta"
LOG_DIR = REPO_ROOT / "logs"

RAW_PDB = STRUCT_DIR / "9D58.pdb"
MONOMER_PDB = STRUCT_DIR / "9D58_chainA.pdb"

CHAIN = "A"
UNIPROT_OFFSET = 2
EXPECTED_FIRST_PDB = 13
EXPECTED_LAST_PDB = 244
EXPECTED_N_RES = EXPECTED_LAST_PDB - EXPECTED_FIRST_PDB + 1

EXCLUDED_UNIPROT = {188}          # C188S in the construct

THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

SIDECHAIN_HEAVY = {
    "ALA": ("CB",), "ARG": ("CB", "CG", "CD", "NE", "CZ", "NH1", "NH2"),
    "ASN": ("CB", "CG", "OD1", "ND2"), "ASP": ("CB", "CG", "OD1", "OD2"),
    "CYS": ("CB", "SG"), "GLN": ("CB", "CG", "CD", "OE1", "NE2"),
    "GLU": ("CB", "CG", "CD", "OE1", "OE2"), "GLY": (),
    "HIS": ("CB", "CG", "ND1", "CD2", "CE1", "NE2"),
    "ILE": ("CB", "CG1", "CG2", "CD1"), "LEU": ("CB", "CG", "CD1", "CD2"),
    "LYS": ("CB", "CG", "CD", "CE", "NZ"), "MET": ("CB", "CG", "SD", "CE"),
    "PHE": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
    "PRO": ("CB", "CG", "CD"), "SER": ("CB", "OG"),
    "THR": ("CB", "OG1", "CG2"),
    "TRP": ("CB", "CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"),
    "TYR": ("CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"),
    "VAL": ("CB", "CG1", "CG2"),
}

TERMS = ("fa_atr", "fa_rep", "fa_sol", "fa_elec", "fa_dun", "cart_bonded",
         "hbond_sr_bb", "hbond_lr_bb", "rama", "omega", "p_aa_pp", "ref")

LIT_VARIANTS = [
    ("K18N", 18, "K", "N"), ("L54R", 54, "L", "R"), ("D165V", 165, "D", "V"),
    ("A168D", 168, "A", "D"), ("A171P", 171, "A", "P"),
    ("L172H", 172, "L", "H"), ("Y231N", 231, "Y", "N"),
]
LIT_BY_LABEL = {v[0]: v for v in LIT_VARIANTS}

SIGNAL_TO_NOISE = 3.0
CLASH_TOLERANCE = 5.0

CAPS = {"cartesian_relax": None, "cartesian_min": None}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def fail(msg: str, code: int = 2) -> None:
    print(f"\nFATAL: {msg}\n", file=sys.stderr, flush=True)
    raise SystemExit(code)


def uniprot_to_pdb(pos: int) -> int:
    return pos + UNIPROT_OFFSET


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_csv(path: Path, rows: list) -> None:
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def append_row(path: Path, row: dict) -> None:
    """Append one row, matching the existing header (resume-safe)."""
    if not path.exists() or path.stat().st_size == 0:
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerow(row)
        return
    with path.open() as fh:
        header = next(csv.reader(fh))
    with path.open("a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=header, extrasaction="ignore").writerow(row)


# --------------------------------------------------------------------------- #
# PDB text scanning
# --------------------------------------------------------------------------- #

def scan_atoms(pdb_path: Path, chain: str | None = None):
    if not pdb_path.exists():
        fail(f"{rel(pdb_path)} not found")
    per_res, order = {}, []
    with pdb_path.open() as fh:
        for line in fh:
            if line[:6] != "ATOM  " or line[16] not in (" ", "A"):
                continue
            ch = line[21]
            if chain is not None and ch != chain:
                continue
            try:
                resnum = int(line[22:26])
            except ValueError:
                continue
            key = (ch, resnum, line[26].strip())
            if key not in per_res:
                per_res[key] = {"resname": line[17:20].strip(), "atoms": set()}
                order.append(key)
            per_res[key]["atoms"].add(line[12:16].strip())
    return per_res, order


def incomplete_residues(per_res: dict, keys: list) -> list:
    rows = []
    for key in keys:
        ch, resnum, icode = key
        d = per_res[key]
        expected = set(SIDECHAIN_HEAVY.get(d["resname"], ()))
        if not expected:
            continue
        missing = sorted(expected - d["atoms"])
        if missing:
            rows.append({"chain": ch, "pdb_resnum": resnum, "icode": icode,
                         "uniprot_pos": resnum - UNIPROT_OFFSET,
                         "resname": d["resname"], "n_missing": len(missing),
                         "missing_atoms": ";".join(missing)})
    return rows


def build_monomer(force: bool = False) -> Path:
    if MONOMER_PDB.exists() and not force:
        log(f"monomer already present: {rel(MONOMER_PDB)}")
        return MONOMER_PDB
    if not RAW_PDB.exists():
        fail(f"{rel(RAW_PDB)} not found. Fetch it with (fish):\n"
             f"    curl -sL https://files.rcsb.org/download/9D58.pdb -o {RAW_PDB}")
    STRUCT_DIR.mkdir(parents=True, exist_ok=True)
    kept, res, out = 0, set(), []
    with RAW_PDB.open() as fh:
        for line in fh:
            if line[:6] != "ATOM  " or line[21] != CHAIN:
                continue
            if line[16] not in (" ", "A"):
                continue
            element = line[76:78].strip().upper()
            if element == "H" or (not element and line[12:16].strip().startswith("H")):
                continue
            out.append(line if line.endswith("\n") else line + "\n")
            kept += 1
            res.add((line[22:26].strip(), line[26]))
    if not out:
        fail(f"no chain {CHAIN} ATOM records in {RAW_PDB.name}")
    out.append("TER\nEND\n")
    MONOMER_PDB.write_text("".join(out))
    log(f"wrote {rel(MONOMER_PDB)}: {kept} atoms, {len(res)} residues")
    return MONOMER_PDB


def report_incomplete_sidechains(rows: list) -> set:
    if not rows:
        log("side-chain completeness: PASS")
        return set()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "incomplete_sidechains.csv"
    write_csv(path, rows)
    positions = {r["uniprot_pos"] for r in rows}
    log(f"side-chain completeness: {len(rows)} truncated -> {rel(path)}")
    for r in rows:
        print(f"    UniProt {r['uniprot_pos']:>3} (PDB {r['pdb_resnum']:>3}) "
              f"{r['resname']:<3} missing {r['missing_atoms']}", flush=True)
    print("    NOTE: absent from the deposited model, not a pipeline artefact.\n"
          "          A variant AT one of these positions cannot be scored.",
          flush=True)
    return positions


# --------------------------------------------------------------------------- #
# Chain audit
# --------------------------------------------------------------------------- #

def audit_chains(pdb_path: Path) -> int:
    per_res, order = scan_atoms(pdb_path)
    by_chain = {}
    for key in order:
        by_chain.setdefault(key[0], []).append(key)
    rows = []
    for ch in sorted(by_chain):
        keys = by_chain[ch]
        resnums = [k[1] for k in keys]
        inc = incomplete_residues(per_res, keys)
        name_at = {(k[1], k[2]): per_res[k]["resname"] for k in keys}
        lit_ok = sum(int(name_at.get((uniprot_to_pdb(u), "")) == THREE[w])
                     for _l, u, w, _m in LIT_VARIANTS)
        rows.append({"chain": ch, "n_res": len(resnums),
                     "first_pdb": min(resnums), "last_pdb": max(resnums),
                     "n_truncated": len(inc),
                     "pct_truncated": round(100.0 * len(inc) / max(len(resnums), 1), 1),
                     "truncated_uniprot": ";".join(str(r["uniprot_pos"]) for r in inc),
                     "lit_positions_ok": f"{lit_ok}/{len(LIT_VARIANTS)}"})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "chain_audit.csv"
    write_csv(path, rows)
    print("\n" + "-" * 78)
    print(" 9D58 chain audit -- side-chain completeness")
    print("-" * 78)
    print(f" {'ch':<3}{'n_res':>6}{'range':>11}{'trunc':>7}{'%':>7}"
          f"{'lit':>7}   truncated (UniProt)")
    for r in rows:
        print(f" {r['chain']:<3}{r['n_res']:>6}"
              f"{str(r['first_pdb']) + '-' + str(r['last_pdb']):>11}"
              f"{r['n_truncated']:>7}{r['pct_truncated']:>7}"
              f"{r['lit_positions_ok']:>7}   {r['truncated_uniprot']}")
    print("-" * 78)
    print(f" Written: {rel(path)}\n")
    return 0


# --------------------------------------------------------------------------- #
# PyRosetta
# --------------------------------------------------------------------------- #

def init_rosetta(quiet: bool = False):
    try:
        import pyrosetta
    except ImportError:
        fail("PyRosetta is not importable. Use the dedicated environment:\n"
             "    conda activate pyrosetta")
    opts = ["-ex1", "-ex2aro", "-use_input_sc",
            "-ignore_unrecognized_res", "true",
            "-ignore_zero_occupancy", "false",
            "-load_PDB_components", "false", "-no_optH", "false"]
    if quiet:
        opts += ["-mute", "all"]
    t0 = time.time()
    pyrosetta.init(extra_options=" ".join(opts))
    log(f"PyRosetta initialised in {time.time() - t0:.1f}s")
    version = "unknown"
    try:
        from importlib.metadata import version as _v
        version = _v("pyrosetta")
    except Exception:
        version = getattr(pyrosetta, "__version__", None) or "unknown"
    log(f"PyRosetta version: {version}")
    return pyrosetta


def make_scorefunction(pyrosetta):
    sf = pyrosetta.create_score_function("ref2015_cart")
    w = None
    try:
        from pyrosetta.rosetta.core.scoring import cart_bonded
        w = sf.get_weight(cart_bonded)
    except Exception as exc:
        log(f"WARNING: could not read cart_bonded weight ({exc})")
    if w:
        log(f"scorefunction: ref2015_cart, cart_bonded = {w:.3f} -> cartesian ON")
    else:
        log("WARNING: cart_bonded weight is 0 -- not a cartesian scorefunction")
    return sf


def probe_api(pyrosetta) -> dict:
    checks = {
        "pose_from_pdb": ("pyrosetta", "pose_from_pdb"),
        "create_score_function": ("pyrosetta", "create_score_function"),
        "FastRelax": ("pyrosetta.rosetta.protocols.relax", "FastRelax"),
        "MinMover": ("pyrosetta.rosetta.protocols.minimization_packing", "MinMover"),
        "PackRotamersMover": (
            "pyrosetta.rosetta.protocols.minimization_packing", "PackRotamersMover"),
        "MutateResidue": ("pyrosetta.rosetta.protocols.simple_moves", "MutateResidue"),
        "TaskFactory": ("pyrosetta.rosetta.core.pack.task", "TaskFactory"),
        "PreventRepackingRLT": (
            "pyrosetta.rosetta.core.pack.task.operation", "PreventRepackingRLT"),
        "OperateOnResidueSubset": (
            "pyrosetta.rosetta.core.pack.task.operation", "OperateOnResidueSubset"),
        "NeighborhoodResidueSelector": (
            "pyrosetta.rosetta.core.select.residue_selector",
            "NeighborhoodResidueSelector"),
        "ResidueIndexSelector": (
            "pyrosetta.rosetta.core.select.residue_selector", "ResidueIndexSelector"),
        "NotResidueSelector": (
            "pyrosetta.rosetta.core.select.residue_selector", "NotResidueSelector"),
        "MoveMap": ("pyrosetta.rosetta.core.kinematics", "MoveMap"),
    }
    report = {}
    for name, (mod_path, attr) in checks.items():
        try:
            report[name] = hasattr(__import__(mod_path, fromlist=[attr]), attr)
        except Exception:
            report[name] = False
    width = max(len(k) for k in report)
    log("PyRosetta API availability:")
    for name, ok in report.items():
        print(f"    {name.ljust(width)}  {'OK' if ok else 'MISSING'}", flush=True)
    return report


def load_pose(pyrosetta, path: Path):
    if not path.exists():
        fail(f"monomer file missing: {path}")
    pose = pyrosetta.pose_from_pdb(str(path))
    log(f"loaded {path.name}: {pose.total_residue()} residues, "
        f"{pose.num_chains()} chain(s)")
    return pose


def validate_numbering(pose, incomplete_positions: set) -> dict:
    pdb_info = pose.pdb_info()
    n = pose.total_residue()
    problems, numbering, chains = [], {}, set()
    for i in range(1, n + 1):
        pdb_num = pdb_info.number(i)
        chains.add(pdb_info.chain(i))
        if pdb_num in numbering:
            problems.append(f"duplicate PDB residue number {pdb_num}")
        numbering[pdb_num] = i
    if chains != {CHAIN}:
        problems.append(f"expected chain {CHAIN} only, found {sorted(chains)}")
    if n != EXPECTED_N_RES:
        problems.append(f"expected {EXPECTED_N_RES} residues, got {n}")
    first, last = min(numbering), max(numbering)
    if (first, last) != (EXPECTED_FIRST_PDB, EXPECTED_LAST_PDB):
        problems.append(f"expected PDB range {EXPECTED_FIRST_PDB}-"
                        f"{EXPECTED_LAST_PDB}, got {first}-{last}")

    lit = {}
    for label, upos, wt1, _m in LIT_VARIANTS:
        pdb_num = uniprot_to_pdb(upos)
        if pdb_num not in numbering:
            problems.append(f"{label}: PDB {pdb_num} not modelled")
            continue
        idx = numbering[pdb_num]
        obs = pose.residue(idx).name1()
        lit[label] = {"uniprot": upos, "pdb": pdb_num, "pose_index": idx,
                      "expected_wt": wt1, "observed_wt": obs, "ok": obs == wt1}
        if obs != wt1:
            problems.append(f"{label}: PDB {pdb_num} is {obs}, expected {wt1} "
                            f"-> numbering offset is wrong")
        if upos in incomplete_positions:
            problems.append(f"{label}: UniProt {upos} has a truncated side chain")

    if problems:
        print("\nNumbering validation FAILED:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        fail("fix the structure/numbering before any ddG run")

    log(f"numbering validation: PASS (PDB {first}-{last}, "
        f"UniProt {first - UNIPROT_OFFSET}-{last - UNIPROT_OFFSET}, "
        f"{len(lit)}/{len(LIT_VARIANTS)} literature positions verified)")
    return {"numbering": numbering, "lit": lit,
            "first_pdb": first, "last_pdb": last}


def set_seed(seed: int) -> None:
    try:
        import pyrosetta
        pyrosetta.rosetta.basic.random.init_random_generators(seed, "mt19937")
        return
    except Exception:
        pass
    try:
        import pyrosetta
        pyrosetta.rosetta.numeric.random.rg().set_seed(seed)
    except Exception:
        pass


def energy_terms(pose) -> dict:
    out = {}
    try:
        import pyrosetta
        emap = pose.energies().total_energies()
        for name in TERMS:
            try:
                out[name] = round(emap[getattr(pyrosetta.rosetta.core.scoring, name)], 3)
            except Exception:
                out[name] = None
    except Exception:
        out = {n: None for n in TERMS}
    return out


# --------------------------------------------------------------------------- #
# Protocol
# --------------------------------------------------------------------------- #

def _enable_cartesian(mover, label: str) -> bool:
    if hasattr(mover, "cartesian"):
        try:
            mover.cartesian(True)
            return True
        except Exception as exc:
            log(f"WARNING: {label}.cartesian(True) raised: {exc}")
            return False
    log(f"WARNING: {label} exposes no cartesian() binding")
    return False


def relax_once(pose, sf, rounds: int, seed: int):
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.protocols.relax import FastRelax

    set_seed(seed)
    mm = MoveMap()
    mm.set_bb(True)
    mm.set_chi(True)
    try:
        relax = FastRelax(sf, rounds)
    except TypeError:
        relax = FastRelax()
    relax.set_scorefxn(sf)
    relax.set_movemap(mm)
    CAPS["cartesian_relax"] = _enable_cartesian(relax, "FastRelax")
    try:
        relax.max_iter(200)
    except Exception:
        pass
    work = pose.clone()
    t0 = time.time()
    relax.apply(work)
    log(f"  relax seed {seed} done in {time.time() - t0:.0f}s")
    return work


def _repack_and_minimise(pose, sf, focus_idx: int, radius: float) -> None:
    """Local repack (radius), GLOBAL cartesian minimisation."""
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.protocols.minimization_packing import (
        MinMover, PackRotamersMover)

    packer = None
    try:
        from pyrosetta.rosetta.core.pack.task import TaskFactory
        from pyrosetta.rosetta.core.pack.task.operation import (
            InitializeFromCommandline, OperateOnResidueSubset,
            PreventRepackingRLT, RestrictToRepacking)
        from pyrosetta.rosetta.core.select.residue_selector import (
            NeighborhoodResidueSelector, NotResidueSelector, ResidueIndexSelector)

        neigh = NeighborhoodResidueSelector(
            ResidueIndexSelector(str(focus_idx)), radius, True)
        tf = TaskFactory()
        tf.push_back(InitializeFromCommandline())
        tf.push_back(RestrictToRepacking())
        tf.push_back(OperateOnResidueSubset(
            PreventRepackingRLT(), NotResidueSelector(neigh)))
        packer = PackRotamersMover(sf)
        packer.task_factory(tf)
    except Exception as exc:
        log(f"WARNING: selector task setup failed ({exc}); full repack fallback")

    if packer is None:
        packer = PackRotamersMover(sf)
    packer.apply(pose)

    mm = MoveMap()
    mm.set_bb(True)
    mm.set_chi(True)
    minm = MinMover()
    minm.movemap(mm)
    minm.score_function(sf)
    minm.min_type("lbfgs_armijo_nonmonotone")
    minm.tolerance(0.0001)
    if CAPS["cartesian_min"] is None:
        CAPS["cartesian_min"] = _enable_cartesian(minm, "MinMover")
        if CAPS["cartesian_min"]:
            log("MinMover: cartesian minimisation enabled (global movemap)")
    minm.apply(pose)


def mutate(pose, pose_idx: int, mut1: str) -> None:
    from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
    if pose.residue(pose_idx).name1() == mut1:
        return
    MutateResidue(pose_idx, THREE[mut1]).apply(pose)
    if pose.residue(pose_idx).name1() != mut1:
        fail(f"mutation to {mut1} at pose index {pose_idx} did not take effect")


# --------------------------------------------------------------------------- #
# Variant sources
# --------------------------------------------------------------------------- #

def variants_from_literature(spec: str) -> list:
    labels = [v.strip().upper() for v in spec.split(",") if v.strip()]
    out = []
    for label in labels:
        if label == "WT":
            continue
        if label not in LIT_BY_LABEL:
            fail(f"unknown variant '{label}'. Known: {', '.join(LIT_BY_LABEL)}")
        _l, upos, wt1, mut1 = LIT_BY_LABEL[label]
        out.append({"label": label, "uniprot_pos": upos,
                    "wt": wt1, "mut": mut1, "source": "literature"})
    return out


def variants_from_csv(path: Path) -> list:
    if not path.exists():
        fail(f"variant CSV not found: {path}")
    out = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                upos = int(row["uniprot_pos"])
            except (KeyError, ValueError):
                continue
            wt1 = (row.get("wt") or "").strip().upper()[:1]
            mut1 = (row.get("alt") or "").strip().upper()[:1]
            if not wt1 or not mut1 or wt1 == mut1:
                continue
            rec = {"label": f"{wt1}{upos}{mut1}", "uniprot_pos": upos,
                   "wt": wt1, "mut": mut1,
                   "source": row.get("source", "clinvar")}
            for extra in ("hgvs_p", "clinvar_sig", "clinvar_stars",
                          "n_submitters", "known_panel", "pdb_resnum"):
                if extra in row:
                    rec[extra] = row[extra]
            out.append(rec)
    return out


def filter_variants(variants, info, incomplete_positions) -> tuple:
    kept, dropped = [], []
    numbering = info["numbering"]
    for v in variants:
        upos = v["uniprot_pos"]
        if upos in EXCLUDED_UNIPROT:
            dropped.append((v["label"], "C188S construct position"))
            continue
        if upos in incomplete_positions:
            dropped.append((v["label"], "truncated side chain in 9D58"))
            continue
        if uniprot_to_pdb(upos) not in numbering:
            dropped.append((v["label"], f"PDB {uniprot_to_pdb(upos)} not modelled"))
            continue
        kept.append(v)
    return kept, dropped


def validate_variants_against_pose(pose, info, variants) -> list:
    numbering = info["numbering"]
    mismatches = []
    for v in variants:
        pdb_num = uniprot_to_pdb(v["uniprot_pos"])
        idx = numbering[pdb_num]
        observed = pose.residue(idx).name1()
        if observed != v["wt"]:
            mismatches.append(
                f"{v['label']}: structure has {observed} at PDB {pdb_num}, "
                f"table says WT is {v['wt']}")
    if mismatches:
        print("\nVariant/structure mismatch:", file=sys.stderr)
        for m in mismatches[:30]:
            print(f"  - {m}", file=sys.stderr)
        if len(mismatches) > 30:
            print(f"  ... and {len(mismatches) - 30} more", file=sys.stderr)
        fail("the variant table and the structure disagree; fix before scoring")
    log(f"variant/structure identity check: PASS ({len(variants)} variants)")
    return variants


# --------------------------------------------------------------------------- #
# Main run
# --------------------------------------------------------------------------- #

def run(args) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    build_monomer(force=args.rebuild_monomer)
    per_res, order = scan_atoms(MONOMER_PDB, chain=CHAIN)
    incomplete = incomplete_residues(per_res, order)
    incomplete_positions = report_incomplete_sidechains(incomplete)

    pyrosetta = init_rosetta(quiet=args.quiet)
    api = probe_api(pyrosetta)
    if args.stage == "probe":
        return 0

    sf = make_scorefunction(pyrosetta)
    pose = load_pose(pyrosetta, MONOMER_PDB)
    info = validate_numbering(pose, incomplete_positions)
    if args.stage == "prep":
        return 0

    # ---- variants ---------------------------------------------------------- #
    if args.variants_csv:
        variants = variants_from_csv(Path(args.variants_csv))
        mode = "batch"
    else:
        variants = variants_from_literature(args.variants)
        mode = "literature"
    if not variants:
        fail("no variants to score")

    kept, dropped = filter_variants(variants, info, incomplete_positions)
    if dropped:
        dpath = OUT_DIR / "dropped_variants.csv"
        write_csv(dpath, [{"variant": l, "reason": r} for l, r in dropped])
        log(f"dropped {len(dropped)} unscorable variant(s) -> {rel(dpath)}")
    variants = validate_variants_against_pose(pose, info, kept)

    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        variants = [v for k, v in enumerate(variants) if k % n == i]
        log(f"shard {i}/{n}: {len(variants)} variant(s) in this process")

    log(f"mode={mode}  variants={len(variants)}  "
        f"relax-replicates={args.relax_replicates}  rounds={args.relax_rounds}")

    # ---- relaxed wild type, one per replicate (NEVER cached) --------------- #
    relaxed = []
    for rep in range(args.relax_replicates):
        log(f"replicate {rep + 1}/{args.relax_replicates}: relaxing (seed "
            f"{args.seed + rep}) ...")
        relaxed.append(relax_once(pose, sf, args.relax_rounds, args.seed + rep))
    log(f"{len(relaxed)} relaxed wild-type structure(s) ready "
        f"(recomputed, not reloaded -- see the v6 note in the docstring)")

    # ---- output ------------------------------------------------------------ #
    tag = args.out_tag
    if tag == "auto":
        tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.shard:
        tag = f"{tag}_shard{args.shard.replace('/', 'of')}"
    out_csv = OUT_DIR / f"ddg_{tag}.csv"

    done = set()
    if args.resume and out_csv.exists():
        with out_csv.open(newline="") as fh:
            for row in csv.DictReader(fh):
                done.add((row["variant"], int(row["replicate"])))
        log(f"resume: {len(done)} (variant, replicate) pair(s) already done; "
            f"structures were re-relaxed, so the numbers stay comparable")

    # ---- scoring loop ------------------------------------------------------ #
    t_start = time.time()
    total = len(variants) * len(relaxed)
    n_done = len(done)

    for rep, wt_pose in enumerate(relaxed):
        wt_cache = {}

        def wt_terms(site: int, seed: int) -> dict:
            key = (rep, site, seed)
            if key not in wt_cache:
                set_seed(seed)
                w = wt_pose.clone()
                _repack_and_minimise(w, sf, site, args.radius)
                t = energy_terms(w)
                t["total"] = round(sf(w), 4)
                wt_cache[key] = t
            return wt_cache[key]

        for v in variants:
            if (v["label"], rep + 1) in done:
                continue
            site = info["numbering"][uniprot_to_pdb(v["uniprot_pos"])]
            seed = args.seed + rep
            t0 = time.time()

            wt_t = wt_terms(site, seed)
            set_seed(seed)
            mut_pose = wt_pose.clone()
            mutate(mut_pose, site, v["mut"])
            _repack_and_minimise(mut_pose, sf, site, args.radius)
            mut_t = energy_terms(mut_pose)
            mut_t["total"] = round(sf(mut_pose), 4)

            ddg = mut_t["total"] - wt_t["total"]
            d_rep = (None if wt_t.get("fa_rep") is None or mut_t.get("fa_rep") is None
                     else round(mut_t["fa_rep"] - wt_t["fa_rep"], 3))

            row = {"variant": v["label"], "uniprot_pos": v["uniprot_pos"],
                   "pdb_pos": uniprot_to_pdb(v["uniprot_pos"]),
                   "wt": v["wt"], "mut": v["mut"], "source": v.get("source", ""),
                   "replicate": rep + 1, "seed": seed,
                   "energy_wt": wt_t["total"], "energy_mut": mut_t["total"],
                   "ddg_rosetta": round(ddg, 4),
                   "ddg_stability": round(-ddg, 4),
                   "d_fa_rep": d_rep}
            for term in TERMS:
                row[f"{term}_wt"] = wt_t.get(term)
                row[f"{term}_mut"] = mut_t.get(term)
            for extra in ("hgvs_p", "clinvar_sig", "clinvar_stars",
                          "n_submitters", "known_panel"):
                if extra in v:
                    row[extra] = v[extra]

            append_row(out_csv, row)
            n_done += 1
            log(f"[{n_done}/{total}] rep{rep + 1} {v['label']:<8} "
                f"ddg={ddg:+7.3f} d_fa_rep="
                f"{'-' if d_rep is None else f'{d_rep:+.2f}'} "
                f"({time.time() - t0:.1f}s)")

    # ---- summary ----------------------------------------------------------- #
    rows = []
    with out_csv.open(newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)

    by_variant = {}
    for row in rows:
        by_variant.setdefault(row["variant"], []).append(row)

    summary = []
    for label, rs in by_variant.items():
        d = [float(r["ddg_rosetta"]) for r in rs]
        reps = [float(r["d_fa_rep"]) for r in rs if r["d_fa_rep"] not in ("", "None")]
        mean = statistics.fmean(d)
        sd = statistics.stdev(d) if len(d) > 1 else 0.0
        d_rep_mean = statistics.fmean(reps) if reps else None
        summary.append({
            "variant": label,
            "uniprot_pos": rs[0]["uniprot_pos"],
            "pdb_pos": rs[0]["pdb_pos"],
            "wt": rs[0]["wt"], "mut": rs[0]["mut"],
            "clinvar_sig": rs[0].get("clinvar_sig", ""),
            "n_replicates": len(d),
            "ddg_rosetta": round(mean, 3),
            "ddg_stability": round(-mean, 3),
            "sd": round(sd, 3),
            "se": round(sd / (len(d) ** 0.5), 3) if len(d) > 1 else 0.0,
            "ddg_min": round(min(d), 3),
            "ddg_max": round(max(d), 3),
            "mean_d_fa_rep": None if d_rep_mean is None else round(d_rep_mean, 3),
            "upper_bound": (d_rep_mean is not None
                            and d_rep_mean > CLASH_TOLERANCE),
        })
    summary.sort(key=lambda s: -s["ddg_rosetta"])

    sum_csv = OUT_DIR / f"ddg_{tag}_summary.csv"
    write_csv(sum_csv, summary)

    json_path = OUT_DIR / f"ddg_{tag}.json"
    json_path.write_text(json.dumps({
        "generated": tag,
        "script": rel(Path(__file__).resolve()),
        "mode": mode,
        "structure": rel(MONOMER_PDB),
        "scorefunction": "ref2015_cart",
        "capacity": CAPS,
        "design": ("N independent FastRelax replicates of the wild type, "
                   "recomputed every run (never reloaded from disk); every "
                   "variant evaluated on every replicate, paired with its own "
                   "WT reference at the same site and seed"),
        "relax_cache": "disabled (v6): a PDB reload re-packs the 18 truncated "
                       "side chains and re-optimises hydrogens, so a reloaded "
                       "pose is not the relaxed pose",
        "relax_replicates": args.relax_replicates,
        "relax_rounds": args.relax_rounds,
        "relax_rounds_decision": ("2 chosen over 1 on 5 replicates: identical "
                                  "ranking, identical Y231N (7.97 vs 7.81), "
                                  "better mean SD (1.89 vs 2.07), and no clash "
                                  "for L54R (1 round clashed at +10.19 REU in "
                                  "one replicate)"),
        "radius_A": args.radius,
        "seed": args.seed,
        "thresholds": {"signal_to_noise": SIGNAL_TO_NOISE,
                       "clash_tolerance": CLASH_TOLERANCE},
        "sign_convention": {
            "ddg_rosetta": "E_mut - E_wt ; >0 = destabilising",
            "ddg_stability": "-ddg_rosetta ; <0 = destabilising"},
        "numbering": {"uniprot_offset": UNIPROT_OFFSET,
                      "first_pdb": info["first_pdb"],
                      "last_pdb": info["last_pdb"]},
        "incomplete_sidechains": incomplete,
        "dropped": [{"variant": l, "reason": r} for l, r in dropped],
        "api": api,
        "summary": summary,
    }, indent=2))

    # ---- report ------------------------------------------------------------ #
    print("\n" + "-" * 100)
    print(f" ABD1 Rosetta ddG -- {mode} mode, {args.relax_replicates} relax replicate(s)")
    print("-" * 100)
    print(f" {'variant':<10}{'U':>5}{'PDB':>6}{'ddg_rosetta':>14}"
          f"{'ddg_stability':>16}{'SD':>8}{'SE':>7}{'d_fa_rep':>10}{'n':>4}  flag")
    shown = summary if len(summary) <= 40 else summary[:20] + summary[-10:]
    for s in shown:
        rep = "-" if s["mean_d_fa_rep"] is None else f"{s['mean_d_fa_rep']:+.2f}"
        flag = "UPPER BOUND" if s["upper_bound"] else ""
        print(f" {s['variant']:<10}{str(s['uniprot_pos']):>5}"
              f"{str(s['pdb_pos']):>6}{s['ddg_rosetta']:>14.2f}"
              f"{s['ddg_stability']:>16.2f}{s['sd']:>8.2f}{s['se']:>7.2f}"
              f"{rep:>10}{s['n_replicates']:>4}  {flag}")
    if len(summary) > 40:
        print(f" ... {len(summary) - 30} rows omitted; see the summary CSV")
    print("-" * 100)
    print(" ddg_rosetta > 0 = destabilising. WT reference = paired, same site/seed.")
    print(f" Rows   : {rel(out_csv)}")
    print(f" Summary: {rel(sum_csv)}")
    print(f" JSON   : {rel(json_path)}")
    print(f" Elapsed: {time.time() - t_start:.0f}s")

    # ---- upper bounds (informational, NOT a failure) ----------------------- #
    upper = [s for s in summary if s["upper_bound"]]
    if upper:
        print(f"\n Upper bounds ({len(upper)}/{len(summary)}) -- the rigid backbone "
              f"cannot accommodate these; values are not free energies:")
        for s in upper:
            print(f"   {s['variant']:<10} ddg={s['ddg_rosetta']:+7.2f}  "
                  f"d_fa_rep={s['mean_d_fa_rep']:+.2f}")
    else:
        print("\n No upper bounds.")

    # ---- checks ------------------------------------------------------------ #
    checks = [("cartesian minimisation available", bool(CAPS["cartesian_min"]),
               f"MinMover cartesian={CAPS['cartesian_min']}")]

    if mode == "literature":
        lit = [s for s in summary if s["variant"] in LIT_BY_LABEL]
        if lit:
            lo = min(lit, key=lambda s: s["ddg_rosetta"])
            hi = max(lit, key=lambda s: s["ddg_rosetta"])
            checks.append((
                "all literature variants are destabilising",
                all(s["ddg_rosetta"] > 0 for s in lit),
                f"{sum(1 for s in lit if s['ddg_rosetta'] > 0)}/{len(lit)} positive"))
            checks.append((
                "A171P ranks highest (Mallela severity order)",
                hi["variant"] == "A171P",
                f"max={hi['variant']} min={lo['variant']}"))
            checks.append((
                "Y231N ranks lowest of the four Mallela variants",
                min((s for s in lit if s["variant"] in
                     ("L54R", "A168D", "A171P", "Y231N")),
                    key=lambda s: s["ddg_rosetta"])["variant"] == "Y231N",
                "checked against L54R/A168D/A171P/Y231N"))

    print("\n Checks")
    all_ok = True
    for name, ok, detail in checks:
        all_ok &= ok
        print(f"   [{'PASS' if ok else 'FAIL'}] {name}  ({detail})")

    print("\n OVERALL:", "PASS" if all_ok else "FAIL")
    print(" Magnitude validation against experimental dTm is a separate step.\n")

    if args.strict and not all_ok:
        return 1
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="ABD1 Rosetta ddG (9D58 chain A, ref2015_cart).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage", choices=["audit", "probe", "prep", "run"],
                   default="run",
                   help="audit = chain completeness (no PyRosetta); "
                        "probe = API check; prep = structure + numbering")
    p.add_argument("--variants",
                   default="WT,K18N,L54R,D165V,A168D,A171P,L172H,Y231N",
                   help="literature labels (ignored if --variants-csv is given)")
    p.add_argument("--variants-csv", default=None,
                   help="e.g. out/variant_annotations.csv (batch mode)")
    p.add_argument("--relax-replicates", type=int, default=3,
                   help="independent FastRelax runs of the wild type")
    p.add_argument("--relax-rounds", type=int, default=2,
                   help="FastRelax rounds per replicate (2 validated)")
    p.add_argument("--radius", type=float, default=8.0,
                   help="repack neighbourhood radius in A (minimisation is global)")
    p.add_argument("--seed", type=int, default=20260101, help="base seed")
    p.add_argument("--shard", default=None, metavar="i/N",
                   help="score only variants where index %% N == i")
    p.add_argument("--out-tag", default="auto",
                   help="output tag; keep fixed to resume a batch later")
    p.add_argument("--no-resume", dest="resume", action="store_false",
                   help="ignore existing rows and start from an empty table")
    p.add_argument("--rebuild-monomer", action="store_true")
    p.add_argument("--quiet", action="store_true", help="mute Rosetta chatter")
    p.add_argument("--strict", action="store_true",
                   help="exit non-zero if a check fails")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.relax_replicates < 1:
        fail("--relax-replicates must be >= 1")
    try:
        if args.stage == "audit":
            return audit_chains(RAW_PDB)
        return run(args)
    except SystemExit:
        raise
    except Exception:
        print("\nUNEXPECTED ERROR\n", file=sys.stderr)
        traceback.print_exc()
        return 3


if __name__ == "__main__":
    sys.exit(main())
