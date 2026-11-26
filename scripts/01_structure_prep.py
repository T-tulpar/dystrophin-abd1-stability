#!/usr/bin/env python
"""Annotate 9D58 residues: coverage, UniProt offset, SASA/RSA, secondary structure, B-factor.

Secondary structure is assigned from backbone dihedrals (phi/psi) as H (alpha-helix)
or C (everything else). No beta class is assigned: ABD1 is an all-alpha CH-domain
fold, so beta-region dihedrals belong to loops, not strands. Helices shorter than
3 residues are demoted to C and surviving runs are numbered in sequence order.
"""
import csv
import json
import math
import pathlib
import urllib.request

from Bio.Align import PairwiseAligner
from Bio.Data.PDBData import protein_letters_3to1 as T2O_STD
from Bio.Data.PDBData import protein_letters_3to1_extended as T2O_EXT
from Bio.PDB import MMCIFParser
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.vectors import calc_dihedral

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
STRUCT = ROOT / "structures"

# Tien et al. 2013 theoretical max ASA (approximate, A^2)
MAX_ASA = dict(A=129, R=274, N=195, D=193, C=167, Q=225, E=223, G=104, H=224,
               I=197, L=201, K=236, M=224, F=228, P=159, S=155, T=172, W=285,
               Y=263, V=174)

UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/P11532.json"
MIN_HELIX = 3


def res3to1(name):
    """3-letter -> 1-letter, robust to both Biopython dict key conventions."""
    n = name.strip()
    return (T2O_EXT.get(n.upper())
            or T2O_EXT.get(n.capitalize())
            or T2O_STD.get(n.capitalize(), "X"))


def align_blocks(useq, pdbseq):
    al = PairwiseAligner()
    al.mode = "global"
    al.match_score, al.mismatch_score = 2, -1
    al.open_gap_score, al.extend_gap_score = -5, -0.5
    aln = al.align(useq, pdbseq)[0]
    return aln.aligned


def phi_psi(residues):
    """List of (phi, psi) in degrees; None where undefined (chain ends / gaps)."""
    out = []
    n = len(residues)
    for i, r in enumerate(residues):
        try:
            phi = (math.degrees(calc_dihedral(residues[i - 1]["C"].get_vector(),
                                              r["N"].get_vector(),
                                              r["CA"].get_vector(),
                                              r["C"].get_vector())) if i > 0 else None)
            psi = (math.degrees(calc_dihedral(r["N"].get_vector(),
                                              r["CA"].get_vector(),
                                              r["C"].get_vector(),
                                              residues[i + 1]["N"].get_vector()))
                   if i < n - 1 else None)
        except KeyError:
            phi = psi = None
        out.append((phi, psi))
    return out


def ss_from_dihedrals(pp):
    """H if phi/psi fall in the alpha region, else C. Then drop short helices."""
    ss = []
    for phi, psi in pp:
        if phi is None or psi is None:
            ss.append("C")
        elif -160.0 < phi < -30.0 and -80.0 < psi < 15.0:
            ss.append("H")
        else:
            ss.append("C")
    ss = list("".join(ss))

    # demote helix runs shorter than MIN_HELIX
    i = 0
    while i < len(ss):
        if ss[i] == "H":
            j = i
            while j < len(ss) and ss[j] == "H":
                j += 1
            if j - i < MIN_HELIX:
                for k in range(i, j):
                    ss[k] = "C"
            i = j
        else:
            i += 1
    return "".join(ss)


def helix_numbering(ss):
    """Return (ids, runs): ids[k] = helix index (0 = none), runs = [(start, end), ...]."""
    ids = [0] * len(ss)
    runs = []
    i = 0
    while i < len(ss):
        if ss[i] == "H":
            j = i
            while j < len(ss) and ss[j] == "H":
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    for k, (a, b) in enumerate(runs, start=1):
        for idx in range(a, b):
            ids[idx] = k
    return ids, runs


# ---------------- inputs ----------------
uni = json.load(urllib.request.urlopen(UNIPROT_URL, timeout=120))
USEQ = uni["sequence"]["value"]

model = MMCIFParser(QUIET=True).get_structure("9d58", str(STRUCT / "9D58.cif"))[0]
chain = max(model, key=lambda c: sum(1 for r in c if r.id[0] == " "))
res = [r for r in chain if r.id[0] == " "]
print(f"chain {chain.id}: {len(res)} resolved residues ({res[0].id[1]}-{res[-1].id[1]})")

pdb_seq = "".join(res3to1(r.resname) for r in res)
n_x = pdb_seq.count("X")
if n_x:
    print(f"WARNING: {n_x} residues could not be mapped to a 1-letter code")

# ---------------- offset: DBREF first ----------------
OFFSET = None
for line in (STRUCT / "9D58.pdb").read_text(errors="replace").splitlines():
    if line.startswith("DBREF"):
        t = line.split()
        print("DBREF:", line.strip())
        if len(t) >= 9 and t[2] == chain.id and t[5] == "UNP":
            OFFSET = int(t[8]) - int(t[3])
            break

if OFFSET is None:
    tgt, qry = align_blocks(USEQ[:300], pdb_seq)
    OFFSET = int(tgt[0][0] - qry[0][0])
    print("offset derived from sequence alignment (no DBREF found)")

print(f"OFFSET = {OFFSET}    (UniProt = PDB + OFFSET)")

# ---------------- cross-check ----------------
tgt, qry = align_blocks(USEQ[:300], pdb_seq)
ident = 0
mismatches = []
for (s1, e1), (s2, e2) in zip(tgt, qry):
    for off, (a, b) in enumerate(zip(USEQ[s1:e1], pdb_seq[s2:e2])):
        if a == b:
            ident += 1
        else:
            mismatches.append((s1 + off + 1, a, res[s2 + off].id[1], b))

print(f"cross-check: {ident}/{len(pdb_seq)} identities")
for upos, a, pnum, b in mismatches:
    print(f"  MISMATCH  UniProt {upos} = {a}  vs  PDB {pnum} = {b}")

if ident < 0.90 * len(pdb_seq):
    raise SystemExit("identity too low -> 3->1 mapping or structure mismatch. STOP.")
if abs(OFFSET) > 5:
    raise SystemExit(f"offset {OFFSET} implausible. STOP.")

if mismatches:
    mpath = OUT / "structure_mismatches.csv"
    with mpath.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["uniprot_pos", "uniprot_aa", "pdb_resnum", "pdb_aa"])
        w.writerows(mismatches)
    print(f"wrote {mpath} - do NOT use these positions as variant sites")

# ---------------- SASA on the monomer only ----------------
ShrakeRupley().compute(chain, level="R")

# ---------------- secondary structure ----------------
PP = phi_psi(res)
SS = ss_from_dihedrals(PP)
IDS, RUNS = helix_numbering(SS)

n_ext = sum(1 for phi, psi in PP
            if phi is not None and psi is not None
            and -180.0 <= phi < -40.0
            and (90.0 < psi <= 180.0 or -180.0 <= psi < -150.0))
print(f"SS: H={SS.count('H')} C={SS.count('C')}  ({100 * SS.count('H') / len(SS):.0f}% helix)")
print(f"beta-region residues (informational only, NOT assigned as strand): {n_ext}")
print(f"helices (>= {MIN_HELIX} res): {len(RUNS)}")
for k, (a, b) in enumerate(RUNS, start=1):
    print(f"  helix {k:>2}: UniProt {res[a].id[1] + OFFSET}-{res[b - 1].id[1] + OFFSET} "
          f"({b - a} res)")
if SS.count("H") < 0.5 * len(SS):
    print("WARNING: H < 50% in an all-alpha domain - check the dihedral cutoffs")

# ---------------- write ----------------
rows = []
for r, ss, hid in zip(res, SS, IDS):
    one = res3to1(r.resname)
    sasa = float(getattr(r, "sasa", 0.0))
    rows.append({
        "pdb_resnum": r.id[1],
        "uniprot_pos": r.id[1] + OFFSET,
        "resname": one,
        "ss": ss,
        "helix_id": hid,
        "sasa": round(sasa, 2),
        "rsa": round(sasa / MAX_ASA.get(one, 200), 3),
        "bfactor_ca": round(float(r["CA"].get_bfactor()), 2),
    })

path = OUT / "9d58_residue_annotations.csv"
with path.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"wrote {path} ({len(rows)} rows)")
print(f"UniProt positions available: {rows[0]['uniprot_pos']}-{rows[-1]['uniprot_pos']}")
