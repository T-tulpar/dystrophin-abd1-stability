#!/usr/bin/env python
"""Build the master mutation tables for the domain-wide ddG landscape.

Outputs
  out/mut_saturation.txt      every modeled position x 18 substitutions
  out/variant_annotations.csv ClinVar ABD1 variants + the literature panel

Safety checks
  * positions missing from the structure are skipped
  * position 188 is skipped (the 9D58 construct carries C188S)
  * the wild-type residue is compared against the structure; mismatches are
    reported and skipped rather than silently modelled
"""
import csv
import pathlib
import sys

from Bio.Data.PDBData import protein_letters_3to1 as T2O_STD
from Bio.Data.PDBData import protein_letters_3to1_extended as T2O_EXT
from Bio.PDB import PDBParser

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
STRUCT = ROOT / "structures" / "9D58_chainA.pdb"

AA = "ACDEFGHIKLMNPQRSTVWY"
SKIP_POSITIONS = {188}          # C188S in the 9D58 construct
KNOWN_LITERATURE = {("K", 18, "N"), ("L", 54, "R"), ("D", 165, "V"),
                    ("A", 168, "D"), ("A", 171, "P"), ("L", 172, "H"),
                    ("Y", 231, "N")}


def res3to1(name):
    """3-letter -> 1-letter, robust to both Biopython dict key conventions."""
    n = name.strip()
    return (T2O_EXT.get(n.upper())
            or T2O_EXT.get(n.capitalize())
            or T2O_STD.get(n.upper())
            or T2O_STD.get(n.capitalize())
            or "X")


# ---------- structure residues and numbering ----------
model = PDBParser(QUIET=True).get_structure("m", str(STRUCT))[0]
chain = next(iter(model))
res_of = {r.id[1]: res3to1(r.resname) for r in chain if r.id[0] == " "}

if not res_of:
    sys.exit(f"no protein residues found in {STRUCT} - run 06_make_monomer.py first")
if all(v == "X" for v in res_of.values()):
    sys.exit("every residue mapped to 'X' - 3->1 conversion is broken, stopping")

first = sorted(res_of)[:3]
print("sanity check:", ", ".join(f"PDB {p}={res_of[p]}" for p in first))

ann = {int(r["pdb_resnum"]): r
       for r in csv.DictReader((OUT / "9d58_residue_annotations.csv").open())}
pdb2uni = {p: int(a["uniprot_pos"]) for p, a in ann.items()}
uni2pdb = {v: k for k, v in pdb2uni.items()}

modeled = sorted(p for p in res_of
                 if p in pdb2uni and p not in SKIP_POSITIONS and res_of[p] in AA)
print(f"modeled positions usable: {len(modeled)} (skipped {sorted(SKIP_POSITIONS)})")
if not modeled:
    sys.exit("no usable positions - stopping")

# ---------- 1. saturation table ----------
sat_rows = []
for p in modeled:
    wt = res_of[p]
    for alt in AA:
        if alt == wt:
            continue
        sat_rows.append({"pdb_resnum": p, "uniprot_pos": pdb2uni[p],
                         "wt": wt, "alt": alt})

with (OUT / "mut_saturation.txt").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["pdb_resnum", "uniprot_pos", "wt", "alt"])
    w.writeheader()
    w.writerows(sat_rows)
print(f"mut_saturation.txt: {len(sat_rows)} substitutions")

# ---------- 2. annotated variant table ----------
src = [c for c in sorted(OUT.glob("candidates_*.csv"))
       if not c.stem.endswith("_lit")][-1]
print(f"clinical source: {src.name}")

variants = {}
for r in csv.DictReader(src.open()):
    upos = int(r["pos"])
    key = (r["wt"], upos, r["alt"])
    variants[key] = {
        "wt": r["wt"], "uniprot_pos": upos, "alt": r["alt"],
        "hgvs_p": r["hgvs_p"],
        "source": "literature+clinvar" if key in KNOWN_LITERATURE else "clinvar",
        "clinvar_sig": r.get("clinvar_sig", ""),
        "clinvar_stars": r.get("clinvar_stars", ""),
        "n_submitters": r.get("n_submitters", ""),
        "known_panel": "YES" if key in KNOWN_LITERATURE else "",
    }

for wt, upos, alt in KNOWN_LITERATURE:
    key = (wt, upos, alt)
    if key not in variants:
        variants[key] = {"wt": wt, "uniprot_pos": upos, "alt": alt,
                         "hgvs_p": f"p.{wt}{upos}{alt}", "source": "literature",
                         "clinvar_sig": "", "clinvar_stars": "",
                         "n_submitters": "", "known_panel": "YES"}
        print(f"  added from literature (absent from ClinVar): p.{wt}{upos}{alt}")

rows, skipped = [], 0
for v in variants.values():
    p = uni2pdb.get(v["uniprot_pos"])
    if p is None:
        skipped += 1
        print(f"  skip {v['hgvs_p']}: position not modeled in 9D58")
        continue
    if p in SKIP_POSITIONS:
        skipped += 1
        print(f"  skip {v['hgvs_p']}: construct carries C188S at this site")
        continue
    if res_of.get(p) != v["wt"]:
        skipped += 1
        print(f"  skip {v['hgvs_p']}: structure has {res_of.get(p)} at PDB {p}, "
              f"reference has {v['wt']}")
        continue
    v["pdb_resnum"] = p
    rows.append(v)

if not rows:
    sys.exit("no variants survived the safety checks - investigate before continuing")

rows.sort(key=lambda d: (d["uniprot_pos"], d["alt"]))
out = OUT / "variant_annotations.csv"
with out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"\nwrote {out}: {len(rows)} variants ({skipped} skipped)")
print(f"  pathogenic/likely pathogenic: "
      f"{sum('athogenic' in (r['clinvar_sig'] or '') for r in rows)}")
print(f"  known literature panel      : "
      f"{sum(r['known_panel'] == 'YES' for r in rows)}")
