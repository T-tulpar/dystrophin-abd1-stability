#!/usr/bin/env python
"""Extract a clean 9D58 chain A monomer for all downstream tools.

Drops other chains, waters, heteroatoms, hydrogens and altlocs other than A.
Keeps the original PDB numbering so the UniProt->PDB offset (-2) still applies.

Hydrogens are detected by atom NAME as well as by element, because Biopython leaves
atom.element empty for some PDB files - relying on the element alone silently keeps
every hydrogen and corrupts Rosetta atom typing downstream.
"""
import pathlib

from Bio.Data.PDBData import protein_letters_3to1 as T2O_STD
from Bio.Data.PDBData import protein_letters_3to1_extended as T2O_EXT
from Bio.PDB import PDBIO, PDBParser, Select

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "structures" / "9D58.pdb"
DST = ROOT / "structures" / "9D58_chainA.pdb"

HEAVY_EXPECTED_MIN = 1500


def res3to1(name):
    n = name.strip()
    return (T2O_EXT.get(n.upper())
            or T2O_EXT.get(n.capitalize())
            or T2O_STD.get(n.upper())
            or T2O_STD.get(n.capitalize())
            or "X")


def is_hydrogen(atom):
    element = (atom.element or "").strip().upper()
    if element == "H":
        return True
    if element:                       # a real element is known and it is not H
        return False
    name = atom.get_name().strip()    # fall back to the name, e.g. "1HD1", "HA"
    return name.lstrip("0123456789").upper().startswith("H")


class ChainAOnly(Select):
    def accept_chain(self, chain):
        return chain.id == "A"

    def accept_residue(self, residue):
        return residue.id[0] == " "            # ATOM records only

    def accept_atom(self, atom):
        alt = atom.get_altloc()
        if alt not in (" ", "A"):
            return False
        if is_hydrogen(atom):
            return False
        atom.set_altloc(" ")
        return True


parser = PDBParser(QUIET=True)
structure = parser.get_structure("9d58", str(SRC))

n_chains = len(list(structure[0]))
n_res = sum(1 for c in structure[0] for r in c if r.id[0] == " ")
n_wat = sum(1 for c in structure[0] for r in c if r.id[0] == "W")
n_het = sum(1 for c in structure[0] for r in c if r.id[0] not in (" ", "W"))
n_atoms_src = sum(1 for _ in structure.get_atoms())

io = PDBIO()
io.set_structure(structure)
io.save(str(DST), ChainAOnly())

clean = parser.get_structure("clean", str(DST))[0]
clean_chain = next(iter(clean))
clean_res = [r for r in clean_chain if r.id[0] == " "]
n_atoms_clean = sum(1 for _ in clean.get_atoms())
n_h_clean = sum(1 for a in clean.get_atoms() if is_hydrogen(a))

print(f"source : {n_chains} chains, {n_res} residues, {n_wat} waters, "
      f"{n_het} hetero, {n_atoms_src} atoms total")
print(f"written: {DST}")
print(f"         {len(clean_res)} residues, {n_atoms_clean} heavy atoms "
      f"({n_h_clean} hydrogens remaining)")

if n_h_clean:
    raise SystemExit(f"FAILED: {n_h_clean} hydrogens survived the filter")
if n_atoms_clean < HEAVY_EXPECTED_MIN:
    raise SystemExit(f"FAILED: only {n_atoms_clean} heavy atoms, expected "
                     f"> {HEAVY_EXPECTED_MIN}")

res = clean_chain[23]                  # PDB 36, a leucine-free check is fine
sample = [r for r in clean_res if r.id[1] == 56]
if sample:
    r = sample[0]
    print(f"sanity : PDB 56 = {res3to1(r.resname)} with atoms "
          f"{[a.get_name() for a in r]}")
print("OK")
