#!/usr/bin/env python
"""Diagnose why the Rosetta total energy is implausibly small.

Prints the atom content of the pose and a full per-term energy breakdown for both
ref2015 and ref2015_cart, so an incomplete structure and a broken score function can
be told apart.
"""
import pathlib

import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory

ROOT = pathlib.Path(__file__).resolve().parent.parent
PDB = ROOT / "structures" / "9D58_chainA.pdb"

pyrosetta.init(extra_options="-mute all")
pose = pose_from_pdb(str(PDB))

print("=" * 66)
print(f"residues : {pose.total_residue()}")
print(f"atoms    : {pose.total_atoms()}")

for idx in (1, 44, 221):
    r = pose.residue(idx)
    names = [r.atom_name(i) for i in range(1, r.natoms() + 1)]
    print(f"pose {idx:>3} ({r.name3()}) : {r.natoms()} atoms -> {names}")

for label in ("ref2015", "ref2015_cart"):
    sfxn = ScoreFunctionFactory.create_score_function(label)
    print("\n" + "=" * 66)
    print(f"score function: {label}   total = {sfxn(pose):.2f}")
    sfxn.show(pose)

print("=" * 66)
