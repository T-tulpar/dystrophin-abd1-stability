#!/usr/bin/env python
"""Probe PyRosetta: version, score functions, ddG mover API, and structure numbering.

Class names in pyrosetta.rosetta.protocols.ddg differ between releases in their
capitalisation (CartesianDdg vs CartesianDDG), so they are discovered
case-insensitively instead of being hard-coded.
"""
import pathlib
import sys

import pyrosetta
from pyrosetta import pose_from_pdb
from pyrosetta.rosetta.core.scoring import ScoreFunctionFactory

ROOT = pathlib.Path(__file__).resolve().parent.parent
PDB = ROOT / "structures" / "9D58_chainA.pdb"

print("=" * 72)
pyrosetta.init(extra_options="-mute all")

# ---------- score functions ----------
print("\n--- score functions ---")
for name in ("ref2015_cart", "ref2015", "beta_nov16_cart"):
    try:
        ScoreFunctionFactory.create_score_function(name)
        print(f"  OK      {name}")
    except Exception as e:                               # noqa: BLE001
        print(f"  MISSING {name}  ({str(e)[:60]})")

# ---------- ddG mover API ----------
print("\n--- pyrosetta.rosetta.protocols.ddg ---")
import pyrosetta.rosetta.protocols.ddg as ddgmod

members = [n for n in dir(ddgmod) if not n.startswith("_")]
print("  module members:", members)

candidates = [n for n in members if "ddg" in n.lower()]
print("  ddG-related   :", candidates)

for name in candidates:
    cls = getattr(ddgmod, name)
    if not isinstance(cls, type):
        continue
    print(f"\n  === {name} ===")
    print("   class doc:", (cls.__doc__ or "").replace("\n", " ")[:400])
    try:
        inst = cls()
        print("   constructed OK")
    except Exception as e:                               # noqa: BLE001
        print("   constructor failed:", e)
        continue
    for m in sorted(dir(inst)):
        if m.startswith("_"):
            continue
        attr = getattr(inst, m)
        if callable(attr):
            doc = (attr.__doc__ or "").replace("\n", " ")[:200]
            print(f"     .{m}{doc}")

# ---------- structure ----------
print("\n--- structure ---")
if not PDB.exists():
    sys.exit(f"missing {PDB} - run 06_make_monomer.py first")

pose = pose_from_pdb(str(PDB))
info = pose.pdb_info()
seq = pose.sequence()

print(f"  residues : {pose.total_residue()}")
print(f"  sequence : {seq[:30]}...")
print(f"  pose 1 -> chain {info.chain(1)} PDB {info.number(1)}")
for pdb_num, expect in ((56, "L"), (233, "Y")):
    p = info.pdb2pose("A", pdb_num)
    got = seq[p - 1] if p else "?"
    print(f"  PDB {pdb_num} -> pose {p}  expected {expect}, found {got}  "
          f"[{'OK' if got == expect else 'MISMATCH'}]")
print("=" * 72)
