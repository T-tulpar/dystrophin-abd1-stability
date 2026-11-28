#!/usr/bin/env python3
"""
h08_structure_figure.py — the structure figure, built goal-first.

THE SENTENCE THIS FIGURE MUST PROVE
  Position-level version (A):  "the domain has fragile regions, and both methods agree
                                on where they are."
  Variant-level version (C):   "the known disease variants sit in those regions."

  C was tested with the per-position MEAN and failed: 4/7 and 5/7 of the literature
  variants landed in the top quartile of positions. The mean over 19 substitutions
  dilutes a single severe substitution. This version can switch the per-position
  statistic to MAX, which asks a different and weaker question: "can a severe
  substitution happen here at all?"

TWO TESTS, TWO DIFFERENT UNITS
  variant-level   where the literature variant's OWN ddG sits among all 4,389
                  substitutions. This is the claim that matters and it does not depend
                  on any per-position statistic.
  position-level  where its position sits among the 231 positions, using the chosen
                  statistic. Used for the colour map.

  A CAVEAT ON MAX: the variant being tested is one of the 19 substitutions that
  contribute to its own position's maximum, so a max-based position test is partly
  self-fulfilling. The variant-level test does not have this problem. Quote the
  variant-level number.

Reads
  structures/9D58_chainA.pdb
  out/thermompnn/ddg_saturation.csv
  out/esm/ddg_esm.csv
Writes
  out/figures/render_{tm,esm2}_{stat}.pdb
  out/figures/h08_render_{stat}.cxc
  out/figures/h08_report_{stat}.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
       "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
       "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

LITERATURE = {18: ("K18N", "K", "N"), 54: ("L54R", "L", "R"),
              165: ("D165V", "D", "V"), 168: ("A168D", "A", "D"),
              171: ("A171P", "A", "P"), 172: ("L172H", "L", "H"),
              231: ("Y231N", "Y", "N")}

MARKER_COLOUR = "#1f3b73"


def read_chain(pdb_path: Path, chain: str = "A"):
    residues, seen = [], set()
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("ATOM") or line[21] != chain:
                continue
            resnum = int(line[22:26])
            if resnum in seen:
                continue
            seen.add(resnum)
            residues.append((resnum, AA3[line[17:20].strip()]))
    return residues


def rewrite_b(pdb_in: Path, pdb_out: Path, values: dict[int, float],
              chain: str = "A") -> int:
    n = 0
    out_lines = []
    with open(pdb_in) as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")) and line[21] == chain:
                resnum = int(line[22:26])
                line = line[:60] + f"{values.get(resnum, 0.0):6.2f}" + line[66:]
                n += 1
            out_lines.append(line)
    pdb_out.write_text("".join(out_lines))
    return n


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pdb", type=Path, default=Path("structures/9D58_chainA.pdb"))
    ap.add_argument("--tm", type=Path,
                    default=Path("out/thermompnn/ddg_saturation.csv"))
    ap.add_argument("--esm", type=Path, default=Path("out/esm/ddg_esm.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    ap.add_argument("--offset", type=int, default=2, help="PDB = UniProt + offset")
    ap.add_argument("--stat", choices=["mean", "max", "median"], default="max")
    args = ap.parse_args()

    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.stat
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    residues = read_chain(args.pdb)
    by_pdb = dict(residues)
    say("=" * 72)
    say(f"STRUCTURE FIGURE — per-position statistic: {args.stat.upper()}")
    say("=" * 72)
    say(f"[pdb] {len(residues)} residues, PDB {residues[0][0]}..{residues[-1][0]}")

    say()
    say("[anchors] literature positions, PDB numbering derived then verified")
    pdb_nums: dict[str, int] = {}
    for upos, (name, expected, _alt) in sorted(LITERATURE.items()):
        pnum = upos + args.offset
        got = by_pdb.get(pnum)
        if got != expected:
            say(f"  {name:<6} PDB {pnum:>4}  WT {got} (expected {expected})  !! MISMATCH")
            (args.out_dir / f"h08_report_{tag}.txt").write_text("\n".join(report) + "\n")
            return 1
        pdb_nums[name] = pnum
    say(f"  7/7 anchors verified (PDB {min(pdb_nums.values())}..{max(pdb_nums.values())})")

    profiles: dict[str, pd.Series] = {}
    ranges: dict[str, tuple[float, float]] = {}
    frames: dict[str, pd.DataFrame] = {}
    for label, path in (("ThermoMPNN", args.tm), ("ESM-2", args.esm)):
        df = pd.read_csv(path)
        frames[label] = df
        prof = df.groupby("uniprot_pos")["ddg"].agg(args.stat)
        profiles[label] = prof
        lo, hi = float(prof.min()), float(prof.max())
        ranges[label] = (lo, hi)
        say()
        say(f"[{label}] {len(prof)} positions, statistic = {args.stat}")
        say(f"          values {lo:+.3f} .. {hi:+.3f}   "
            f"negative {int((prof < 0).sum())}/{len(prof)}")
        say(f"          colour range: {lo:.2f} -> {hi:.2f} (white -> red)")
        if hi - lo < 1e-6:
            say("!! ABORT: no spread.")
            return 1

    # ------------------------------------------------- variant-level test
    say()
    say("=" * 72)
    say("TEST 1 — variant level: where does each variant's OWN ddG sit?")
    say("         (among all 4,389 substitutions; no position statistic involved)")
    say("=" * 72)
    lit_hits = {lab: 0 for lab in profiles}
    for upos, (name, _wt, alt) in sorted(LITERATURE.items()):
        bits = []
        for lab, df in frames.items():
            row = df[(df["uniprot_pos"] == upos) & (df["alt"] == alt)]
            if len(row) != 1:
                bits.append(f"{lab} NOT FOUND")
                continue
            v = float(row["ddg"].iloc[0])
            pct = float((df["ddg"] < v).mean())
            if pct >= 0.75:
                lit_hits[lab] += 1
            bits.append(f"{lab} pct={pct:.3f} (ddg {v:+.2f})")
        say(f"  {name:<6} " + "   ".join(bits))
    say()
    for lab, n in lit_hits.items():
        say(f"       {lab:<11}{n}/7 variants in the top quartile of ALL substitutions")

    # ------------------------------------------------- position-level test
    say()
    say("=" * 72)
    say(f"TEST 2 — position level: where does each variant's POSITION sit?")
    say(f"         (statistic = {args.stat}; for max this test is partly circular)")
    say("=" * 72)
    pos_hits = {lab: 0 for lab in profiles}
    for upos, (name, _wt, _alt) in sorted(LITERATURE.items()):
        bits = []
        for lab, s in profiles.items():
            pct = float((s < s.get(upos, np.nan)).mean())
            if pct >= 0.75:
                pos_hits[lab] += 1
            bits.append(f"{lab} pct={pct:.2f}")
        say(f"  {name:<6} " + "   ".join(bits))
    say()
    for lab, n in pos_hits.items():
        say(f"       {lab:<11}{n}/7 positions in the top quartile")
    if args.stat == "max":
        say()
        say("!! The max-based position test is partly self-fulfilling: the variant being")
        say("!! tested is one of the 19 substitutions that produce its position's maximum.")
        say("!! Quote the TEST 1 numbers, not these.")

    # ------------------------------------------------------------- write PDBs
    say()
    for label, fname in (("ThermoMPNN", f"render_tm_{tag}.pdb"),
                         ("ESM-2", f"render_esm2_{tag}.pdb")):
        values = {int(u) + args.offset: float(v) for u, v in profiles[label].items()}
        n = rewrite_b(args.pdb, args.out_dir / fname, values)
        say(f"[write] {fname}  {n} atoms, B = {args.stat} ddG per position ({label})")

    # ---------------------------------------------------------------- render
    allv = ",".join(str(v) for v in sorted(pdb_nums.values()))
    cxc: list[str] = []
    cxc.append(f"# h08_render_{tag}.cxc — statistic = {args.stat}")
    cxc.append("# Sequential white->red: the values are one-sided, blue would be meaningless.")
    cxc.append("# Each panel uses its own observed range.")
    cxc.append("")
    cxc.append("close session")
    cxc.append(f"open {(args.out_dir / f'render_tm_{tag}.pdb').as_posix()}")
    cxc.append(f"open {(args.out_dir / f'render_esm2_{tag}.pdb').as_posix()}")
    cxc.append("")
    cxc.append("set bgColor white")
    cxc.append("lighting soft")
    cxc.append("graphics silhouettes true")
    cxc.append("hide atoms")
    cxc.append("show cartoon")
    cxc.append("")
    for i, label in enumerate(("ThermoMPNN", "ESM-2"), start=1):
        lo, hi = ranges[label]
        cxc.append(f"# #{i} = {label}: range {lo:.2f} -> {hi:.2f}")
        cxc.append(f"color byattribute bfactor palette white:red "
                   f"range {lo:.2f},{hi:.2f} #{i}")
    cxc.append("")
    cxc.append(f"# seven literature variants, PDB numbering: {allv}")
    for i in (1, 2):
        cxc.append(f"show #{i}:{allv} atoms")
        cxc.append(f"style #{i}:{allv} sphere")
        cxc.append(f"color #{i}:{allv} {MARKER_COLOUR}")
        cxc.append("")
    cxc.append("view")
    cxc.append("")
    cxc.append("# render one panel at a time")
    cxc.append("# hide #2 models")
    cxc.append(f"# save {(args.out_dir / f'panel_tm_{tag}.png').as_posix()} "
               f"width 1600 height 1400 supersample 3")
    cxc.append("# hide #1 models")
    cxc.append("# show #2 models")
    cxc.append(f"# save {(args.out_dir / f'panel_esm2_{tag}.png').as_posix()} "
               f"width 1600 height 1400 supersample 3")

    out_cxc = args.out_dir / f"h08_render_{tag}.cxc"
    out_cxc.write_text("\n".join(cxc) + "\n")

    say()
    say(f"[out] {out_cxc}")
    say(f"[use] chimerax {out_cxc.as_posix()}")
    (args.out_dir / f"h08_report_{tag}.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
