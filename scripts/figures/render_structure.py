#!/usr/bin/env python3
"""
render_structure.py — ABD1 destabilization map, colour by ThermoMPNN, intact ribbon.

COLOUR
  blue -> white -> red across the observed min..max of the per-position mean ddG.
  Blue means "least destabilising position in this domain", NOT "stabilising". The
  scale is relative to the domain because the per-position means are one-sided.

REGIONS
  CH1/CH2 boundaries have NOT been derived from an authoritative annotation (master
  plan §12 item 7). The only documented landmark is the Gln134-Asn137 linker, which
  melts into a turn in the closed state (Streeter 2025). Buckets are therefore defined
  on that linker alone and the report says so. Any statement finer than "N-terminal of
  the linker" would be invented.

  The seven literature variants are reported by bucket, and the top-20 most fragile
  positions are counted per bucket, so the clustering question is answered with numbers
  rather than by eye.

Reads
  structures/9D58_chainA.pdb
  out/thermompnn/ddg_saturation.csv
Writes
  out/figures/render_thermompnn.pdb
  out/figures/render_structure.cxc
  out/figures/render_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
       "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
       "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
       "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

LITERATURE = {18: ("K18N", "K"), 54: ("L54R", "L"),
              165: ("D165V", "D"), 168: ("A168D", "A"),
              171: ("A171P", "A"), 172: ("L172H", "L"),
              231: ("Y231N", "Y")}

MARKER = "#1f3b73"
LINKER = (134, 137)
TOP_N = 20


def region(upos: int) -> str:
    if upos < LINKER[0]:
        return "N of linker"
    if upos <= LINKER[1]:
        return "linker"
    return "C of linker"


def read_chain(pdb_path, chain="A"):
    seq, seen = {}, set()
    for line in open(pdb_path):
        if not line.startswith("ATOM") or line[21] != chain:
            continue
        num = int(line[22:26])
        if num in seen:
            continue
        seen.add(num)
        seq[num] = AA3[line[17:20].strip()]
    return seq


def rewrite_b(pdb_in, pdb_out, values, chain="A"):
    n, lines = 0, []
    for line in open(pdb_in):
        if line.startswith(("ATOM", "HETATM")) and line[21] == chain:
            num = int(line[22:26])
            line = line[:60] + f"{values.get(num, 0.0):6.2f}" + line[66:]
            n += 1
        lines.append(line)
    Path(pdb_out).write_text("".join(lines))
    return n


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pdb", type=Path, default=Path("structures/9D58_chainA.pdb"))
    ap.add_argument("--tm", type=Path,
                    default=Path("out/thermompnn/ddg_saturation.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    ap.add_argument("--offset", type=int, default=2, help="PDB = UniProt + offset")
    args = ap.parse_args()

    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg=""):
        print(msg)
        report.append(str(msg))

    seq = read_chain(args.pdb)
    nums = sorted(seq)
    say("=" * 68)
    say("ABD1 DESTABILIZATION MAP — ThermoMPNN")
    say("=" * 68)
    say(f"[pdb] {len(nums)} residues, PDB {nums[0]}..{nums[-1]}")

    # ----------------------------------------------------------- anchors
    say()
    say("[anchors] literature positions verified against the structure")
    pdb_nums = {}
    for upos, (name, expected) in sorted(LITERATURE.items()):
        pnum = upos + args.offset
        got = seq.get(pnum)
        if got != expected:
            say(f"  {name:<6} PDB {pnum}  WT {got} (expected {expected})  !! ABORT")
            (args.out_dir / "render_report.txt").write_text("\n".join(report) + "\n")
            return 1
        pdb_nums[name] = pnum
    say(f"  7/7 verified, PDB {min(pdb_nums.values())}..{max(pdb_nums.values())}")

    # ----------------------------------------------------------- profile
    df = pd.read_csv(args.tm)
    mean = df.groupby("uniprot_pos")["ddg"].mean()
    lo, hi = float(mean.min()), float(mean.max())
    say()
    say(f"[profile] {len(mean)} positions, mean ddG over 19 substitutions")
    say(f"          range {lo:+.3f} .. {hi:+.3f}")
    say(f"          colour scale {lo:.2f} (blue) -> {hi:.2f} (red)")
    if hi - lo < 1e-6:
        say("!! ABORT: no spread.")
        return 1

    # ----------------------------------------------------------- regions
    say()
    say("=" * 68)
    say("WHERE IS THE CLUSTER?")
    say("=" * 68)
    say(f"[boundary] the only documented landmark is the Gln{LINKER[0]}-Asn{LINKER[1]}")
    say("           linker (Streeter 2025). CH1/CH2 boundaries are NOT derived, so")
    say("           nothing finer than 'N of linker' / 'C of linker' is stated here.")

    say()
    say("[literature variants]")
    for upos, (name, _) in sorted(LITERATURE.items()):
        say(f"  {name:<6} {upos:>4}   {region(upos):<13} z-rank "
            f"{float((mean < mean.get(upos)).mean()):.2f}")
    n_n = sum(1 for u in LITERATURE if region(u) == "N of linker")
    n_c = sum(1 for u in LITERATURE if region(u) == "C of linker")
    say(f"  -> {n_n} N of the linker, {n_c} C of the linker, "
        f"{7 - n_n - n_c} in the linker itself")

    span = sorted(LITERATURE)
    runs, start = [], span[0]
    for a, b in zip(span, span[1:]):
        if b - a > 10:
            runs.append((start, a))
            start = b
    runs.append((start, span[-1]))
    say()
    say("[span] grouping the seven positions by gaps larger than 10 residues:")
    for a, b in runs:
        members = [LITERATURE[u][0] for u in LITERATURE if a <= u <= b]
        say(f"  {a}-{b}: {', '.join(members)}  ({len(members)} variants, "
            f"{b - a + 1} residues)")

    top = mean.nlargest(TOP_N)
    counts = {"N of linker": 0, "linker": 0, "C of linker": 0}
    for upos in top.index:
        counts[region(int(upos))] += 1
    say()
    say(f"[top {TOP_N} fragile positions] {[int(p) for p in top.index]}")
    for k, v in counts.items():
        say(f"  {k:<13}{v:>3} of {TOP_N}")

    # ----------------------------------------------------------- PDB
    values = {int(u) + args.offset: float(v) for u, v in mean.items()}
    pdb_out = args.out_dir / "render_thermompnn.pdb"
    n = rewrite_b(args.pdb, pdb_out, values)
    say()
    say(f"[write] {pdb_out.name}  {n} atoms")

    # ----------------------------------------------------------- cxc
    sel = ",".join(str(pdb_nums[nm]) for nm in pdb_nums)
    cxc = [
        "# render_structure.cxc — generated by render_structure.py",
        "# blue = least destabilising position, red = most. Relative within ABD1.",
        "",
        "close session",
        f"open {pdb_out.as_posix()}",
        "",
        "set bgColor white",
        "lighting soft",
        "graphics silhouettes true",
        "hide atoms",
        "show cartoon",
        "",
        f"color byattribute bfactor palette blue:white:red range {lo:.2f},{hi:.2f}",
        "",
        f"show :{sel} atoms",
        f"style :{sel} sphere",
        f"color :{sel} {MARKER}",
        "",
        "# labels: comment out if they clutter",
    ]
    for name, pnum in sorted(pdb_nums.items(), key=lambda kv: kv[1]):
        cxc.append(f'label :{pnum} residues text "{name}"')
    cxc += [
        "",
        "view",
        "",
        f"# save {(args.out_dir / 'abd1_map.png').as_posix()} "
        f"width 1600 height 1400 supersample 3",
        "",
        "# if the spheres hide inside the ribbon, uncomment ONE:",
        "# transparency #1 40",
        "# transparency #1 55",
    ]

    out_cxc = args.out_dir / "render_structure.cxc"
    out_cxc.write_text("\n".join(cxc) + "\n")

    say()
    say(f"[out] {out_cxc}")
    say(f"[use] chimerax {out_cxc.as_posix()}")
    (args.out_dir / "render_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
