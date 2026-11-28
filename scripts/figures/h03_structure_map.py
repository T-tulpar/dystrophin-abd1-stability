#!/usr/bin/env python3
"""
h03_structure_map.py — write 9D58 chain A with per-position fragility in the
B-factor column, ready for rendering in PyMOL or ChimeraX.

This is not a plot. It produces three PDB files whose B-factor column carries the
per-position mean ddG, so any molecular viewer can colour the structure by it.

  *_thermompnn.pdb   B = mean ddG (REU), positive = destabilizing
  *_esm2.pdb         B = mean ddG (= -mean LLR)
  *_diff.pdb         B = z(ThermoMPNN) - z(ESM-2), centred on 0

The diff file is the interesting one: it shows where the two methods disagree,
which a per-position profile cannot show as clearly.

Positions without a value (188, the C188S construct) get B = 0 in all three files.

Reads
  structures/9D58_chainA.pdb
  out/thermompnn/ddg_saturation.csv
  out/esm/ddg_esm.csv
Writes
  out/figures/9D58_chainA_thermompnn.pdb
  out/figures/9D58_chainA_esm2.pdb
  out/figures/9D58_chainA_diff.pdb
  out/figures/h03_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POS_MIN, POS_MAX = 11, 242
CHAIN = "A"


def per_position(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    return df.groupby("uniprot_pos")["ddg"].mean()


def rewrite_b(pdb_in: Path, pdb_out: Path, values: dict[int, float],
              chain: str = CHAIN) -> int:
    """Rewrite the B-factor column (cols 61-66) for one chain. Returns atom count."""
    n = 0
    out_lines = []
    with open(pdb_in) as fh:
        for line in fh:
            if line.startswith(("ATOM", "HETATM")) and line[21] == chain:
                resnum = int(line[22:26])
                v = values.get(resnum, 0.0)
                line = line[:60] + f"{v:6.2f}" + line[66:]
                n += 1
            out_lines.append(line)
    pdb_out.write_text("".join(out_lines))
    return n


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pdb", type=Path, default=Path("structures/9D58_chainA.pdb"))
    ap.add_argument("--tm", type=Path, default=Path("out/thermompnn/ddg_saturation.csv"))
    ap.add_argument("--esm", type=Path, default=Path("out/esm/ddg_esm.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    ap.add_argument("--offset", type=int, default=2,
                    help="PDB = UniProt + this")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    tm = per_position(args.tm)
    esm = per_position(args.esm)

    say("=" * 70)
    say("STRUCTURE MAP")
    say("=" * 70)
    say(f"ThermoMPNN {len(tm)} positions, ESM-2 {len(esm)} positions")

    # z-scores over the modelled positions, so the two scales become one
    z_tm = (tm - tm.mean()) / tm.std()
    z_esm = (esm - esm.mean()) / esm.std()
    diff = (z_tm - z_esm).dropna()

    def to_pdb(values: pd.Series) -> dict[int, float]:
        return {int(u) + args.offset: float(v) for u, v in values.items()}

    sets = [
        ("9D58_chainA_thermompnn.pdb", tm, "ThermoMPNN mean ddG (REU)"),
        ("9D58_chainA_esm2.pdb", esm, "ESM-2 mean ddG (-mean LLR)"),
        ("9D58_chainA_diff.pdb", diff, "z(ThermoMPNN) - z(ESM-2)"),
    ]

    say()
    for fname, values, label in sets:
        out = args.out_dir / fname
        n = rewrite_b(args.pdb, out, to_pdb(values))
        lo, hi = float(values.min()), float(values.max())
        say(f"[write] {fname}")
        say(f"        {n} atoms, {label}")
        say(f"        B range {lo:+.3f} .. {hi:+.3f}  (centre {(lo + hi) / 2:+.3f})")

    say()
    say("PyMOL, one line each:")
    say("  load out/figures/9D58_chainA_thermompnn.pdb, tm")
    say("  spectrum b, blue_white_red, tm, minimum=0.0, maximum=3.0")
    say("")
    say("  load out/figures/9D58_chainA_esm2.pdb, esm")
    say("  spectrum b, blue_white_red, esm, minimum=0.5, maximum=2.5")
    say("")
    say("  load out/figures/9D58_chainA_diff.pdb, dif")
    say("  spectrum b, blue_white_red, dif, minimum=-2.0, maximum=2.0")
    say("")
    say("Adjust the minimum/maximum to the printed B range if the colouring looks flat.")
    say("For the diff file, keep the range symmetric or the divergence reads wrong.")

    (args.out_dir / "h03_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
