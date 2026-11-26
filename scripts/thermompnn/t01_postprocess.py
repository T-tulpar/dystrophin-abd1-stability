#!/usr/bin/env python3
"""
t01_postprocess.py (v3) — ThermoMPNN site-saturation output -> project schema.

CHANGE FROM v2: the output is now driven by the ThermoMPNN raw file, NOT by
out/mut_saturation.txt.  That file contains position 188 (as the C188S serine)
and is therefore missing one modelled position; merging against it silently
dropped 19 real predictions.  The raw output covers all 232 modelled positions,
so the correct 231 x 19 = 4,389 space is obtained by dropping self-mutations
and position 188 -- no merge required.  mut_saturation.txt is now only a
cross-check, and any disagreement is reported as an ERROR.

Reads
  out/thermompnn/ThermoMPNN_inference_9D58_chainA.csv   ThermoMPNN raw output
  structures/9D58_chainA.pdb                            numbering authority
  out/mut_saturation.txt                                cross-check only

Writes
  out/thermompnn/ddg_saturation.csv
  out/thermompnn/t01_report.txt
  out/thermompnn/t01_space_disagreement.csv   (only if the cross-check fails)

Numbering
  ThermoMPNN's `position` column is a 0-BASED INDEX into the parsed chain.
      pdb_resnum  = residues[position][0]
      uniprot_pos = pdb_resnum - pdb_offset          (pdb_offset = 2 for 9D58)

Sign
  ddg            positive = destabilizing   (Rosetta convention, project standard)
  ddg_stability  negative = destabilizing   (ML convention, = -ddg)
  Decided from the SEVEN specific literature substitutions, not from a pooled panel.

backbone_special
  Canonical definition taken from a01_clinvar_analysis.py (lines 14-16):
      wt == 'G'  OR  alt == 'P'
  NOTE: under this definition A171P, R145P and L108P ARE backbone-special and ARE
  P/LP, so the master plan's "none of them is in the P/LP class" is wrong.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}

LITERATURE_WT = {18: "K", 54: "L", 165: "D", 168: "A", 171: "A", 172: "L", 231: "Y"}

LITERATURE_SUBS = [
    (18, "K", "N", "K18N"),
    (54, "L", "R", "L54R"),
    (165, "D", "V", "D165V"),
    (168, "A", "D", "A168D"),
    (171, "A", "P", "A171P"),
    (172, "L", "H", "L172H"),
    (231, "Y", "N", "Y231N"),
]

EXPECTED_SPACE = 4389
EXCLUDED_UNIPROT = 188   # C188S construct artifact, never a variant site


def read_chain(pdb_path: Path, chain: str):
    """Ordered [(resnum, one_letter), ...] for one chain, first altloc only."""
    residues, seen = [], set()
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            if line[21] != chain:
                continue
            resnum = int(line[22:26])
            icode = line[26].strip()
            key = (resnum, icode)
            if key in seen:
                continue
            seen.add(key)
            res3 = line[17:20].strip()
            if res3 not in AA3:
                raise SystemExit(f"unknown residue name {res3!r} at {resnum}")
            residues.append((resnum, AA3[res3]))
    return residues


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--raw", type=Path,
                    default=Path("out/thermompnn/ThermoMPNN_inference_9D58_chainA.csv"))
    ap.add_argument("--pdb", type=Path, default=Path("structures/9D58_chainA.pdb"))
    ap.add_argument("--chain", default="A")
    ap.add_argument("--space", type=Path, default=Path("out/mut_saturation.txt"),
                    help="cross-check only")
    ap.add_argument("--out-dir", type=Path, default=Path("out/thermompnn"))
    ap.add_argument("--pdb-offset", type=int, default=2)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    def finish(code: int) -> int:
        (args.out_dir / "t01_report.txt").write_text("\n".join(report) + "\n")
        return code

    # ---------------------------------------------------------------- structure
    residues = read_chain(args.pdb, args.chain)
    say(f"[pdb] {args.pdb} chain {args.chain}: {len(residues)} residues, "
        f"PDB {residues[0][0]}..{residues[-1][0]}")
    if len(residues) != 232:
        say(f"!! WARNING: expected 232 residues, got {len(residues)}")

    # ---------------------------------------------------------------- raw output
    raw = pd.read_csv(args.raw)
    raw.columns = [c.strip() for c in raw.columns]
    need = {"ddG_pred", "position", "wildtype", "mutation"}
    missing_cols = need - set(raw.columns)
    if missing_cols:
        raise SystemExit(f"raw lacks columns {sorted(missing_cols)}; has {list(raw.columns)}")

    raw["position"] = raw["position"].astype(int)
    raw["wildtype"] = raw["wildtype"].str.strip()
    raw["mutation"] = raw["mutation"].str.strip()
    say(f"[raw] {args.raw}: {len(raw)} rows, {raw['position'].nunique()} positions")

    # ------------------------------------------------- numbering verification
    bad = sum(
        1 for pos, wt in zip(raw["position"], raw["wildtype"])
        if not (0 <= pos < len(residues)) or residues[pos][1] != wt
    )
    say(f"[check] index->residue wild-type letters: {len(raw) - bad}/{len(raw)} match")
    if bad:
        say("!! ABORT: `position` is not a 0-based index into this chain.")
        return finish(1)

    # ------------------------------------------------------- literature anchors
    say()
    say("[anchors] seven literature positions")
    idx_of = {resnum - args.pdb_offset: i for i, (resnum, _) in enumerate(residues)}
    for upos, expected in sorted(LITERATURE_WT.items()):
        i = idx_of.get(upos)
        if i is None:
            say(f"  UniProt {upos:>4}  NOT MODELLED")
            continue
        got = residues[i][1]
        say(f"  UniProt {upos:>4}  index {i:>3}  PDB {residues[i][0]:>3}  "
            f"WT {got} (expected {expected})  {'ok' if got == expected else '!! MISMATCH'}")
        if got != expected:
            say("!! ABORT: numbering offset is wrong.")
            return finish(1)

    # ------------------------------------------------------------ remap + clean
    raw["pdb_resnum"] = [residues[p][0] for p in raw["position"]]
    raw["uniprot_pos"] = raw["pdb_resnum"] - args.pdb_offset
    raw = raw.rename(columns={"wildtype": "wt", "mutation": "alt"})

    say()
    n_self = int((raw["wt"] == raw["alt"]).sum())
    raw = raw[raw["wt"] != raw["alt"]].copy()
    say(f"[filter] dropped {n_self} self-mutations (wt == alt)")

    n188 = int((raw["uniprot_pos"] == EXCLUDED_UNIPROT).sum())
    raw = raw[raw["uniprot_pos"] != EXCLUDED_UNIPROT].copy()
    say(f"[filter] dropped {n188} substitutions at UniProt {EXCLUDED_UNIPROT} (C188S)")

    dup = int(raw.duplicated(subset=["uniprot_pos", "wt", "alt"]).sum())
    if dup:
        say(f"!! {dup} duplicate (uniprot_pos, wt, alt) rows")
        raw = raw.drop_duplicates(subset=["uniprot_pos", "wt", "alt"], keep="first")

    # ------------------------------------------------------- structural checks
    per_pos = raw.groupby("uniprot_pos").size()
    odd = per_pos[per_pos != 19]
    say()
    say(f"[space] built from raw: {len(raw)} rows over {raw['uniprot_pos'].nunique()} positions")
    if odd.empty:
        say("        every position carries exactly 19 substitutions")
    else:
        say("!! positions without 19 substitutions:")
        for p, n in odd.items():
            say(f"        UniProt {int(p)}: {n} rows")
    if len(raw) != EXPECTED_SPACE:
        say(f"!! WARNING: expected {EXPECTED_SPACE} rows, got {len(raw)}")

    # ------------------------------------------------- cross-check vs the file
    if args.space.exists():
        space = pd.read_csv(args.space, sep=None, engine="python")
        space.columns = [c.strip() for c in space.columns]
        ren = {"wildtype": "wt", "mutation": "alt", "position": "uniprot_pos"}
        space = space.rename(columns={k: v for k, v in ren.items() if k in space.columns})

        say()
        say(f"[xref] {args.space}: {len(space)} rows over {space['uniprot_pos'].nunique()} positions")
        only_out = sorted(set(raw["uniprot_pos"]) - set(space["uniprot_pos"]))
        only_file = sorted(set(space["uniprot_pos"]) - set(raw["uniprot_pos"]))
        if only_out:
            say(f"        positions predicted but absent from the file: {only_out}")
        if only_file:
            say(f"        positions in the file but not predictable:    {only_file}")

        key = ["uniprot_pos", "wt", "alt"]
        a = raw[key].assign(_in_raw=True)
        b = space[key].assign(_in_file=True)
        dis = a.merge(b, on=key, how="outer")
        dis = dis[dis["_in_raw"].isna() | dis["_in_file"].isna()]
        if len(dis):
            dis.to_csv(args.out_dir / "t01_space_disagreement.csv", index=False)
            say(f"!! {len(dis)} (position, wt, alt) triples disagree -> "
                f"out/thermompnn/t01_space_disagreement.csv")
        else:
            say("        no per-triple disagreement")
        say("        NOTE: mut_saturation.txt is a cross-check, not the driver.")

    # ------------------------------------------------- sign convention (empirical)
    say()
    say("[sign] the seven characterized substitutions (all experimentally destabilizing):")
    vals = {}
    for upos, wt, alt, name in LITERATURE_SUBS:
        hit = raw[(raw["uniprot_pos"] == upos) & (raw["wt"] == wt) & (raw["alt"] == alt)]
        if len(hit) != 1:
            say(f"  {name:<6} NOT FOUND ({len(hit)} rows)")
            continue
        v = float(hit["ddG_pred"].iloc[0])
        vals[name] = v
        say(f"  {name:<6} UniProt {upos:>4}  ddG_pred {v:+.3f}")

    if len(vals) != 7:
        say("!! ABORT: could not locate all seven literature substitutions.")
        return finish(1)

    if all(v > 0 for v in vals.values()):
        neg_is_destab = False
        say("[sign] VERDICT: 7/7 positive -> POSITIVE ddG_pred means destabilizing.")
    elif all(v < 0 for v in vals.values()):
        neg_is_destab = True
        say("[sign] VERDICT: 7/7 negative -> NEGATIVE ddG_pred means destabilizing.")
    else:
        say("!! ABORT: the seven substitutions do not share a sign.")
        return finish(1)

    extreme = max(vals, key=lambda k: abs(vals[k]))
    if extreme != "A171P":
        say(f"!! NOTE: A171P is not the largest magnitude ({extreme} is).  Report it.")

    # ------------------------------------------------------------------ output
    raw["ddg_thermompnn_raw"] = raw["ddG_pred"]
    raw["ddg"] = -raw["ddG_pred"] if neg_is_destab else raw["ddG_pred"]
    raw["ddg_stability"] = -raw["ddg"]
    raw["backbone_special"] = (raw["wt"] == "G") | (raw["alt"] == "P")

    out = raw[[
        "pdb_resnum", "uniprot_pos", "wt", "alt",
        "ddg", "ddg_stability", "ddg_thermompnn_raw", "backbone_special",
    ]].sort_values(["uniprot_pos", "alt"]).reset_index(drop=True)

    out_path = args.out_dir / "ddg_saturation.csv"
    out.to_csv(out_path, index=False)

    n_gly = int((out["wt"] == "G").sum())
    n_pro = int(((out["alt"] == "P") & (out["wt"] != "G")).sum())

    say()
    say(f"[out] {out_path}: {len(out)} rows over {out['uniprot_pos'].nunique()} positions")
    say(f"      ddg: min {out['ddg'].min():+.3f}  median {out['ddg'].median():+.3f}  "
        f"max {out['ddg'].max():+.3f}   (positive = destabilizing)")
    say(f"      backbone_special (wt==G or alt==P): {int(out['backbone_special'].sum())} rows "
        f"= {n_gly} Gly->X + {n_pro} X->P")
    say("      (for the 253 clinical variants a01 will report its own count;")
    say("       the master plan's '30/253' must be reconciled with this definition)")

    return finish(0)


if __name__ == "__main__":
    sys.exit(main())
