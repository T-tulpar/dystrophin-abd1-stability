#!/usr/bin/env python3
"""
e01_esm_llr.py — ESM-2 masked-marginal log-likelihood ratios over the ABD1 space.

WHY THIS EXISTS
  Rosetta and ThermoMPNN both featurize the same 9D58 chain A backbone, so their
  agreement (rho = 0.738) is partly a shared-input effect.  ESM-2 sees sequence
  only.  This is the structure-free arm the tool set requires.

METHOD
  For every position i: mask that position, one forward pass, read the logits at
  i.  LLR(alt) = logit(alt) - logit(wt).  Twenty forward passes would be enough
  only if positions were independent, which they are not; masking one position
  at a time is the standard masked-marginal scheme.  232 passes cover the whole
  232 x 19 space.

SIGN
  Positive LLR = model finds the mutant MORE likely than wild type = tolerated.
  Negative LLR = disfavoured = deleterious.
  Project convention is positive = destabilizing, so
      ddg           = -LLR
      ddg_stability =  LLR
  Verified on the seven literature variants before anything is written.

SEQUENCE
  Taken from structures/9D58_chainA.pdb.  Position 188 is SER in the construct
  (C188S); patched back to CYS so the model scores wild-type dystrophin.  188 is
  excluded from the output in any case.

Reads
  structures/9D58_chainA.pdb
Writes
  out/esm/ddg_esm.csv
  out/esm/e01_report.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA20 = "ACDEFGHIKLMNPQRSTVWY"

LITERATURE_SUBS = [
    (18, "K", "N", "K18N"),
    (54, "L", "R", "L54R"),
    (165, "D", "V", "D165V"),
    (168, "A", "D", "A168D"),
    (171, "A", "P", "A171P"),
    (172, "L", "H", "L172H"),
    (231, "Y", "N", "Y231N"),
]

EXCLUDED_UNIPROT = 188
EXPECTED_SPACE = 4389


def read_chain(pdb_path: Path, chain: str):
    residues, seen = [], set()
    with open(pdb_path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            if line[21] != chain:
                continue
            resnum = int(line[22:26])
            icode = line[26].strip()
            if (resnum, icode) in seen:
                continue
            seen.add((resnum, icode))
            res3 = line[17:20].strip()
            if res3 not in AA3:
                raise SystemExit(f"unknown residue {res3!r} at {resnum}")
            residues.append((resnum, AA3[res3]))
    return residues


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pdb", type=Path, default=Path("structures/9D58_chainA.pdb"))
    ap.add_argument("--chain", default="A")
    ap.add_argument("--out-dir", type=Path, default=Path("out/esm"))
    ap.add_argument("--pdb-offset", type=int, default=2)
    ap.add_argument("--model", default="esm2_t33_650M_UR50D",
                    help="esm2_t33_650M_UR50D or esm2_t36_3B_UR50D")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    # ---------------------------------------------------------------- sequence
    residues = read_chain(args.pdb, args.chain)
    seq = [aa for _, aa in residues]
    say(f"[pdb] {len(residues)} residues, PDB {residues[0][0]}..{residues[-1][0]}")

    patch_idx = [i for i, (num, _) in enumerate(residues)
                 if num - args.pdb_offset == EXCLUDED_UNIPROT]
    if len(patch_idx) != 1:
        say(f"!! could not locate UniProt {EXCLUDED_UNIPROT} unambiguously")
        return 1
    patch_idx = patch_idx[0]
    if seq[patch_idx] == "S":
        seq[patch_idx] = "C"
        say(f"[seq] position {EXCLUDED_UNIPROT} patched S -> C (C188S construct)")
    seq = "".join(seq)
    say(f"[seq] {seq[:20]}...{seq[-10:]}  (len {len(seq)})")

    # ------------------------------------------------------------------- model
    import esm

    say(f"[model] loading {args.model} (first run downloads ~2.5 GB)")
    loader = getattr(esm.pretrained, args.model)
    model, alphabet = loader()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    say(f"[model] running on {device}")

    batch_converter = alphabet.get_batch_converter()
    _, _, tokens = batch_converter([("abd1", seq)])
    tokens = tokens.to(device)
    mask_idx = alphabet.mask_idx
    tok = alphabet.tok_to_idx

    rows = []
    with torch.no_grad():
        for i, wt in enumerate(seq):
            masked = tokens.clone()
            masked[0, i + 1] = mask_idx
            logits = model(masked)["logits"][0, i + 1]
            base = logits[tok[wt]].item()
            for alt in AA20:
                if alt == wt:
                    continue
                rows.append({
                    "pdb_resnum": residues[i][0],
                    "uniprot_pos": residues[i][0] - args.pdb_offset,
                    "wt": wt,
                    "alt": alt,
                    "llr": logits[tok[alt]].item() - base,
                })
            if (i + 1) % 50 == 0:
                print(f"    {i + 1}/{len(seq)} positions")

    df = pd.DataFrame(rows)
    say(f"[raw] {len(df)} predictions over {df['uniprot_pos'].nunique()} positions")

    n188 = int((df["uniprot_pos"] == EXCLUDED_UNIPROT).sum())
    df = df[df["uniprot_pos"] != EXCLUDED_UNIPROT].copy()
    say(f"[filter] dropped {n188} substitutions at UniProt {EXCLUDED_UNIPROT}")

    per_pos = df.groupby("uniprot_pos").size()
    if (per_pos != 19).any():
        say("!! positions without 19 substitutions:")
        for p, n in per_pos[per_pos != 19].items():
            say(f"        UniProt {int(p)}: {n}")
    if len(df) != EXPECTED_SPACE:
        say(f"!! WARNING: expected {EXPECTED_SPACE} rows, got {len(df)}")

    # ------------------------------------------------- sign verification
    say()
    say("[sign] the seven characterized substitutions (LLR; negative = deleterious):")
    vals = {}
    for upos, wt, alt, name in LITERATURE_SUBS:
        hit = df[(df["uniprot_pos"] == upos) & (df["wt"] == wt) & (df["alt"] == alt)]
        if len(hit) != 1:
            say(f"  {name:<6} NOT FOUND")
            continue
        v = float(hit["llr"].iloc[0])
        vals[name] = v
        say(f"  {name:<6} UniProt {upos:>4}  LLR {v:+.3f}")

    if len(vals) != 7:
        say("!! ABORT: could not locate all seven literature substitutions.")
        return 1
    if all(v < 0 for v in vals.values()):
        say("[sign] VERDICT: 7/7 negative -> negative LLR means deleterious. "
            "ddg = -LLR.")
    elif all(v > 0 for v in vals.values()):
        say("[sign] VERDICT: 7/7 positive -> positive LLR means deleterious. "
            "ddg = LLR.")
    else:
        say("!! ABORT: the seven substitutions do not share a sign.  ESM-2 does")
        say("!! not rank these as uniformly deleterious; do not apply a sign flip.")
        df.to_csv(args.out_dir / "ddg_esm_unsigned.csv", index=False)
        return 1

    worst = min(vals, key=vals.get)
    say(f"[sign] most deleterious by LLR: {worst} ({vals[worst]:+.3f})")
    if worst != "A171P":
        say("!! NOTE: A171P is not the most deleterious by ESM-2.  Report it.")
        say("!! This is expected for a sequence-only model: A171P is a backbone")
        say("!! problem, and ESM-2 sees no backbone.")

    # ------------------------------------------------------------------ output
    df["ddg"] = -df["llr"]
    df["ddg_stability"] = df["llr"]
    out = df[["pdb_resnum", "uniprot_pos", "wt", "alt", "llr",
              "ddg", "ddg_stability"]].sort_values(["uniprot_pos", "alt"])

    out_path = args.out_dir / "ddg_esm.csv"
    out.to_csv(out_path, index=False)

    say()
    say(f"[out] {out_path}: {len(out)} rows over {out['uniprot_pos'].nunique()} positions")
    say(f"      llr: min {out['llr'].min():+.3f}  median {out['llr'].median():+.3f}  "
        f"max {out['llr'].max():+.3f}")
    say("      ddg: positive = destabilizing (project convention)")

    (args.out_dir / "e01_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
