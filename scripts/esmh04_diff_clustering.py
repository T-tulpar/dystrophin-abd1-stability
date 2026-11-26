#!/usr/bin/env python3
"""
h04_diff_clustering.py — is the ThermoMPNN/ESM-2 disagreement localized or noise?

The diff structure map is suggestive but not evidence. This asks the question
numerically: are the residues where the two methods disagree most clustered in
3D or along the sequence, more than a random set of the same size would be?

Two permutation tests over the top-N residues by |z_diff|:
  sequence  mean pairwise |i - j| in sequence  (smaller = clustered)
  structure mean nearest-neighbour CA distance (smaller = clustered)

If neither is significant, the disagreement is unstructured and the honest
statement is "the two methods agree; the residual differences are noise".

Reads
  out/figures/h02_profile.csv
  structures/9D58_chainA.pdb
Writes
  out/figures/h04_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20240517)
N_PERM = 10000
PDB_OFFSET = 2


def ca_coords(pdb: Path, chain: str = "A") -> dict[int, np.ndarray]:
    out = {}
    for line in open(pdb):
        if not line.startswith("ATOM") or line[21] != chain:
            continue
        if line[12:16].strip() != "CA":
            continue
        out[int(line[22:26])] = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        )
    return out


def mean_pairwise_seq(idx: np.ndarray) -> float:
    if len(idx) < 2:
        return float("nan")
    d = np.abs(idx[:, None] - idx[None, :])
    return float(d[np.triu_indices(len(idx), 1)].mean())


def mean_nn_dist(coords: np.ndarray) -> float:
    if len(coords) < 2:
        return float("nan")
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(d.min(axis=1).mean())


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--profile", type=Path, default=Path("out/figures/h02_profile.csv"))
    ap.add_argument("--pdb", type=Path, default=Path("structures/9D58_chainA.pdb"))
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    args = ap.parse_args()

    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    prof = pd.read_csv(args.profile).dropna(subset=["z_diff"])
    coords = ca_coords(args.pdb)

    prof = prof[prof["uniprot_pos"].isin([u + PDB_OFFSET for u in prof["uniprot_pos"]])]
    prof = prof[prof["uniprot_pos"].map(lambda u: u + PDB_OFFSET in coords)]
    say(f"[data] {len(prof)} positions with both a z_diff and a CA coordinate")

    top = prof.reindex(prof["z_diff"].abs().sort_values(ascending=False).index).head(args.top)
    say()
    say(f"[top {args.top} by |z_diff|]")
    say(f"  {'UniProt':>8}{'z_tm':>9}{'z_esm':>9}{'z_diff':>9}")
    for _, r in top.iterrows():
        say(f"  {int(r['uniprot_pos']):>8}{r['z_tm']:>9.2f}{r['z_esm']:>9.2f}"
            f"{r['z_diff']:>9.2f}")

    sel_upos = top["uniprot_pos"].to_numpy()
    sel_idx = sel_upos.astype(float)
    sel_xyz = np.array([coords[u + PDB_OFFSET] for u in sel_upos])

    obs_seq = mean_pairwise_seq(sel_idx)
    obs_nn = mean_nn_dist(sel_xyz)

    pool = prof["uniprot_pos"].to_numpy()
    pool_xyz = np.array([coords[u + PDB_OFFSET] for u in pool])

    rng_seq, rng_nn = [], []
    for _ in range(N_PERM):
        pick = RNG.choice(len(pool), size=args.top, replace=False)
        rng_seq.append(mean_pairwise_seq(pool[pick].astype(float)))
        rng_nn.append(mean_nn_dist(pool_xyz[pick]))

    rng_seq = np.array(rng_seq)
    rng_nn = np.array(rng_nn)

    p_seq = (np.sum(rng_seq <= obs_seq) + 1) / (N_PERM + 1)
    p_nn = (np.sum(rng_nn <= obs_nn) + 1) / (N_PERM + 1)

    say()
    say("=" * 62)
    say("CLUSTERING TESTS  (permutation, %d draws, smaller = more clustered)" % N_PERM)
    say("=" * 62)
    say(f"{'':<12}{'observed':>10}{'random mean':>14}{'random 5%':>12}{'p':>9}")
    say(f"{'sequence':<12}{obs_seq:>10.1f}{rng_seq.mean():>14.1f}"
        f"{np.percentile(rng_seq, 5):>12.1f}{p_seq:>9.4f}")
    say(f"{'3D (CA)':<12}{obs_nn:>10.1f}{rng_nn.mean():>14.1f}"
        f"{np.percentile(rng_nn, 5):>12.1f}{p_nn:>9.4f}")

    say()
    if p_seq < 0.05 or p_nn < 0.05:
        say("VERDICT: the disagreement is LOCALIZED. There is a region where the two")
        say("methods systematically differ, and it is worth a sentence in the poster.")
    else:
        say("VERDICT: the disagreement is UNSTRUCTURED. The top-|z_diff| residues are")
        say("no closer in sequence or in 3D than a random selection, so the residual")
        say("difference between the methods is noise. Report agreement, not conflict.")

    (args.out_dir / "h04_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
