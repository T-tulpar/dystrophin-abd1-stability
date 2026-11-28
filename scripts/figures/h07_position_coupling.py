#!/usr/bin/env python3
"""
h07_position_coupling.py — do fragile positions coincide with pathogenic-dense ones?

One point per modelled position (231). x = mean ddG over the position's 19 substitutions
(ThermoMPNN). y = fraction of those substitutions that AlphaMissense calls pathogenic.

This is a NEW cut of the data, not a re-plot. Both outcomes are findings:
  high rho -> destabilization and predicted pathogenicity are spatially coupled
  low  rho -> the two signals are partly decoupled, and destabilization is not the
              whole story even at the position level

Reads
  data/alphamissense/dmd_alphamissense.tsv
  out/thermompnn/ddg_saturation.csv
  out/alphamissense/am01_merged.csv
Writes
  out/figures/h07_position_coupling.png / .pdf
  out/figures/h07_report.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POS_MIN, POS_MAX, EXCLUDED = 11, 242, 188


def rho(x, y) -> float:
    a = pd.Series(np.asarray(x, float)).rank(method="average").to_numpy()
    b = pd.Series(np.asarray(y, float)).rank(method="average").to_numpy()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--am", type=Path,
                    default=Path("data/alphamissense/dmd_alphamissense.tsv"))
    ap.add_argument("--tm", type=Path,
                    default=Path("out/thermompnn/ddg_saturation.csv"))
    ap.add_argument("--clin", type=Path,
                    default=Path("out/alphamissense/am01_merged.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("out/figures"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: list[str] = []

    def say(msg: str = "") -> None:
        print(msg)
        report.append(str(msg))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positions = np.array([p for p in range(POS_MIN, POS_MAX + 1) if p != EXCLUDED])

    am = pd.read_csv(args.am, sep="\t")
    am["uniprot_id"] = am["uniprot_id"].astype(str).str.strip()
    am = am[am["uniprot_id"] == "P11532"].copy()
    pr = am["protein_variant"].astype(str).str.strip().str.extract(r"^([A-Z])(\d+)([A-Z])$")
    pr.columns = ["wt", "pos", "alt"]
    am["pos"] = pd.to_numeric(pr["pos"], errors="coerce")
    am = am.dropna(subset=["pos"])
    am["pos"] = am["pos"].astype(int)
    am["am_class"] = am["am_class"].astype(str).str.strip()
    am = am[am["pos"].isin(positions)]

    tm = pd.read_csv(args.tm)
    tm = tm[tm["uniprot_pos"].isin(positions)]

    mean_ddg = tm.groupby("uniprot_pos")["ddg"].mean().reindex(positions)
    frac_path = (am.assign(is_p=(am["am_class"] == "pathogenic").astype(int))
                   .groupby("pos")["is_p"].mean().reindex(positions))

    clin = pd.read_csv(args.clin)
    plp_pos = set(clin.loc[clin["cls"] == "P/LP", "uniprot_pos"].astype(int))
    has_plp = np.array([p in plp_pos for p in positions])

    r_all = rho(mean_ddg.to_numpy(), frac_path.to_numpy())
    say("=" * 68)
    say("POSITION-LEVEL COUPLING")
    say("=" * 68)
    say(f"[data] {len(positions)} positions")
    say(f"[rho] mean ddG vs fraction pathogenic: {r_all:+.3f}")
    for flag, label in ((has_plp, "positions with a P/LP variant"),
                        (~has_plp, "positions without")):
        r = rho(mean_ddg.to_numpy()[flag], frac_path.to_numpy()[flag])
        say(f"       {label:<34}rho = {r:+.3f}  (n={int(flag.sum())})")

    fig, ax = plt.subplots(figsize=(7.8, 6.2))
    ax.scatter(mean_ddg[~has_plp], frac_path[~has_plp], s=34, color="#7f8c8d",
               alpha=0.75, edgecolors="white", linewidths=0.5,
               label=f"no P/LP variant ({int((~has_plp).sum())})", zorder=3)
    ax.scatter(mean_ddg[has_plp], frac_path[has_plp], s=64, color="#b03a2e",
               alpha=0.9, edgecolors="white", linewidths=0.6,
               label=f"carries a P/LP variant ({int(has_plp.sum())})", zorder=4)

    edges = np.unique(np.quantile(mean_ddg.dropna(), np.linspace(0, 1, 9)))
    cx, cy = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (mean_ddg >= lo) & (mean_ddg < hi)
        if m.sum() >= 5:
            cx.append(float(mean_ddg[m].median()))
            cy.append(float(frac_path[m].median()))
    ax.plot(cx, cy, color="#111111", lw=2.2, zorder=5, label="binned median")

    ax.set_xlabel("mean ddG over the position's 19 substitutions (ThermoMPNN, kcal/mol)",
                  fontsize=10)
    ax.set_ylabel("fraction called pathogenic by AlphaMissense", fontsize=10)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"Fragile positions and pathogenic-dense positions\n"
                 f"Spearman \u03c1 = {r_all:+.3f} over {len(positions)} positions",
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.2, lw=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out_dir / "h07_position_coupling.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.out_dir / "h07_position_coupling.pdf", bbox_inches="tight")
    plt.close(fig)

    say(f"[out] {args.out_dir / 'h07_position_coupling.png'}")
    (args.out_dir / "h07_report.txt").write_text("\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
