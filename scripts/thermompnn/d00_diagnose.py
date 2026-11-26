#!/usr/bin/env python3
"""
d00_diagnose.py — print every property of the input tables that t02 depends on.

Run before t02.  Prints file paths, row counts, column names, the 186/188
position check, and the value counts of the clinical label columns, so that
nothing about the join has to be guessed.
"""

from pathlib import Path

import pandas as pd

PATHS = {
    "thermompnn": Path("out/thermompnn/ddg_saturation.csv"),
    "rosetta":    Path("out/rosetta/ddg_clin277_summary.csv"),
    "clinical":   Path("out/variant_annotations.csv"),
    "space":      Path("out/mut_saturation.txt"),
}


def main() -> int:
    print("=" * 74)
    print("FILES")
    print("=" * 74)
    frames = {}
    for name, path in PATHS.items():
        if not path.exists():
            print(f"{name:<12} MISSING   {path}")
            continue
        try:
            df = pd.read_csv(path, sep=None, engine="python")
        except Exception as exc:                       # noqa: BLE001
            print(f"{name:<12} UNREADABLE {path}: {exc}")
            continue
        frames[name] = df
        print(f"{name:<12} {path}")
        print(f"{'':<12} {len(df)} rows x {len(df.columns)} columns")
        print(f"{'':<12} {list(df.columns)}")
        print()

    print("=" * 74)
    print("POSITION 186 / 188")
    print("=" * 74)
    if "thermompnn" in frames:
        t = frames["thermompnn"]
        for pos in (186, 188):
            sub = t[t["uniprot_pos"] == pos]
            if len(sub):
                print(f"ThermoMPNN UniProt {pos}: {len(sub)} rows, "
                      f"pdb_resnum={sorted(sub['pdb_resnum'].unique())}, "
                      f"wt={sorted(sub['wt'].unique())}")
            else:
                print(f"ThermoMPNN UniProt {pos}: absent")
    if "clinical" in frames:
        c = frames["clinical"]
        for pos in (186, 188):
            sub = c[c["uniprot_pos"] == pos]
            print(f"clinical   UniProt {pos}: {len(sub)} variants")
            if len(sub):
                print(sub.to_string(index=False))

    print()
    print("=" * 74)
    print("CLINICAL LABEL COLUMNS")
    print("=" * 74)
    if "clinical" in frames:
        c = frames["clinical"]
        for col in ("clinvar_sig", "known_panel", "source", "clinvar_stars"):
            if col in c.columns:
                print(f"--- {col} ---")
                print(c[col].value_counts(dropna=False).to_string())
                print()

    print("=" * 74)
    print("ROSETTA COLUMN PREVIEW")
    print("=" * 74)
    if "rosetta" in frames:
        r = frames["rosetta"]
        print(r.head(3).to_string(index=False))
        print()
        print(f"dtypes:\n{r.dtypes.to_string()}")
        num = r.select_dtypes("number")
        if len(num.columns):
            print()
            print("numeric summary:")
            print(num.describe().T.to_string())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
