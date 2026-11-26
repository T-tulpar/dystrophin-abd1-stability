#!/usr/bin/env python
"""Download the two ABD1 structures into structures/ (idempotent)."""
import pathlib, urllib.request

OUT = pathlib.Path(__file__).resolve().parent.parent / "structures"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "9D58.cif": "https://files.rcsb.org/download/9D58.cif",
    "9D58.pdb": "https://files.rcsb.org/download/9D58.pdb",
    "1DXX.pdb": "https://files.rcsb.org/download/1DXX.pdb",
}
for name, url in FILES.items():
    dest = OUT / name
    if dest.exists():
        print(f"skip  {name}")
        continue
    urllib.request.urlretrieve(url, dest)
    print(f"saved {name}  {dest.stat().st_size / 1024:.0f} kB")
