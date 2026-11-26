#!/usr/bin/env python
"""Apply hard filters F1-F6 as FLAGS. Never deletes rows - exclusions are poster data.

Manual columns (gnomAD, SpliceAI, LOVD) are merged from manual/manual_annotations.csv,
keyed on hgvs_p, so the generated candidate files are never hand-edited.
"""
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out"


def newest(pattern):
    files = sorted(OUT.glob(pattern))
    if not files:
        sys.exit(f"no file matching {pattern} in {OUT} - run the earlier scripts first")
    return files[-1]


ann_path = OUT / "9d58_residue_annotations.csv"
if not ann_path.exists():
    sys.exit("missing 9d58_residue_annotations.csv - run 01_structure_prep.py first")

lit = sorted(OUT.glob("candidates_*_lit.csv"))
src = lit[-1] if lit else newest("candidates_*.csv")
print(f"input: {src.name}")

ann = {int(r["uniprot_pos"]): r for r in csv.DictReader(ann_path.open())}
rows = list(csv.DictReader(src.open()))

mism = set()
mism_path = OUT / "structure_mismatches.csv"
if mism_path.exists():
    mism = {int(r["uniprot_pos"]) for r in csv.DictReader(mism_path.open())}
    print(f"structure/UniProt mismatch positions excluded: {sorted(mism)}")

manual = {}
man_path = ROOT / "manual" / "manual_annotations.csv"
if man_path.exists():
    manual = {r["hgvs_p"].strip(): r for r in csv.DictReader(man_path.open())}
    print(f"manual annotations loaded: {len(manual)}")

DEFAULTS = {"rsa": "", "ss": "", "helix_id": "", "bfactor_ca": "", "burial": "",
            "epmc_broad": "", "epmc_functional": "", "epmc_status": ""}

for r in rows:
    for k, v in DEFAULTS.items():
        r.setdefault(k, v)

    m = manual.get(r["hgvs_p"])
    if m:
        for k, v in m.items():
            if k != "hgvs_p" and v not in (None, ""):
                r[k] = v

    pos = int(r["pos"])
    reasons = []

    # ---- F1: resolved in 9D58, construct sequence identical ----
    a = ann.get(pos)
    if a is None:
        reasons.append("F1_not_resolved_in_9D58")
    else:
        r["rsa"], r["ss"], r["bfactor_ca"] = a["rsa"], a["ss"], a["bfactor_ca"]
        r["helix_id"] = a.get("helix_id", "")
        rsa = float(a["rsa"])
        r["burial"] = ("buried" if rsa < 0.20
                       else "surface" if rsa > 0.40 else "intermediate")
    if pos in mism:
        reasons.append("F1_struct_sequence_differs")

    # ---- F2: clinical evidence ----
    sig = (r.get("clinvar_sig") or "").lower()
    stars = int(r.get("clinvar_stars") or 0)
    if "conflicting" in sig:
        reasons.append("F2_conflicting")
    elif "pathogenic" not in sig:
        reasons.append("F2_not_P_LP")
    elif stars < 2:
        reasons.append("F2_low_review_stars")

    # ---- F3: rarity ----
    gn = (r.get("gnomad_male_hemizygotes") or "").strip()
    if gn and gn not in {"0", "-"}:
        reasons.append("F3_seen_in_gnomad_males")

    # ---- F4: splice risk ----
    sp = (r.get("spliceai_max") or "").strip()
    if sp:
        try:
            if float(sp) >= 0.2:
                reasons.append("F4_splice_risk")
        except ValueError:
            pass

    # ---- F5: literature ----
    if (r.get("epmc_status") or "") == "FAILED":
        reasons.append("F5_lookup_failed")
    else:
        fn = (r.get("epmc_functional") or "").strip()
        if fn.isdigit() and int(fn) > 0:
            reasons.append("F5_functional_data_exists")

    if r.get("known_panel") == "True":
        reasons.append("known_panel")

    r["exclusion_reasons"] = ";".join(reasons)
    r["pass_all"] = "NO" if reasons else "YES"

rows.sort(key=lambda d: (d["pass_all"] != "YES", int(d["pos"])))

fields = []
for r in rows:
    for k in r:
        if k not in fields:
            fields.append(k)

out = OUT / f"flagged_{src.stem}.csv"
with out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

print(f"\nwrote {out}")
print(f"total candidates: {len(rows)}")
for code in ["F1_not_resolved_in_9D58", "F1_struct_sequence_differs",
             "F2_not_P_LP", "F2_conflicting", "F2_low_review_stars",
             "F3_seen_in_gnomad_males", "F4_splice_risk",
             "F5_functional_data_exists", "F5_lookup_failed", "known_panel"]:
    c = sum(code in r["exclusion_reasons"] for r in rows)
    print(f"  {code:<28} {c:>3}")
print(f"  {'PASS ALL':<28} {sum(r['pass_all'] == 'YES' for r in rows):>3}")
