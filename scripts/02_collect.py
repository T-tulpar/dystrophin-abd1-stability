#!/usr/bin/env python
"""Collect ABD1 candidate variants: UNION of UniProt natural variants and ClinVar.

Collects clinical/structural FACTS only. Deliberately excludes every
computational predictor (CADD, REVEL, SIFT, PolyPhen, dbNSFP) so that
variant selection stays blinded to the later stability predictions.
"""
import csv
import datetime
import gzip
import json
import pathlib
import re
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "raw", ROOT / "out"
RAW.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
STAMP = datetime.date.today().isoformat()
ABD1_END = 240

KNOWN = {("K", 18, "N"), ("L", 54, "R"), ("D", 165, "V"), ("A", 168, "D"),
         ("A", 171, "P"), ("L", 172, "H"), ("Y", 231, "N")}

T2O = dict(Ala="A", Arg="R", Asn="N", Asp="D", Cys="C", Gln="Q", Glu="E", Gly="G",
           His="H", Ile="I", Leu="L", Lys="K", Met="M", Phe="F", Pro="P", Ser="S",
           Thr="T", Trp="W", Tyr="Y", Val="V")
O2T = {v: k for k, v in T2O.items()}
manifest = []


def write_csv(path, rows):
    """Write with the UNION of all keys (avoids dropped columns)."""
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return fields


def parse_hgvs_p(text):
    """'p.Lys18Asn' or 'p.L18N' -> ('K', 18, 'N'); None if unparsable."""
    m = re.search(r"p\.([A-Z][a-z]{2}|[A-Z])(\d+)([A-Z][a-z]{2}|[A-Z])", text or "")
    if not m:
        return None
    wt, pos, alt = m.groups()
    wt, alt = T2O.get(wt, wt), T2O.get(alt, alt)
    if len(wt) != 1 or len(alt) != 1:
        return None
    return (wt, int(pos), alt)


def remote_size(url):
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers.get("Content-Length") or 0)
    except Exception:                                     # noqa: BLE001
        return 0


def gz_ok(path):
    """True if the file decompresses end-to-end without error."""
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(8 << 20):
                pass
        return True
    except Exception:                                     # noqa: BLE001
        return False


def ensure_file(url, dest, marker, chunk=1 << 20):
    """Download with resume, size checks and integrity verification."""
    dest, marker = pathlib.Path(dest), pathlib.Path(marker)
    if dest.exists() and marker.exists():
        print(f"{dest.name}: already verified, skipping download")
        return

    rsize = remote_size(url)
    lsize = dest.stat().st_size if dest.exists() else 0
    print(f"{dest.name}: remote {rsize / 1e6:.1f} MB | local {lsize / 1e6:.1f} MB")

    if rsize and lsize > rsize:
        print("  local file is LARGER than remote -> corrupt, deleting")
        dest.unlink()
        lsize = 0

    if rsize and lsize == rsize:
        print("  size matches -> verifying gzip integrity (can take a minute) ...")
        if gz_ok(dest):
            marker.write_text(datetime.date.today().isoformat())
            print("  verified")
            return
        print("  integrity check failed -> re-downloading")
        dest.unlink()
        lsize = 0

    pos = lsize
    while True:
        try:
            req = urllib.request.Request(url)
            if pos:
                req.add_header("Range", f"bytes={pos}-")
                print(f"  resuming at {pos / 1e6:.1f} MB")
            with urllib.request.urlopen(req, timeout=120) as r:
                if pos and r.status != 206:
                    print("  server ignored Range -> restarting from zero")
                    dest.unlink()
                    pos = 0
                    continue
                with open(dest, "ab" if pos else "wb") as fh:
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        fh.write(b)
                        pos += len(b)
                        if rsize:
                            print(f"\r    {pos / 1e6:6.1f} / {rsize / 1e6:6.1f} MB",
                                  end="", flush=True)
            print()
            break
        except urllib.error.HTTPError as e:
            if e.code == 416:
                print("  HTTP 416 -> local size inconsistent, restarting from zero")
                dest.unlink()
                pos = 0
                continue
            raise
        except KeyboardInterrupt:
            print("\n  interrupted - rerun the script, it will resume")
            raise SystemExit(1)

    final = dest.stat().st_size
    if rsize and final != rsize:
        raise SystemExit(f"incomplete download ({final}/{rsize} bytes) - rerun to resume")
    if not gz_ok(dest):
        dest.unlink()
        raise SystemExit("download failed gzip integrity check - rerun")
    marker.write_text(datetime.date.today().isoformat())
    print("  download complete and verified")


# ================= 1. UniProt natural variants =================
uni_url = "https://rest.uniprot.org/uniprotkb/P11532.json"
uni = json.load(urllib.request.urlopen(uni_url, timeout=120))
(RAW / f"{STAMP}_uniprot_P11532.json").write_text(json.dumps(uni))
manifest.append((STAMP, "UniProt", uni_url, "1 record"))
SEQ = uni["sequence"]["value"]

uni_pool = {}
for f in uni["features"]:
    if f["type"] != "Natural variant":
        continue
    pos = f["location"]["start"]["value"]
    if pos > ABD1_END:
        continue
    alt = (f.get("alternativeSequence", {}).get("alternativeSequences") or [""])[0]
    if not alt:
        continue
    key = (SEQ[pos - 1], pos, alt)
    uni_pool[key] = {
        "uniprot_desc": (f.get("description") or "").replace("\n", " "),
        "clinvar_xref": ";".join(x["id"] for x in (f.get("featureCrossReferences") or [])
                                 if x.get("database") == "ClinVar"),
    }
print(f"UniProt ABD1 variants (pos <= {ABD1_END}): {len(uni_pool)}")

# ================= 2. ClinVar bulk =================
CV_URL = "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz"
cv_gz = ROOT / "variant_summary.txt.gz"
cv_ok = ROOT / "variant_summary.txt.gz.ok"

print("ClinVar bulk file:")
ensure_file(CV_URL, cv_gz, cv_ok)
manifest.append((STAMP, "ClinVar", CV_URL, "verified"))

STARS = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, single submitter": 1,
    "no assertion criteria provided": 0,
    "no classification provided": 0,
    "not provided": 0,
}

clinvar = {}
n_dmd = n_unparsed = 0
with gzip.open(cv_gz, "rt", encoding="utf-8", errors="replace") as fh:
    for r in csv.DictReader(fh, delimiter="\t"):
        if r.get("GeneSymbol") != "DMD" or r.get("Assembly") != "GRCh38":
            continue
        if r.get("Type") != "single nucleotide variant":
            continue
        n_dmd += 1
        key = parse_hgvs_p(r.get("Name", ""))
        if not key:
            n_unparsed += 1
            continue
        if key[1] > ABD1_END:
            continue
        stars = STARS.get(r.get("ReviewStatus", ""), 0)
        rec = {
            "clinvar_sig": r.get("ClinicalSignificance", ""),
            "clinvar_stars": stars,
            "n_submitters": r.get("NumberSubmitters", ""),
            "phenotype": r.get("PhenotypeList", ""),
            "vcv": r.get("VariationID", ""),
            "chrom": r.get("Chromosome", ""),
            "pos_grch38": r.get("PositionVCF", ""),
            "ref_vcf": r.get("ReferenceAlleleVCF", ""),
            "alt_vcf": r.get("AlternateAlleleVCF", ""),
            "hgvs_c": (re.search(r"(c\.[^\s]+)", r.get("Name", "")) or [None, ""])[1],
        }
        if key not in clinvar or stars > clinvar[key]["clinvar_stars"]:
            clinvar[key] = rec

manifest.append((STAMP, "ClinVar", CV_URL, f"{n_dmd} DMD SNVs scanned"))
print(f"ClinVar DMD SNVs (GRCh38): {n_dmd} | unparsable p.: {n_unparsed} | "
      f"ABD1 (pos <= {ABD1_END}): {len(clinvar)}")

# ================= 3. UNION =================
all_keys = set(uni_pool) | set(clinvar)
print(f"union pool: {len(all_keys)}  "
      f"(uniprot only {len(set(uni_pool) - set(clinvar))}, "
      f"clinvar only {len(set(clinvar) - set(uni_pool))}, "
      f"both {len(set(uni_pool) & set(clinvar))})")

rows = []
for key in all_keys:
    wt, pos, alt = key
    rec = {
        "wt": wt, "pos": pos, "alt": alt,
        "hgvs_p": f"p.{O2T.get(wt, wt)}{pos}{O2T.get(alt, alt)}",
        "hgvs_p1": f"p.{wt}{pos}{alt}",
        "known_panel": key in KNOWN,
        "source": ("uniprot+clinvar" if key in uni_pool and key in clinvar
                   else "uniprot" if key in uni_pool else "clinvar"),
    }
    rec.update(uni_pool.get(key, {}))
    rec.update(clinvar.get(key, {}))
    rows.append(rec)

rows.sort(key=lambda d: d["pos"])

found_known = {k for k in all_keys if k in KNOWN}
print(f"known panel present: {len(found_known)}/{len(KNOWN)}")
for k in sorted(KNOWN - found_known, key=lambda t: t[1]):
    print(f"  MISSING from pool: p.{O2T.get(k[0], k[0])}{k[1]}{O2T.get(k[2], k[2])}")

path = OUT / f"candidates_{STAMP}.csv"
fields = write_csv(path, rows)
print(f"wrote {path} ({len(rows)} rows, {len(fields)} columns)")

with (RAW / "manifest.tsv").open("a") as fh:
    for m in manifest:
        fh.write("\t".join(m) + "\n")
