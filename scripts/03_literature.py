#!/usr/bin/env python
"""Europe PMC: broad vs FUNCTIONAL literature counts per candidate.

One combined OR query per candidate (not six), 3 retries with backoff, and a
JSONL cache so an interrupted run resumes where it stopped. If a lookup fails
after all retries, epmc_status=FAILED is recorded - such candidates must NOT be
treated as "uncharacterized".
"""
import csv
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT, RAW = ROOT / "out", ROOT / "raw"
CACHE = RAW / "epmc_cache.jsonl"

FUNC = ('(stability OR unfolding OR denaturation OR "circular dichroism" '
        'OR aggregation OR proteasome OR "steady-state" OR "actin binding")')

cands = [c for c in sorted(OUT.glob("candidates_*.csv")) if not c.stem.endswith("_lit")]
if not cands:
    sys.exit("no candidates_*.csv in out/ - run 02_collect.py first")
src = cands[-1]
print(f"input: {src.name}")

rows = list(csv.DictReader(src.open()))

cache = {}
if CACHE.exists():
    for line in CACHE.read_text().splitlines():
        try:
            o = json.loads(line)
            cache[o["hgvs_p"]] = o
        except Exception:                                 # noqa: BLE001
            pass
print(f"cache entries: {len(cache)}")


def epmc(query, n=5, tries=3):
    """Return parsed JSON, or None if every attempt failed."""
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        {"query": query, "format": "json", "pageSize": n, "resultType": "lite"})
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=90) as fh:
                return json.load(fh)
        except Exception as e:                            # noqa: BLE001
            print(f"    attempt {attempt}/{tries}: {e}")
            time.sleep(3 * attempt)
    return None


def cache_write(obj):
    with CACHE.open("a") as fh:
        fh.write(json.dumps(obj) + "\n")


n_ok = n_fail = n_skip = 0

for r in rows:
    if r.get("known_panel") == "True":
        n_skip += 1
        continue

    hit = cache.get(r["hgvs_p"])
    if hit:
        r["epmc_broad"] = hit["broad"]
        r["epmc_functional"] = hit["functional"]
        r["epmc_titles"] = hit.get("titles", "")
        r["epmc_status"] = "OK"
        print(f'{r["hgvs_p"]:<14} cached  broad={hit["broad"]:<4} functional={hit["functional"]}')
        n_ok += 1
        continue

    terms = [f'"{r["hgvs_p"]}"', f'"{r["hgvs_p1"]}"', f'"{r["hgvs_c"]}"']
    base = '"dystrophin" AND (' + " OR ".join(terms) + ")"

    res = epmc(base)
    if res is None:
        r["epmc_broad"] = r["epmc_functional"] = ""
        r["epmc_titles"] = ""
        r["epmc_status"] = "FAILED"
        print(f'{r["hgvs_p"]:<14} FAILED (network) - not treated as uncharacterized')
        n_fail += 1
        continue

    broad = res.get("hitCount", 0)
    titles = [h.get("title", "")[:90]
              for h in res.get("resultList", {}).get("result", [])]
    time.sleep(0.4)

    res_f = epmc(base + " AND " + FUNC)
    if res_f is None:
        r["epmc_broad"] = broad
        r["epmc_functional"] = ""
        r["epmc_titles"] = " | ".join(dict.fromkeys(titles))[:400]
        r["epmc_status"] = "FAILED"
        print(f'{r["hgvs_p"]:<14} broad={broad:<4} FAILED on functional query')
        n_fail += 1
        continue

    func = res_f.get("hitCount", 0)
    r["epmc_broad"] = broad
    r["epmc_functional"] = func
    r["epmc_titles"] = " | ".join(dict.fromkeys(titles))[:400]
    r["epmc_status"] = "OK"
    print(f'{r["hgvs_p"]:<14} broad={broad:<4} functional={func}')
    cache_write({"hgvs_p": r["hgvs_p"], "broad": broad, "functional": func,
                 "titles": r["epmc_titles"]})
    n_ok += 1
    time.sleep(0.4)

fields = []
for r in rows:
    for k in r:
        if k not in fields:
            fields.append(k)

out = OUT / f"{src.stem}_lit.csv"
with out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

print(f"\nwrote {out}")
print(f"looked up {n_ok} | failed {n_fail} | skipped (known panel) {n_skip}")
if n_fail:
    print("WARNING: some lookups failed - rerun this script, the cache keeps progress")
