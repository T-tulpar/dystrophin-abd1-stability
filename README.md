# ABD1 — In Silico Stability Landscape of the Dystrophin N-Terminal Actin-Binding Domain

Three independent methods — Rosetta cartesian ΔΔG, ThermoMPNN (graph neural network), ESM-2
(protein language model) — score the **complete modelled missense space** of dystrophin ABD1
(231 positions × 19 substitutions = **4,389 variants**). The resulting landscape is intersected
with ClinVar clinical classifications.

**Hypothesis.** Missense variants in the N-terminal actin-binding domain (ABD1, ~residues 1–240)
cause Duchenne/Becker muscular dystrophy and X-linked cardiomyopathy primarily through
**thermodynamic destabilization** of the domain (and aggregation), reducing steady-state protein
levels — rather than through loss of F-actin binding.

**Headline.** Predicted destabilization separates pathogenic/likely-pathogenic from VUS variants
with **AUC 0.84** (95 % CI 0.71–0.96), reproduced to three decimals under three independent Rosetta
protocol settings (0.840 / 0.842 / 0.844). A graph neural network and a *structure-free* protein
language model independently reproduce the same class ordering (Spearman 0.65–0.74). We make
**no claim** at the VUS–benign boundary, which is not significant once backbone-special variants are
removed.

## Status

| Arm | Tool | Coverage | Status |
|---|---|---|---|
| 3 | Rosetta custom cartesian protocol | 253 clinical variants | **CLOSED** — three protocols, one answer |
| 1 | ThermoMPNN site-saturation | 4,389 | **DONE** |
| 1 | ESM-2 masked-marginal LLR | 4,389 | **DONE** |
| 2 | FoldX / Stability Oracle / DDMut | 253 | not started (FoldX unlicensed) |

## Repository layout

    scripts/          main pipeline, numeric prefix = run order      (env: abd1)
      rosetta/        ddG engine + clinical statistics               (env: pyrosetta / abd1)
      thermompnn/     post-processing + comparison vs Rosetta v3     (env: abd1)
      esm/            ESM-2 scoring, three-way comparison, figures   (env: esm / abd1)
    structures/       9D58_chainA.pdb — the prepared monomer
    out/              result tables (the poster is built from these)
    raw/              dated API snapshots + manifest.tsv + epmc_cache.jsonl
    manual/           hand-curated annotations only
    docs/             POSTER_PLAN.md, CODE_CONTRACT.md, PROJECT_SUMMARY.md

## Read this first

| Document | Role |
|---|---|
| `docs/PROJECT_SUMMARY.md` | onboarding — what everything is, what not to break |
| `docs/POSTER_PLAN.md` | **science: single source of truth** |
| `docs/CODE_CONTRACT.md` | interfaces, schemas, constants |

If `PROJECT_SUMMARY.md` and `POSTER_PLAN.md` disagree, **`POSTER_PLAN.md` wins**.

## Quickstart

Four conda environments, never merged: `abd1` (pandas/matplotlib pipeline),
`pyrosetta` (PyRosetta 2026.47), `thermoMPNN` (torch), `esm` (fair-esm).

    conda activate abd1
    python scripts/00_fetch_structures.py
    python scripts/01_structure_prep.py
    python scripts/02_collect.py        # ~460 MB ClinVar download, resumable
    python scripts/03_literature.py     # ~10-18 min, cached
    python scripts/04_flag.py
    python scripts/06_make_monomer.py
    python scripts/07_variant_table.py

## Rules that are not negotiable

1. **Rosetta ΔΔG is in REU, not kcal/mol.** Use rank/percentile, never a threshold.
2. **Every number carries a protocol provenance tag** (Rosetta v1/v2/v3, ThermoMPNN, ESM-2).
3. **Do not claim the VUS–benign boundary.** Not significant in any protocol.
4. **The hypothesis is not novel** (Henderson 2010, Singh/Mallela 2010). The novelty is in silico
   predictability and domain-wide quantification.
5. **In silico cannot prove degradation.** Say "reduced steady-state protein level
   (degradation-linked)", never "protein is not produced".

## Data and tools

Structures: PDB **9D58** (closed-state monomer, 1.94 Å) and **1DXX** (domain-swapped dimer, 2.6 Å);
UniProt **P11532**; ClinVar bulk variant_summary; Europe PMC API.
Tools: PyRosetta (Rosetta Commons academic licence), ThermoMPNN (Dieckhaus et al., PNAS 2024),
ESM-2 (`esm2_t33_650M_UR50D`, Lin et al. 2022).
**Check each tool's licence before redistributing anything beyond this repository.** Do not commit
PyRosetta binaries or licence files.
