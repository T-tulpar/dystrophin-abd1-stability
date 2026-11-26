# Rosetta ΔΔG smoke test — ABD1 (dystrophin 9D58 chain A)

Location: `scripts/rosetta/` (Rosetta arm; deliberately outside the `00`–`10`
main pipeline, hence the `r` prefix). Self-contained: the only input is
`structures/9D58.pdb`. Nothing from the old script set is imported.

**Dependencies:** Python standard library + PyRosetta. Nothing else — no pandas,
no biopython, no numpy. This script therefore runs in *whichever* environment
provides PyRosetta, and does not need the `abd1` environment.

Path resolution does **not** assume a fixed depth — it walks upwards from the
script until it finds a directory containing both `scripts/` and `structures/`.
Override with `set -gx ABD1_ROOT $HOME/abd1_project` if needed.

## Step 0 — find the PyRosetta environment

Activation is environment-specific, so resolve it once instead of guessing:

```fish
conda env list

for e in abd1 pyrosetta rosetta base
    conda run --no-capture-output -n $e python -c "import pyrosetta; print('$e OK')" 2>/dev/null
end
