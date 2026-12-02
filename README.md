# DMD ABD1 — Missense Variant Landscape

Missense variants in the N-terminal actin-binding domain (ABD1, ~residues 11–242) of dystrophin
cause Duchenne/Becker muscular dystrophy. This repository tests one hypothesis: these variants act
through **thermodynamic destabilization**, not through loss of F-actin binding.

**251 clinical variants · four scoring methods · one negative control.**

## What is here

- **Literature validation** — seven previously characterised variants, 7/7 destabilizing, ranking reproduces the published severity order.
- **Class ordering** — Benign < Conflicting ≈ VUS < P/LP, identically under four scoring methods.
- **AUC ladder** — P/LP vs VUS at 0.844 / 0.881 / 0.934 / 0.890.
- **Agreement** — four method families agree (ρ 0.56–0.74); one of them sees no structure.
- **AlphaMissense cross-check** — inside the 191 VUS, 0.840 / 0.847 / 0.847 / 0.873.
- **Negative control** — the Gly/Pro penalty is Rosetta's, not physics'.

Each figure writes `.png` + `.pdf` + a sibling `.txt` record from the same data.

