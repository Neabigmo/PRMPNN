# Current result status

## Valid conclusions

The latest leakage-free pairwise reference is
`runs/prmpnn/v2_fullatom_pairwise_long_seed20261123/best.pt` (step 600). It
uses the 12 Å safe candidate graph and task-aware full-atom context only for
fixed partner residues. On its fixed Val selection panel it reached interface
NLL gain `+0.0011208748` with overall NLL change `-0.0011049001` (negative
degradation means a small improvement). The information-flow audit found
logit corrections but no top-1 flips on the 16-complex audit sample. This is
not a meaningful sequence-recovery gain.

The earlier corrected full-Val reference improved Protein NLL by roughly
`+0.00334` in geometry-only and `+0.00261` with known partner, while RNA was
effectively tied with its frozen prior. It therefore did not establish a
significant two-sided advantage.

No valid PRMPNN checkpoint currently demonstrates a substantial recovery
advantage over both frozen single-side priors. Test remains locked and was not
used for model selection or reporting.

## Withdrawn result

The v4 `audited_contacts_only` branch is invalid. It selected model edges with
native full-atom contact labels, including identity-dependent atoms at design
sites. Its apparent interface NLL gain and all recovery summaries are
withdrawn. See `ORACLE_CONTACT_INVALIDATION.md`.

The invalid files remain under `_invalid_oracle_contact_gate` on the remote
host for reproducibility and are not included as formal results in the package.

## Metric semantics

- `recovery`: teacher-forced per-position top-1 accuracy.
- `sequence_recovery`: token accuracy from explicit autoregressive generation.
- `nll`: teacher-forced conditional negative log likelihood, retained for
  calibration and optimization diagnostics.

These metrics must not be interchanged.
