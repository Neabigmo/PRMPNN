# Oracle-contact branch invalidation

## Decision

The `audited_contacts_only` model-input edge policy is invalid and must not be
used for model selection, performance claims, or Test evaluation.

## Concrete failure

`interface_contact_pairs_from_payload()` derives 5 Å residue contacts from the
native full-atom complex. The earlier experimental branch then called
`graph.subset(pair_contact_mask)`, exposing that native contact assignment to
the model. Because the contact calculation includes identity-dependent atoms
at design sites, it is an oracle input even though the ordinary geometry path
masks those atoms.

The same contact mask remains valid as:

- a training label for a learned contact predictor;
- an evaluation-only interface definition;
- an audit target for safe-geometry graph coverage.

It is not valid as an inference-time edge selector.

## Invalidated artifacts

All runs and evaluations whose checkpoint configuration contains
`model.edge_policy: audited_contacts_only` are audit-only. In particular, the
apparent Protein interface NLL gain from the v4 contact-only pair-CE branch is
withdrawn. Its recovery gain was already negligible and is not reportable.

## Valid reference

The latest leakage-free reference remains the all-candidate safe-geometry /
fixed-partner-full-context pairwise branch. Its gains are small and do not
establish significant superiority over both frozen single-side priors.
