# PRMPNN bilateral pair model: clean rebuild (Train experiment)

## Status

`bilateral_pair_v1` is a **new, unvalidated** adapter, not a selected
checkpoint. Its implementation is separate from the old pooled geometry
head and the fixed-Protein/RNA-only atom probe. The frozen ProteinMPNN and
RNA-MPNN parameters are not trained. No Val/Test data enters this training
entrypoint.

## Decision rule and information boundary

For every safe Protein--RNA edge \(i,j\), the model evaluates all 80
amino-acid/base pairs:

\[
E_{ij}(a,b)=f_\theta(
  \text{Protein candidate chemistry}_a,\,
  \text{RNA candidate one-hot}_b,\,
  \text{safe candidate-pair geometry}_{ijab},\,
  \text{safe edge distance}_{ij}).
\]

The *same* \(E_{ij}(a,b)\) supports both directions. A Protein candidate
receives the RNA-partner marginal
\(\sum_b E_{ij}(a,b)q_j^{\rm RNA}(b)\); an RNA candidate receives
\(\sum_a E_{ij}(a,b)q_i^{\rm Protein}(a)\). Distance-weighted edge
messages are averaged at their target site, centered over the target
vocabulary, bounded with a tanh, and added to the appropriate **current
frozen-prior logits**. There is no learned unconditional vocabulary bias,
second gate, or non-interface correction.

The partner distribution \(q\) is a one-hot identity only for a genuinely
fixed visible residue or a residue already generated **before the target
rank**. At all other sites it is the frozen structure-only proposal
computed with all sequence positions hidden. Neither native future
tokens nor native identity-dependent all-atom coordinates are read.
Geometry consists of identity-neutral Protein backbone and RNA
sugar/phosphate atoms plus deterministic **approximate** candidate
pseudo-atoms. This is not an all-atom packing model.

```mermaid
flowchart LR
    accTitle: Bilateral candidate-pair inference
    accDescr: One compatibility table for each safe cross-polymer edge is marginalized in both directions using only causally legal partner distributions.
    G["Safe cross-polymer frames"] --> E["E(edge, 20 AA, 4 bases)"]
    P["Protein candidate chemistry"] --> E
    R["RNA candidate identity"] --> E
    V["Fixed or earlier generated identity"] --> Q["Legal partner distribution"]
    S["All-hidden frozen proposal"] --> Q
    E --> MP["RNA marginal to Protein logits"]
    E --> MR["Protein marginal to RNA logits"]
    Q --> MP
    Q --> MR
    MP --> OP["Frozen ProteinMPNN + bounded correction"]
    MR --> OR["Frozen RNA-MPNN + bounded correction"]
```

## Training and predeclared checks

The Train-only pilot uses component-disjoint fit, inner-selection and
outer-evaluation groups. Each component contributes matched
Protein-only/known-RNA, RNA-only/known-Protein and joint/partial-partner
global decoding states. A direct frozen-prior rollout supplies **actual
per-decision** raw logits and generated histories. The training cache
stores those logits, immutable fixed masks, ranks, targets, structure-only
proposals and the safe graph, not a reconstructed final-sequence
teacher-forced pass.

Ranking supervision concentrates on sites with safe cross evidence,
emphasizes repairing prior errors and preserves prior-correct decisions
with a KL term. Only greedy free-running scores on disjoint **inner
Train** components may select a checkpoint. The criterion requires
positive macro recovery for both polymers under joint decoding and
each designed polymer under its single-side known-partner task.
After freezing that choice, **outer Train** is evaluated once, with
repair/regression counts and component-bootstrap intervals for all
four directions. No Val promotion unless the lower confidence
bound is positive for each of those four results; Test stays locked.

The scripts explicitly assert that they imported the current
`scripts/train_prmpnn.py`, not the obsolete file with the same name
at the remote repository root. The older candidate-atom controls
loaded that stale builder; see
`docs/CANDIDATE_ATOM_ROOT_CAUSE_20261124.md` for the correction.

## Limits

The first candidate geometry uses coarse pseudo-atoms. If a trained
model lacks out-of-component free-running gains, that failure cannot
be rescued by selecting a Val slice, and it does not prove that a
better all-atom bilateral representation is impossible. Positive
point estimates without a positive component interval are not
accepted as a bilateral result. Implementation:
`prmpnn_benchmark/bilateral_pair_v1.py`,
`scripts/train_bilateral_pair_v1.py`,
`tests/test_bilateral_pair_v1.py`.
