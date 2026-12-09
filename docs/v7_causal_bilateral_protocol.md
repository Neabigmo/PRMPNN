# PRMPNN-v7 causal bilateral protocol

This branch is the clean bilateral implementation.  It has one fixed,
identity-neutral shared geometry representation and two independent directional
heads: Protein-from-RNA and RNA-from-Protein.  The heads do not share output
parameters or optimizer state.

## Information available at a decode rank

- A fixed partner residue, or a partner residue generated at an earlier rank,
  is represented by a one-hot sequence value.
- A future partner residue is represented by a frozen-prior proposal computed
  with the entire partner sequence hidden and the same target decode ranks.
- The structure-only prior call disables rank-based teacher forcing as well as
  the explicit visibility mask; otherwise an earlier native design token could
  still enter through the decoder's rank-causal branch.
- Native future partner tokens are never used in the adapter input.
- Joint/partial/generated conditions use `safe_only` geometry.  A known fixed
  partner in a single-side task may use audited full atoms.  The latter is not
  claimed for a designed or partially generated partner.

The causal audit is `scripts/audit_causal_clean.py`; it changes future partner
tokens and requires the earlier target logits to remain unchanged.

## Direction-specific inputs

Each head receives target frozen-prior features, structural node features,
partner structural features, a partner-local decoder representation, safe
cross-edge features, causal partner proposal entropy/margin, expected partner
candidate chemistry, and an explicit fixed candidate-chemistry table. The
partner decoder representation is ordinary only for fixed/already-generated
sites and sequence-free for future sites. Protein and RNA candidate chemistry
are kept in separate buffers and are not native-residue labels.

The repair gate has a calibrated margin gate with a declared floor and an
independent partner-conditioned gate.  Interface priority is learned from the
same safe candidate graph; it is not a nearest-distance score.  Gate quality is
reported separately with AUROC, AUPRC, Brier and ECE.

## Pair supervision and generation

The v7 configuration enables raw causal pair compatibility, chain-preserving
decoy ranking, and complex contrastive supervision on Train only.  Interface
beam generation uses the declared pair weight.  Because the sequence logits
already contain the proposal expectation, the beam adds only the realized
candidate residual after subtracting that expectation; this avoids double
counting pair evidence.  The direct-prior control uses the identical decoder
with pair weight zero.

## Reporting rules

Teacher-forced NLL/argmax recovery and free-running sequence recovery are
separate metrics.  Val is the only selection surface; Test remains locked
until architecture, configuration, and seed policy are frozen.  Partial or
pre-fix checkpoints are retained under `_invalid_*` directories and must not be
used in comparison tables.
