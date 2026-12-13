# PRMPNN architecture

## Inputs and trainable modules

Protein inputs contain N, CA, C, O and an analytically reconstructed CB*. RNA inputs contain the twelve sugar-phosphate backbone atoms. Observed protein sidechains and RNA base atoms are excluded from model inputs. Native identities are supervised targets or explicitly fixed context, never hidden design tokens.

ProteinMPNN and RNA-MPNN remain frozen. Two adapters are trainable, one per polymer. Each includes conformer attention, a candidate representation network, a frozen-node projection, and zero-initialized node and logit heads. M1 separates geometric node correction from candidate scoring. M2 and M3 share one Dueling representation between the two heads within each polymer adapter; the two polymers have different adapters and frozen priors.

## Conformer fields

Training-only templates give candidate coordinates

`x[i,c,m,a] = origin[i] + axes[i] @ template[c,m,a]`.

All conformers passing the 2.35-Angstrom backbone collision filter remain eligible. Partner identity distributions retain their top four categories and are renormalized. There is no top-two conformer truncation. Fields store backbone tensors and local templates; coordinates, directions and ring planes are transformed only for queried positions and their neighbors.

The 24 physical channels describe backbone and expected partner contacts, steric overlap, electrostatics, directional hydrogen bonding, aromatic geometry, certainty and pairing. Protein features retain atom-count-normalized contacts, aromatic-count normalization, conformer feasibility, phosphate potential times formal residue charge, and burial times relative candidate volume. RNA uses its original contact and short-range dipole definitions. Feature RMS and geometric RMS scales are fitted on training examples, shared across candidate identities, and never subtract candidate-specific means.

Protein conformer pooling averages attention pooling and the valid channel-wise maximum. RNA uses attention pooling. Empty conformer pools return zero.

## Dueling corrections

For candidate representation `u[i,c]`, the unified node head reads

`concat(sum_c q[i,c] u[i,c], mean_c u[i,c], W_node LN(h0[i]))`.

Node correction is bounded by `r_h * ||h0|| / sqrt(128)` using tanh. Protein uses `r_h=0.28`; RNA uses `0.16`. Protein node correction is limited by geometry rather than prior sequence confidence. The candidate logit head projects `u - mean_c(u)` and applies bounded, zero-centered corrections with confidence protection. RNA retains exposure protection and short-task damping `clamp(n_design/12, 0.35, 1)`.

## Causal and iterative decoding

The initial protein correction is computed first; RNA then reads the adapted protein belief. M1 and M2 perform a single causal decode. M3 adds two global soft-field rounds and two local self-consistency steps.

Global updates use the previous round's detached beliefs, temperature annealing and damping. Fixed positions remain one-hot. Frozen decoders never read future design tokens.

At a local self-consistency step, the adapter recomputes both the queried node correction and the candidate correction. An exact batched prefix decoder evaluates that node correction under the same legal prefix. Beliefs update as

`q_next = (1 - 0.65) q + 0.65 softmax(prior_logits(delta_h) + delta_l)`.

Local query-specific shifts affect the queried prediction; other nodes retain the global-round shift. Training and causal inference use the same local calculation.

Optional discrete refinement reuses saved legal-prefix prior scores and recomputes explicit fields with the current block hidden. RNA pairs enumerate all 16 joint assignments, adding geometric Watson-Crick compatibility. Changes require an improvement exceeding 0.05 in that block objective. This is a local surrogate objective, not a recomputation of whole-sequence likelihood. Val-205 compares refinement on and off before Test-205.

## Training and selection

Train-1641 samples tasks, prefixes and noise online. Parallel generated-prefix proposals approximate the current adapted rollout. Supervision includes interface prediction, prior preservation, inactive-site protection, shift penalties and round monotonicity. Protein uses AdamW learning rate 0.0009, weight decay 0.02 and gradient clipping 1.4; RNA uses 0.00065, 0.03 and 1.0. Both use cosine decay over six epochs.

Each even epoch is evaluated on all Val-205 complexes. Whole checkpoints and independently selected protein/RNA branches are compared; assembled checkpoints are evaluated again as complete models. M3 also compares refinement settings. Final model selection uses validation only, with a paired structural-cluster comparison for the preference for a statistically comparable unified architecture.

## Memory and numerical precision

Frozen h/e tensors are stored in float16 and restored to float32 for computation. Decoder temporary caches are excluded from stored contexts. Training, validation, formal evaluation and experiments use the same conversion. Float16 quantization is an explicit numerical change; it is not claimed to be bitwise equivalent to float32.

Measured Train-1641 basic context storage is 32.41 GiB after conversion, not 4.5 GiB. The training cache budget is 35 GiB total, shared across sequential candidates; validation has a separate bounded cache. Actual training time, cache hits/misses and container memory are logged every epoch. Large structural and encoded caches are excluded from the release.

For validation refinement comparisons, each causal rollout is computed once. Its pre-refinement sequence is retained, then the same sequence is refined. Both settings receive complete, separately scored Val-205 records and checkpoint options. This avoids repeating the expensive M3 causal decode; tests verify exact equality with a separate refinement-disabled decode. Test main evaluation does not produce extra selection candidates.
