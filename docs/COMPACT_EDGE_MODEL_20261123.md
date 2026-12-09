# Compact conditional PRMPNN: controlled model design

Status: **rejected on Train-component selection**, not promoted. Frozen
official ProteinMPNN and RNA-MPNN priors remain unchanged. Test remains locked.

## Mechanism

For target site \(i\) and candidate \(a\), use
\(L_i(a)=L_i^{prior}(a)+\delta_i(a)\). The target prior's conditional
log-probabilities, the safe geometry of nearby opposite-polymer residues,
and only their *currently known* identities determine \(\delta_i\). The
directional Protein and RNA heads have separate parameters and separate
vocabularies. There is no detector, second gate, sweep, or native-interface
label input.

```mermaid
flowchart LR
    P["Frozen prior logits<br/>at the exact causal history"] --> H["Small, zero-initialized<br/>vocabulary readout"]
    G["Safe cross-edge distances<br/>+ local frames, <= 12 A"] --> H
    I["Fixed or earlier-generated<br/>partner tokens only"] --> H
    H --> D["Bounded delta per candidate"]
    P --> A["Prior logits + delta"]
    D --> A
    A --> N["Next autoregressive decision"]
```

Each direction pools radial and orientation features across safe edges, plus
identity-by-distance features for visible partners. Invisible partner tokens
are structurally multiplied by zero. The lightweight readout is
zero-initialized so the initial model exactly equals the frozen priors;
sites without an eligible safe edge stay *exactly* at their prior logits.
Protein eligibility is 12 A instead of the previous accidental 8 A cutoff;
this is a **new model**, not a retrofit to the older checkpoint.

The low-dimensional architecture is a deliberately conservative control:
on 80 Train components, a compact geometry-only classifier generalized
better to 40 different Train components than a high-dimensional head, while
adding one-hot identities worsened component-held recovery. This motivates
keeping geometry and identity contributions inspectable. It does *not*
establish that all partner identity information is weak; candidate-specific
chemistry and legal fixed-partner atoms remain separate hypotheses.

## Training and selection

- Train on causal teacher-forced histories, masked designs and safe-only
  geometry; a token with a later or equal rank is not input as its native
  identity. Optimize native CE on sites the model can actually change,
  prior-correct-site KL preservation, and a small residual L2 penalty.
  The previous training silently ignored arbitrary exceptions and diluted
  gradients over thousands of impossible-to-change sites. Errors other than
  explicitly undefined tasks now stop the run.
- Reserve 40 whole split components **within Train**, remove *all* their
  complexes from fitting, and check joint/global/partial and both single-side
  global/known-partner tasks. Choose a checkpoint with this Train-only
  component holdout. Val is not opened for training or early stopping.
- The planned 400-step run was **stopped at step 200** after the predeclared
  Train-component check failed twice: at step 100 Protein +0.066pp
  (311 repairs/237 regressions), RNA -0.189pp (5/14); at step 200 Protein
  +0.070pp (327/239), RNA -0.206pp (8/17). These macros span the held
  joint/global/partial, Protein-only/global/known, and RNA-only/global/known
  conditions (40 disjoint Train components). `best.pt` from this exploratory
  run is not a promoted model; the later bilateral promotion rule rejects it.

## What would count as progress

1. Same-history Train-held: positive paired recovery on *both* sides and
   repair/regression counts, with geometry-only and identity ablations.
   Failure here rejects this model even if fit loss falls.
2. Val: compare same complexes, masks, atoms, decode order, and seed against
   direct frozen dual prior. Start with a fixed joint/global/partial plan and
   the corresponding single-side known-partner plans; report three seeds,
   per-complex paired differences and component bootstrap. Teacher-forced
   NLL is separate from exact free-running recovery.
3. Only after a positive primary Val result run the complete matrix
   (local/global, partner visibility, decoding orders). Do not use Test to
   rescue a negative Val result and do not claim a 10pp gain from training
   fit or a restricted slice.

See `docs/EDGE_RESIDUAL_ROOT_CAUSE_20261123.md` for measured prior-model
limitations and historical result caveats. The current implementation is
`prmpnn_benchmark/compact_edge.py`, the effective configuration is
`configs/benchmark_compact_edge_v1.yaml`, and the trainer/evaluator entry
points are `scripts/train_edge_residual.py` and
`scripts/evaluate_prmpnn.py`.

## Reciprocal candidate potential: Train-only result

The next structural control shares a single chemistry-conditioned pair
potential between Protein candidates and RNA candidates. Every known
partner edge contributes to both directions from the same energy tensor;
unseen partner identities contribute zero. Its frozen-prior residual is
zero-initialized, and the same 40-component holdout and covered-site
objective were used. Code and configuration are
`prmpnn_benchmark/reciprocal_chemistry.py` and
`configs/benchmark_reciprocal_chem_v1.yaml`.

At step 100 the held Train macros were Protein +0.071pp (277 repairs/190
regressions) and RNA -0.123pp (5/12). At step 200 they were Protein
+0.123pp (341/221) and RNA -0.180pp (5/15). This **fails bilateral
promotion**. `runs/reciprocal_chem_hold40_200_20261123/best.pt` is the
step-0 frozen prior, not a selected positive model; `last.pt` retains the
negative experimental checkpoint for diagnosis. No Val or Test was used
to select this candidate. The nonzero learned pair kernel only
demonstrates gradient flow, not useful partner-specific directionality.

Exact same-history ablation on that held checkpoint confirms that the
shared pair potential does change outputs, but its direction is not
consistently right: hiding visible identities lowers Protein macro
recovery by 0.050pp in joint/global and 0.084pp in Protein-only known
partner, whereas it *increases* RNA joint/global recovery by 0.182pp.
RNA-only known-partner gains only 0.021pp from identity; the total RNA
delta is still negative. These are 40 Train components, not Val effects.
See `artifacts/audit/reciprocal_chem_held40_with_identity_performance_20261123.json`.
Because the preceding schedule allocated only 10% of samples to
RNA-only/known-partner and 20% to joint/global, an otherwise identical
model with 25% and 50% respectively is the next controlled test. If that
also fails the bilateral Train-component gate, additional head capacity
is not justified by these results.

That matched-task 200-step control also failed bilateral promotion:
Protein +0.163pp (414/244), RNA -0.116pp (6/11) on the same disjoint
40 Train components. Increasing task exposure helped Protein but did not
make RNA corrections reliable. The `best.pt` in
`runs/reciprocal_chem_balanced_global_hold40_200_20261123/` is therefore
the zero-init prior, not a learned bilateral model.

## Site-Level Normalization Control

The compact Train-only probe fits a *standardized* low-dimensional readout
on cached causal decision states for 200 epochs. This is materially
different from the online four-complex minibatch runs above, which saw
few distinct known-partner RNA examples and did not normalize their
heterogeneous feature scales. To test whether the positive Train-probe
signal is deployable rather than a probe-only artifact, its exact
geometry-only features, Train-derived means/standard deviations, and
frozen-prior additive logits are implemented in
`prmpnn_benchmark/normalized_geometry.py`. It ignores partner sequence
identity; this is a deliberately limited **safe-geometry** positive
control, not the final bilateral Protein-RNA-conditioned model.

The original 80-fit/40-held Train components gave Protein +3.182pp on
*covered* sites (344/202 repairs/regressions), RNA +0.538pp (55/58);
the RNA micro count was already negative. On 40 **additional**
split-disjoint Train components that played no part in fitting or
architecture selection, the deployed checkpoint obtained:

| Train-only condition | Protein macro (95% component CI) | RNA macro (95% component CI) |
|---|---:|---:|
| joint/global/partial | +0.454pp (+0.304, +0.623); 388/224 | -0.751pp (-1.576, +0.064); 55/85 |
| protein-only/global/known | +0.586pp (+0.369, +0.827); 432/230 | not designed |
| rna-only/global/known | not designed | -0.991pp (-1.932, -0.072); 60/89 |

These are **overall design-site** teacher-forced gains, unlike the
first 80/40 covered-site probe. The RNA head fails the independent
confirmation, so no bilateral model is promoted. A predeclared
Protein-only exploratory checkpoint zeros the RNA correction exactly
and underwent a full-Val, seed-preserving *free-running* comparison
against the frozen prior; it is not a bilateral result. See
`artifacts/audit/normalized_probe_independent_train40_20261123.json`.

The 80-fit Protein-only checkpoint's full Val205, one evaluation seed,
global/known-partner/protein-first comparison was negative:
free-running Protein macro -0.518pp (95% split-component bootstrap CI
-1.476 to +0.493), micro -0.113pp, 1,535 repairs/1,614 regressions.
Teacher-forced macro recovery changed by only +0.021pp (CI includes
zero). Thus the Train-held positive result **did not transfer** to Val.
Original paired records and corrected stream aggregation are in
`artifacts/eval/normalized_protein_known_val205_seed20261190_20261123.json`
and
`artifacts/audit/normalized_protein_known_val205_seed20261190_summary_20261124.json`.

On exactly the same first 50 Val plans, teacher-forced delta was
+0.384pp versus greedy -0.432pp: paired teacher-minus-greedy gap
+0.816pp, 95% split-component bootstrap CI +0.230 to +1.533pp across
19 components. This is a robust difference *between inference
histories and their downstream effects*, not proof that any single
mechanism caused the gap. See
`artifacts/audit/normalized_protein_val50_history_gap_20261124.json`.

Refitting the same geometry-only probe on 160 instead of 80 Train
components improved the next 40 Train components' covered-site RNA
result to +0.852pp (39/32 repairs/regressions). Yet on a further 40
independent Train components, joint/global teacher-forced RNA improved
+0.672pp (52/32) while RNA-only/known fell -0.151pp (38/40).
The component CI for RNA joint still included zero. That bilateral
checkpoint is exploratory, not promoted; its full-Val joint/global
one-seed free-running evaluation is complete. See
`artifacts/audit/normalized_probe160_independent_train40_20261123.json`.

For the joint/global/partial-partner/joint-random Val205 comparison
(one frozen evaluation seed), greedy Protein macro -0.163pp
(component CI -0.589 to +0.293), micro +0.047pp, 1,417 repairs/1,384
regressions; greedy RNA macro -0.263pp (CI -1.432 to +1.169), micro
+0.065pp, 103 repairs/99 regressions. Teacher-forced macro recovery
was +0.235pp Protein and +0.172pp RNA; both CIs crossed zero.
The Train-only joint positives do **not** constitute a validated
bilateral Val gain. A single seed also cannot establish seed stability.
See `artifacts/eval/normalized_bilateral_joint_val205_seed20261190_20261123.json`
and
`artifacts/audit/normalized_bilateral_joint_val205_seed20261190_summary_20261124.json`.

## Real Generated-History Control (Train Only)

`scripts/train_generated_geometry.py` runs the frozen prior's *actual*
global/known-partner greedy rollout on each Train complex, caches its
per-decision logits, and fits the same small standardized Protein
geometry readout against native residue labels. This is not teacher
forcing, nor a prefix synthesized from native-context logits. The
model's own later choices can still shift its history relative to this
frozen-prior training distribution.

On the first 80 fit / 40 component-disjoint held Train complexes, the
same-baseline-history *covered-site* Protein gain was +6.18pp fit
(1,194/527 repairs/regressions) and +3.72pp held (379/233). The first
10 held complexes in actual adapted free-running decoding averaged
+2.09pp (505/361) overall, but one complex alone contributed
+14.62pp. The ten-complex number alone cannot justify promotion.
`artifacts/audit/generated_geometry_train80_held40_20261124.json`
contains checkpoint provenance and the individual rollout rows.

Across all 40 held Train components (one preselected global/known-partner
evaluation seed), actual free-running Protein macro gain is **+1.647pp**
(split-component bootstrap 95% CI +0.768 to +2.712), micro +1.209pp,
with 1,850 repairs/1,282 regressions on 46,992 design residues. The
same run's teacher-forced overall Protein recovery was +0.252pp
(CI +0.069 to +0.459); these measure different decoder histories. Test
remained locked. See `artifacts/eval/generated_geometry_held40_free_20261124.json`.

This checkpoint is frozen for an exploratory full-Val205, one-seed
Protein-only/known-partner/global free-running comparison. Separately,
the same actual-generated-history approach is being tested on the RNA
direction entirely on Train. Only after RNA and combined joint Train
free-running controls succeed can a bilateral candidate be considered.
