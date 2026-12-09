# PRMPNN system audit before the next formal training run

Status: active.  The recovered no-update Val-201 reference is Protein
`+0.922 pp` overall / `+1.620 pp` interface and RNA `+3.652 pp` overall /
`+3.698 pp` interface.  Test remains locked.

This audit distinguishes observed failures from hypotheses.  No new formal
training is permitted until the critical items below are repaired as one
coherent change set and their direct checks pass.

## Critical findings

1. **Checkpoint feature semantics are not validated.**  Strict state-dict
   loading checked tensor shapes but did not detect that the final 24 pair-view
   channels had changed from visible partner distributions to zeros.  This
   exact silent failure caused the recent negative runs
   (`minimal_bilateral.py:140-160`, `train_prmpnn.py:2002-2009`).  Add an
   explicit pair-view schema identifier to checkpoint metadata and reject a
   mismatched schema before loading.

2. **Runtime directional stage is not checkpoint state.**
   `directional_stage` is a Python dictionary, not a tensor or serialized
   behavioral field (`minimal_bilateral.py:821`, `907-940`).  The same weights
   can therefore deploy differently after reconstruction.  Persist and restore
   the stage explicitly, or require the evaluator to select a declared stage.

3. **Delta-stage validation is not deployment validation.**  `_deploy_gate`
   returns all ones whenever a side is in the delta stage
   (`minimal_bilateral.py:842-844`).  The recovered RNA result was measured in
   `rna_refine_delta`, so RNA used an always-open gate.  Report this as an
   ungated candidate result and add a separate final-deployment evaluation with
   the calibrated gate.

4. **Loading a checkpoint can mutate its learned scale before step zero.**
   Delta phases overwrite `*_log_correction_scale` from current YAML after
   loading (`train_prmpnn.py:2030-2041`, `2065-2074`).  A no-update validation
   is therefore not guaranteed to evaluate the checkpoint that was loaded.
   Reset only for an explicitly from-scratch stage, never implicitly for a
   loaded checkpoint.

5. **Training and standalone evaluation reconstruct behavior from different
   configuration sources.**  Training instantiates from current YAML before
   loading weights, whereas evaluation preferentially uses checkpoint model
   config for several fields (`train_prmpnn.py:1940-2009`,
   `evaluate_prmpnn.py:430-512`).  Define one reconstruction function and use
   it in both entry points.

6. **The configured helpful-correction gate target is ignored by the main
   target-scoped loss.**  `target_scoped_acceptance_loss` hard-codes gate
   positives as native-interface prior errors (`losses.py:185-238`) and has no
   gate-target argument.  Thus `rna_repair_gate_target: helpful_correction`
   and the gate-stage override in `train_prmpnn.py:2075-2082` do not control
   this path.  Pass the target mode and compute labels from the frozen
   candidate action actually deployed.

7. **Protein and RNA gates are trained under inconsistent label semantics.**
   The config requests Protein `interface_prior_wrong` but RNA
   `helpful_correction` (`benchmark_minimal_bilateral.yaml:172-177`), while the
   shared acceptance implementation currently reduces both to prior-wrong.
   Each independent head needs an explicit side-specific helpful-action label;
   prior error detection alone cannot distinguish repairs from regressions.

8. **Gate metrics do not match probability-gate deployment.**  reported F1,
   recall and false-positive rate use a fixed 0.6 decision threshold, but the
   default `probability` policy applies the continuous probability as residual
   amplitude (`minimal_bilateral.py:827-850`).  Add action-weighted metrics and
   evaluate exact deployed logits; do not use threshold F1 to select a
   continuous gate.

9. **Native-partner identification has a deployment distribution shift.**
   The identification branch fixes every partner token to native targets
   (`engine.py:1365-1384`), while formal generation uses partial/generated
   histories.  Use native context only for physical identification, then
   require a distinct generated-history calibration stage before promotion.

10. **The partner counterfactual can cross chain boundaries.**  A global
    `torch.roll` reassigns tokens across all partner residues
    (`engine.py:1472-1482`).  This can create negatives from a different RNA or
    protein chain and changes chain-composition context.  Permute independently
    inside each partner chain and only among causally visible contact sites.

11. **The rolled counterfactual is not guaranteed to change identity.**  With
    repeated bases or residues, many active edges retain the same token and
    contribute a nominal contrast with no intervention.  Construct a
    deterministic within-chain derangement where possible and mask unchanged
    edges from the contrast denominator.

12. **Counterfactual supervision has no causal-effect acceptance check.**  The
    logged pair contrast stayed near `0.744` through multiple runs, yet training
    continued.  Before formal training, require a fixed Val counterfactual
    panel to show non-zero partner-induced logit/margin RMS in both directions;
    otherwise the partner path is operationally dead.

13. **The pair scorer receives the target-side prior distribution as a direct
    shortcut.**  `pair_view` broadcasts both Protein and RNA distributions to
    both directional heads (`minimal_bilateral.py:140-160`).  This is required
    for the recovered legacy checkpoint, but a new model must separate target
    confidence/calibration features from partner-identity compatibility so a
    target-prior shortcut cannot satisfy the identity objective.

14. **Geometry-only is not sequence-information-free.**  Hidden partner sites
    receive `structure_only_logits` proposals in `visible_distribution`
    (`minimal_bilateral.py:232-250`).  This is legitimate prior conditioning,
    but the task name is misleading and confounds geometry-only causal claims.
    Rename/report it as structure-prior context and add a true identity-neutral
    ablation.

15. **Known-partner does not provide audited native full-atom chemistry in the
    formal path.**  Formal `safe_only` uses backbone/sugar-phosphate anchors and
    hand-built pseudo-atom probes (`geometry.py:175-250`, config line 75).
    Therefore claims about known-partner side-chain/base atomic recognition are
    unsupported.  Keep safe-only formal results, and add a clearly separate
    fixed-partner full-atom condition with leakage checks.

16. **Normalized edge aggregation erases contact density from the correction.**
    `_edge_weights` sums to one per target (`minimal_bilateral.py:252-261`),
    while only the gate later sees neighbour count.  A single weak edge and a
    dense coherent interface can yield the same correction magnitude.  Give
    the directional head an explicit degree/coherence statistic or a bounded
    sum/sqrt-degree aggregation, and use the same aggregation in training and
    inference.

17. **Pair correction and gate see different sufficient statistics.**  The
    pair/candidate field uses normalized weighted messages; the gate receives
    added count and minimum-distance channels (`minimal_bilateral.py:646-675`).
    The gate can identify a dense interface that the candidate cannot express.
    Move degree/coherence into the shared fixed representation consumed by the
    directional candidate head as well.

18. **The correction trust region can be four times larger than documented per
    head.**  Candidate deltas are tanh-bounded by 2.0 Protein / 1.5 RNA, then a
    learned scale is allowed up to 4.0 (`benchmark_minimal_bilateral.yaml:58-69`,
    `minimal_bilateral.py:632-644`, `814-825`).  This permits 8-logit Protein
    and 6-logit RNA interventions and makes preserve failures likely.  Define
    one side-specific final bound after scaling, and monitor saturation.

19. **The learned scale clamp has a zero-gradient boundary.**  `exp().clamp`
    (`minimal_bilateral.py:823-825`) silently freezes amplitude once it reaches
    the cap.  Use a smooth bounded parameterization and serialize the final
    effective scale.

20. **A single oversized complex can destroy a long run.**  The corrected run
    died at step 153 after reaching 21.34/21.49 GiB.  Current sampling has no
    preflight memory budget or recoverable oversized-example policy.  Estimate
    graph/prior memory before forward, route oversized Train examples through a
    declared smaller refinement-position chunk or skip them with an audited
    count; never alter Val membership or metrics.

21. **Loss partitions are equally summed regardless of partition support.**
    Repair margin, repair CE, preserve KL and outside identity are each means
    over their own subset and then summed (`losses.py:200-245`).  A complex with
    one repair site can therefore carry the same repair weight as one with many
    sites, causing high-variance updates.  Aggregate numerators and denominators
    over the selected complex/site batch before applying declared side-specific
    weights.

22. **Current refinement training is one-directional while promotion is judged
    bilaterally.**  `protein_refine_delta` updates only Protein and reports RNA
    identity; `rna_refine_delta` opens only RNA.  A final model needs separately
    optimized directional candidates followed by a no-cross-gradient joint
    generated-history calibration, with both sides evaluated on one fixed plan.

## Repair groups and acceptance checks

1. **Reproducibility/contract group:** items 1-5.  Acceptance: loading and
   no-update evaluation reproduce identical logits and sequences across train
   and evaluation entry points; an intentionally mismatched schema fails
   before model execution.
2. **Gate/deployment group:** items 6-8, 18-19.  Acceptance: gate labels equal
   actual helpful actions; candidate, gated and deployed fields are identical
   between training validation and standalone evaluation; regressions are
   explicitly bounded.
3. **Partner causality group:** items 9-14.  Acceptance: chain-safe deranged
   counterfactuals change only visible partner identities, and both directional
   margins respond on a fixed Val causal panel.
4. **Representation/aggregation group:** items 15-17.  Acceptance: formal
   safe-only claims remain honest; correction receives bounded degree/coherence
   information and preserves rigid-transform invariance.
5. **Optimization/resource group:** items 20-22.  Acceptance: no OOM on a
   complete Train epoch-equivalent schedule, loss denominators are logged, and
   Protein/RNA parameter partitions have zero cross-side gradients.

Only after all critical groups pass may the next formal training start.  The
first formal comparison remains the fixed Val-201 protocol; Test is locked.

## Implementation progress

- Contract group, partial: new checkpoints now serialize
  `pair_view_schema`, both directional runtime stages and gate policies;
  training and standalone evaluation reject a declared pair-view schema
  mismatch. Standalone evaluation restores the serialized directional stage.
  Legacy checkpoints remain readable for the protected reference only.
- Scale mutation fixed: loading a checkpoint no longer silently resets either
  learned correction scale before step-zero validation.
- Gate group, partial: `target_scoped_acceptance_loss` now accepts the declared
  side-specific gate target and candidate action. A direct constructed check
  confirms a prior-wrong but harmful candidate is negative under
  `helpful_correction` and positive under `prior_wrong`.
- Deployment validation fixed: training validation now enters an explicit
  deployment runtime (`directional_stage=all` on both sides) and restores the
  training stage afterwards. Standalone evaluation exposes an explicit
  `--runtime-stage` selector and defaults to deployment. A retained-checkpoint
  direct check completed without mutation: the Protein deployment gate was
  active (`mean=0.545`) rather than the phase-dependent always-open candidate
  gate. The selected one-complex case contained only one already-correct RNA
  design site, so it is a runtime-path check, not an RNA-effect estimate.
- Partner-causality group, partial: every counterfactual path now uses one
  chain-local visible-token derangement. Hidden tokens are unchanged, tokens
  never cross chains, and repeated identities are forced to change. A direct
  tensor check passed; the fixed Val causal-effect check is still pending.
- Local `pytorch-clean` compilation passed for all modified modules. Formal
  training remains prohibited until the remaining groups and direct checks are
  complete.
- Directional gradient ownership fixed: selecting one direction now freezes
  every parameter and correction scale owned by the opposite head. Optimizer
  construction uses stable ownership rather than transient `requires_grad`
  state, and the refinement engine raises immediately if an opposite-side
  gradient exists. The remote real-batch check
  `audit_cross_gradient_fixed_seed20270309` completed one RNA refinement
  update with RNA gradient norm `1.589`, Protein gradient norm exactly `0`,
  finite losses, no NaN/OOM and `test_accessed=false`. This also removes the
  previously accumulating unstepped opposite-head gradients, a concrete cause
  of long-run memory growth. A complete epoch-equivalent memory check remains
  required before closing the resource group.
- Target-scoped loss denominators fixed: repair margin, repair CE,
  preservation KL and off-interface identity now accumulate per-site
  numerators and divide by one shared selected-site denominator before their
  declared weights are applied. The previous independent subset means allowed
  one sparse repair to carry the same raw mass as many preservation sites.
  The denominator and all partition counts are emitted in every training
  event. Remote Protein direct check `audit_site_denominator_seed20270310`
  used four sites (3 repair, 1 preserve), reported denominator 4, finite loss,
  Protein gradient norm 4.314 and RNA gradient norm exactly 0; no NaN/OOM or
  Test access.
- Correction-scale and aggregation contracts fixed. Legacy hard-clipped
  physical scales are migrated exactly into a renamed bounded-sigmoid
  parameterization, so the old value is preserved while gradients remain
  finite near the cap. Each directional head now owns zero-initialized,
  smoothly bounded degree and coherence gains; migration is output-identity,
  and Protein/RNA learn separate aggregation laws. The rejected fixed
  square-root multiplier is not reintroduced.
- A 20-update remote memory run completed PASS with no NaN/OOM, zero
  cross-side gradients and peak observed allocation about 4.4 GiB. Formal
  Protein refinement is now active as
  `prmpnn_formal_protein_smoothagg_seed20270312`: fixed Val-64 at step 0 was
  +0.296 pp Protein and identity RNA; the first two true updates are finite,
  use denominator 4, and report RNA gradient exactly zero. Test is locked.
- The first formal Protein continuation was stopped/rejected at step 117:
  fixed Val-64 moved from +0.296 pp at step 0 to -0.220 pp at step 50 and
  -0.013 pp at step 100. Source/event audit found that refinement randomly
  changed partner condition despite fixed partial-partner deployment, and only
  28/117 updates had the intended 2 repair/1 preserve/1 outside partition.
  Refinement now hard-matches partial_partner and retries until all four quotas
  are present. A remote real-batch check passed the exact 2/1/1 partition with
  finite gradients and zero RNA leakage; the corrected formal run is active.
