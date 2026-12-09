# PRMPNN recovery plan (2026-11-21)

## Fixed facts

- No full-validation bilateral result near 10 percentage points has been
  demonstrated. Ten points remains the target, not a historical baseline.
- The strongest matched fixed-panel result was RNA +6.90 pp overall / +7.42
  pp interface and Protein +0.79 pp overall / +3.41 pp interface on Val-64.
- The same selected candidate generalized on all 201 eligible Val complexes
  at RNA +5.10/+5.11 pp and Protein +0.80/+2.13 pp under one strict shell-0,
  post-prior refinement sweep.
- The older Protein +5.56 pp result used two complexes and did not reproduce
  on the matched Val-64 replay. It is not a rollback target.
- Test remains locked.

## Collapse chain

1. Delta-phase evaluation executed the full RNA candidate while ordinary
   deployment applied a separately trained gate. Candidate and deployed
   metrics were subsequently compared as though they were the same policy.
2. Gate training included many sites where candidate and prior top-1 were
   identical. Those are no-op sites, not negative actions, and their frequency
   made an always-closed gate the easiest BCE solution.
3. Helpful actions were sparse and batches were allowed to remain all-negative
   after only two retries. Positive weighting could not recover information
   that was absent from an update.
4. Helpful-correction labels describe the result of applying the complete
   candidate, but probability deployment applied only `p * candidate`. The
   supervised action and deployed action therefore differed at top-1 decision
   boundaries.
5. Later action-feature and pair-path changes altered checkpoint input or
   behavior contracts. In the most severe regression, 24 causally visible
   partner-distribution channels were zeroed. Restoring them recovered the
   bilateral candidate signal immediately.
6. Shell expansion and repeated refinement propagated local mistakes. The
   validated support is one strict shell-0 post-prior sweep.

## Architecture contract

- Shared representation may encode geometry, atoms, chemistry, distances and
  cross-interface context.
- Protein and RNA have independent candidate heads, gate/action heads,
  correction scales, losses and optimizers.
- A candidate action is defined by a top-1 change relative to the matched
  frozen-prior query under the exact generated history.
- RNA action supervision uses three explicit outcomes: helpful repair,
  harmful/non-helpful action, and no-op. No-op sites do not train the action
  classifier.
- Helpful and harmful action losses are normalized independently. Natural site
  prevalence cannot turn the objective into an always-closed classifier.
- RNA deployment atomically accepts or rejects the complete candidate used to
  make its label. Protein retains its independently validated probability
  policy until a matched full-Val result justifies changing it.
- Deployment is one shell-0 post-prior sweep. Any broader support or repeated
  sweep is a separate experiment and cannot silently alter the retained task.

## Execution order

1. Replay the unchanged step-100 checkpoint on full Val with direct RNA
   candidate execution under current code.
2. Compare it to the completed gated replay on the identical plan and report
   candidate-to-deployment losses in repairs, regressions and regions.
3. Train only the independent RNA action head with action-balanced sampling;
   candidate and all Protein parameters are frozen.
4. Reject immediately if the fixed Val-64 action policy has no repairs, more
   regressions than repairs, or erases the retained Protein effect after the
   declared minimum learning interval.
5. Confirm the selected checkpoint on all eligible Val complexes. Small-panel
   values are diagnostics only.
6. Only after RNA deployment recovers the full candidate gain may Protein
   candidate/action learning be changed. Bilateral promotion requires both
   sides positive on full Val with repairs exceeding regressions.

No threshold search, seed selection, split/mask/decode changes or Test access
is allowed. Results below the bilateral ~10 pp target are evidence about the
remaining bottleneck, not completion.
