# PRMPNN recovery research log (2026-11-22)

## Scope and invariants

The user explicitly resumed the research work. The old timed job remains paused.
Only the active `cluster_disjoint_v1` Train/Val manifests and official/registered
frozen priors are in scope. Test is locked. The historical ambiguous retrains
are excluded. The intended outcome is joint, single-side and local/global
free-running sequence design; prior-first shell-0 refinement is only one
deployment policy, not a substitute for the entire task matrix.

## Preflight observations (not new training)

- Remote: RTX 2080 Ti (22.5 GB reported), no compute process before work began.
  Local and remote core source/config MD5 checks matched before changes.
- The current `benchmark_minimal_bilateral.yaml` sets
  `prior_then_bilateral_refine: false`; the selected checkpoints serialize
  `true`. Replay must use the checkpoint's full effective configuration.
- `runs/prmpnn_rna_direct_step50_fullval205/best.pt` and `last.pt` both store
  `step=0`. Its +5.269 pp RNA result is the initialized prior checkpoint's
  evaluation, not evidence that this run completed 50 optimization steps.
- The retained Protein identification checkpoint is step 100. Its stored
  `code_version` differs from the current source digest: the replay below is
  a *current-code re-evaluation*, not a bit-identical historical reproduction.
- Existing targeted tests in `test_evaluation_protocol.py`,
  `test_data_and_prior.py`, and `test_adapter.py` pass. The broader preflight
  exposed 10 failing tests, chiefly legacy wrapper mocks missing the new
  `start_rollout` API, plus a task cross-product expectation. These failures
  must not be reported as a green suite.

## Fixed checkpoint re-evaluation, no optimization

Checkpoint: `runs/prmpnn_protein_native_consistent_identification_seed20270404/best.pt`.
The effective YAML was extracted from the checkpoint into
`/tmp/prmpnn_recovery_identification_config_20261122.yaml`.
Run: `--phase protein_refine_delta --steps 0 --val-count 205
--val-seed 20261190 --validate-at-start` with a single shell-0 sweep.
Actual eligible Val complexes: **201**, not 205. Output:
`runs/recovery_replay_val201_20261122/PROVENANCE.json`.

| Side | Overall prior -> model | Improvement | Interface improvement | Candidate repairs / regressions |
|---|---:|---:|---:|---:|
| Protein | 0.479773 -> 0.487238 | +0.747 pp | +1.065 pp | 52 / 43 (807 refinement sites) |
| RNA | 0.551066 -> 0.603757 | +5.269 pp | +5.190 pp | 32 / 22 (284 refinement sites) |

These are per-complex macro means on one joint/interface-block/partial-partner
generated-history plan. They are **not** all-task results, and the candidate
counts are not a macro improvement ceiling. Test was not opened.

The per-complex generated rows were re-emitted by a metrics-only change and
reported with 5,000 paired complex-level bootstrap replicates in
`runs/recovery_val201_paired_20261122/paired_recovery.json`.
Protein overall macro delta +0.747 pp has 95% CI [-0.038, +1.990] pp
(micro +0.151 pp); interface +1.065 pp has CI [-0.609, +2.863] pp
(micro +0.560 pp). RNA overall macro delta +5.269 pp has CI
[-0.320, +10.880] pp (micro +1.919 pp); interface +5.190 pp has CI
[-0.395, +10.799] pp (micro +2.188 pp). All intervals include zero;
none establish a stable improvement from this one-seed, one-task panel.

An intervention-only diagnostic replaced the generated RNA partner with native
RNA in both adapted and matched prior refinement on the fixed Val64 plan.
Protein changed from +0.207 pp overall, 19 repairs / 14 regressions in the
stored Val64 reference to +0.236 pp, 20 repairs / 14 regressions.
`runs/recovery_native_partner_diagnostic_val64_20261122/PROVENANCE.json`.
Native RNA is an oracle input for the joint task; the diagnostic is **not** a
formal improvement and changes the control as well. It does not support the
claim that generated-partner noise alone explains the Protein bottleneck.

## Falsifiable next decision

Hypothesis: Protein candidate coverage is limited by how the native
compatibility contrast and generated-history repair/preservation objectives
interact, not by the acceptance gate alone. A matched Train-state audit must
separate native/generated/identity-only interventions, recompute sequence-
dependent prior states, and inspect per-site margins, repairs, regressions and
same-parameter gradient alignment. If a candidate changes with partner
identity but cannot improve its generated-history repair coverage without
regression, stop gate tuning and examine safe-geometry coverage/candidate
representation or the learning target. If the candidate improves yet
deployment loses it, fix action semantics before changing representation.

Only a predeclared, bounded comparison against the fixed checkpoint and the
same Val plan justifies a new training run. Reject a modification when repairs
do not outpace regressions or the frozen RNA behavior regresses. Preserve all
failed runs and report uncertainty over complexes, not selected tokens.

### Bounded joint-objective feasibility check (declared before run)

**Fact:** The interrupted joint native/generated objective previously passed
syntax checking only. A fresh one-update Train smoke with a fixed 8-case Val
plan completed and wrote nonempty losses/gradients; it is a wiring check, not
evidence of generalization.

**Hypothesis:** On the same Train samples, a generated-history
repair/preservation objective plus a separately recomputed native-vs-deranged
partner contrast can retain the native identification signal while extending
the Protein candidate's useful coverage.

**Intervention:** Initialize from the retained Protein step-100 checkpoint;
freeze RNA, use `protein_refine_delta`, `native_partner_counterfactual_only`,
counterfactual weight 1, LR 1e-4; hold the Val64 plan/seed 20261190 fixed.
Stop at 25 updates for the first comparison. The historical checkpoint on
this panel had Protein 19 candidate repairs / 14 regressions,
+0.207 pp overall; RNA +3.683 pp overall.

**Falsification / stop:** If at step 25 Protein candidate repairs do not exceed
19 while regressions remain at most 14, or the actual Protein macro effect is
nonpositive, or frozen RNA changes, do not continue this direction. If it
passes, require a second fixed-panel check and ultimately full Val before
any model promotion. Loss decline alone never passes the gate.

**Observed:** The 25-step run completed at
`runs/recovery_joint_objective_val64_step25_20261122`. Step 25 Protein
candidate/actual had 20 repairs and 15 regressions (net 5, unchanged from
19/14 at step 0), overall delta +0.115 pp versus +0.207 pp at step 0.
RNA remained +3.683 pp. The best checkpoint is step 0. The declared
regression bound was violated and overall performance fell: **stop this
direction; do not prolong the run or promote the checkpoint**. This
does not prove two-objective forgetting; the measured effects are small
and several mechanisms remain possible.

### Train-only state-consistent input audit

`scripts/audit_refinement_partner_train.py` replays frozen prior-first
sequences on eight eligible Train complexes and compares generated,
native, and within-chain deranged RNA while holding Protein tokens, prior
query, mask, and geometry fixed. It recomputes the entire RNA wrapper state
for each sequence. Output:
`artifacts/recovery_refinement_partner_train8_20261122.json`.

Among 29 audited Protein sites, 13 have prior-wrong top-1. The native and
generated partner views each yield zero repairs / four regressions;
the deranged view yields zero repairs / zero regressions. Native-vs-generated
candidate RMS is 0.0163, while native-vs-deranged candidate RMS is 0.272,
but the corresponding pair-primary RMS is only 0.00410. These are Train-only,
small-sample diagnostics, not generalization estimates. They show that the
rich auxiliary path responds strongly to an artificial sequence perturbation
without showing that it responds *usefully*; synthetic negative ranking is
not evidence of biological binding nor of sequence recovery. Before further
training, measure this on more Train samples and explicitly test whether
geometry/candidate/target supervision can produce useful Protein decisions.

The same diagnostic expanded to 32 eligible Train complexes / 122 sites
(`artifacts/recovery_refinement_partner_train32_20261122.json`):
generated and native partner each produced 9 repairs / 13 regressions;
deranged partner produced 4 repairs / 5 regressions. The native-versus-
generated candidate RMS was 0.00964, versus native-versus-deranged 0.262;
the corresponding pair-primary RMS values were 0.00144 and 0.00381.
The mean native-minus-deranged target log-probability was **-0.0744**,
opposite the proposed positive-contrast direction on these selected
Train sites. This is a diagnostic subset, not a binding experiment or
a claim about full-Train recovery. It does, however, reject the idea
that amplifying the present native-vs-synthetic-decoy objective by itself
is a justified route to more Protein repairs.

## Controlled structural candidate experiment (predeclared)

**Fact:** On 32 Train complexes the rich candidate changes markedly when RNA
is deranged, yet the Protein pair-primary message is almost invariant
(native/deranged RMS 0.00381) and native/generated produce identical 9
repairs and 13 regressions at 122 sites. The prior 25-step mixed objective
did not improve net repairs.

**Hypothesis:** An explicit, zero-initialized, distance-binned 20x4
Protein/RNA compatibility table will make a small, *identifiable* partner
interaction learnable from genuine Train target labels. It is doubly centred,
so it cannot become a standalone Protein unary sequence predictor; RNA
parameters and outputs remain unchanged. This is a capacity experiment, not
a claim that the current data contain enough information for +10 pp.

**Falsifying measurements:** At initialization old/new logits and candidate
fields must match bitwise; changing only a visible RNA token with frozen
decoder states recomputed must change Protein pair/candidate fields after a
nonzero learned table, but changing an ungenerated RNA token must not.
On a Train-only small panel the pair path must have nonzero target-gradient
and demonstrate learnable target rank without regression explosion.
With the inherited checkpoint, same fixed Val64 plan and budget, the new
stage must improve Protein net candidate repairs over the 19/14 reference,
keep RNA bitwise unchanged and preserve off-interface identity; otherwise
stop. The comparison uses generated-history target supervision only, not
native-vs-deranged contrast, and will not select using Test.

**Observed:** Implemented the zero-initialized, geometry-binned Protein
20x4 contact table as an optional independent head, with strict old-checkpoint
migration. Held all other learned parameters frozen. The one-update smoke
changed only the new table and passed the targeted tests. At step 50 on the
fixed Val64 it gave 17 repairs / 15 regressions and -0.096 pp overall;
at step 100 it gave 16 repairs / 17 regressions and -0.243 pp overall.
RNA remained +3.683 pp. `best.pt` is step 0, and the step-100 table
(`last.pt`) is **rejected**. On a 32-complex Train diagnostic panel its
native/deranged pair-response RMS grew from 0.00381 to 0.103, yet
generated-partner repairs/regressions shifted from 9/13 to 9/14. Thus
forcing identity sensitivity is not enough for useful Protein recovery.

## Next structural positive control (predeclared, Train first)

**Fact:** Existing Protein candidate probes only score pseudo side-chain
points against RNA sugar/phosphate anchors; the RNA candidate probes score
pseudo base points against Protein backbone anchors. Neither retains the
joint candidate-side-chain/pseudo-base spatial relationship for each
(amino-acid, nucleotide) pair. The global 20x4 table cannot represent
complex-specific geometry and has failed.

**Hypothesis:** A small zero-initialized pair-specific contact-geometry head
using only deterministic pseudoatom templates and identity-neutral safe
frames can express conditional compatibility missing from the old table.
Only the Protein direction is trained; RNA output and old checkpoint
behavior must remain identical at initialization.

**Falsification / stop:** Verify safe-atom-only inputs, rigid-transform
invariance, future-token causal masking and target-gradient; test whether a
small Train-only panel can increase candidate correct top-1 under genuine
generated partner histories without greater regression. If not, stop
before any Val-driven architecture selection. If the Train control works,
run one fixed Val64 confirmation and one full eligible Val201 comparison
with component-aware paired intervals. Test remains locked.

**Observed:** The optional pair-specific safe pseudoatom geometry was
implemented with zero-init Protein-only scoring and strict checkpoint
migration. Targeted geometry and causal tests pass. A 100-update Train-only
8-complex capacity control (`runs/recovery_pair_geometry_train8_20261122`)
had unchanged Protein macro improvement +0.917 pp and 5 repairs / 8
regressions at steps 0, 50 and 100; the retained checkpoint was step 0.
The independent Train32 audit showed 9/13 repairs/regressions both before
and after; native/deranged pair-response RMS rose only from 0.00381 to
0.00536. The head had gradients and nonzero weights but did not learn
useful candidate decisions. Per the predeclared rule, **stop this candidate
and do not use Val to promote or tune it**. Both rejected experimental
checkpoints and negative results are preserved. The two structural attempts
have not delivered a better model; the original inherited checkpoint
remains the only resultable one.

The historical current-code Val201 comparison now also has a cluster-aware
bootstrap (split-component resampling, 62 components):
`runs/recovery_val201_paired_20261122/paired_recovery_cluster.json`.
Protein overall +0.747 pp has 95% CI [-0.106, +2.169] pp and RNA overall
+5.269 pp has CI [-2.670, +12.032] pp. These are single-checkpoint,
single-task uncertainties, not training-seed uncertainty or proof of gains.
