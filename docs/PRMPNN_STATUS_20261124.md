# PRMPNN: design and evidence status (2026-11-24)

## Decision

There is **no validated bilateral improvement** over the two frozen
single-polymer priors. Select the frozen ProteinMPNN + RNA-MPNN pair
as the current deployable baseline, not an adapter checkpoint.
The approximate +10 percentage point bilateral objective remains
unachieved; Test has not been accessed. A positive Train slice or a
one-seed Val point estimate is not a substitute for a paired, stable
free-running result.

## The intended model

For each designed residue, the correct deployable operation is a
bounded, causal correction to a frozen prior:

\[
L_i(a)=L_i^{\mathrm{frozen}}(a)
 + \mathbf1[\mathrm{safe\ cross\ evidence}_i]\,
   \lambda_s\tanh(f_s(L_i^{\mathrm{frozen}},
   G_{\mathrm{safe}}, H_{\mathrm{visible}})/\lambda_s)_a .
\]

Here \(s\) is Protein or RNA. The prior state is recalculated under
the *current* same-side generated prefix. `G_safe` uses only
sequence-independent geometry; partner identities are legal only for
fixed or already-generated residues. Future native identity,
identity-dependent full atoms on unknown partners, and native
interface labels are excluded. The residual is exactly zero outside
its admitted radius and at zero initialization. A separate action
detector or post-hoc gate is not required.

```mermaid
flowchart LR
    accTitle: Causal PRMPNN decision
    accDescr: Frozen single-polymer priors and legal visible partner context feed bounded sparse residual heads for each direction. Generated decisions are committed before refreshing later priors.
    P["Frozen ProteinMPNN<br/>current Protein history"] --> A["Protein residual<br/>RNA context only if legal"]
    R["Frozen RNA-MPNN<br/>current RNA history"] --> B["RNA residual<br/>Protein context only if legal"]
    G["Safe cross-polymer geometry"] --> A
    G --> B
    H["Fixed or already generated partner tokens"] --> A
    H --> B
    A --> CP["Protein logits + residual"]
    B --> CR["RNA logits + residual"]
    CP --> C["Commit one design token"]
    CR --> C
    C --> P
    C --> R
```

The `normalized_geometry_v1` control is deliberately simpler:
standardized frozen-prior log probabilities, a pooled radial/spatial
geometry summary and neighborhood weight go into one linear
vocabulary-wide residual. Its Protein/RNA heads do **not** read partner
sequence identity. It can establish whether legal opposite-polymer
*geometry* carries transferable signal; it cannot establish that the
model learned RNA-base/amino-acid-specific molecular recognition.
The identity-aware compact and shared reciprocal-chemistry heads are
experimental alternatives, not validated models.

## Closed implementation and protocol faults

- Python process-randomized `hash()` was removed from future mask
  generation. Matched pairs key on complex *and evaluation seed*;
  uncertainty is resampled by split component, not by site.
- Earlier 12 Å audits did not describe an 8 Å Protein head. Among
  162,930 Train120 joint/global Protein design positions, the deployed
  8 Å support covered 14,568; only 9,536 were prior-wrong. A one-step
  direct correction at fixed history is therefore bounded by
  **5.85pp** micro gain. This is not a bound on autoregressive
  cascades or on a genuinely deployed 12 Å head.
- Rollout now commits generated same-side tokens, refreshes both
  priors from real histories, preserves immutable design/fixed masks,
  enforces a unique global decode rank per design token and masks
  future partner identities. Full atoms are admitted only for a
  genuinely fixed known partner.
- Zero initialization, future identity, visible identity, rigid
  geometry, gradient and causal rollout contracts passed; 26 focused
  tests passed after the normalized head was added. These contracts
  show implementation consistency, not biological benefit.
- The first generated-history Protein trainer run wrote a valid
  checkpoint and audit before its final console-print statement
  raised a `json.dumps(..., flush=True)` reporting error. That
  statement was fixed; the saved checkpoint subsequently passed an
  independently executed Train40 rollout and Val205 evaluation.

## Matched observations

All recovery deltas below are percentage points against the direct
frozen-prior control. Macro averages weight complexes equally.
`CI` is a 95% component-clustered bootstrap interval. Unspecified
experiments are teacher-forced or fixed-history site diagnostics,
*not* free-running results.

| Design/evaluation | Protein | RNA | Interpretation |
|---|---|---|---|
| Compact 12 Å, held Train40, step 200 | +0.123pp | -0.180pp | Fails bilateral gate |
| Shared reciprocal chemistry, held Train40, step 200 | +0.123pp | -0.180pp | `best.pt` stayed at step 0 |
| Standardized geometry, extra held Train40, joint/global fixed history (80 fit) | +0.454pp, CI [+0.304,+0.623] | -0.751pp, CI [-1.576,+0.064] | Protein-only geometric transfer |
| Standardized geometry, independent held Train40, joint/global fixed history (160 fit) | +0.238pp, CI [+0.042,+0.432] | +0.672pp, CI [-0.217,+1.661] | RNA-only/known still -0.151pp; not bilateral |
| 160-fit geometry, Val205 joint/global greedy, one seed | -0.163pp, CI [-0.589,+0.293] | -0.263pp, CI [-1.432,+1.169] | No reproducible Val joint gain |
| 80-fit Protein geometry, Val205 known-partner greedy, one seed | -0.518pp, CI [-1.476,+0.493] | frozen | Teacher-forced Train benefit did not transfer |
| Actual frozen-prior generated-history Protein fit, held Train40 known-partner greedy | **+1.647pp**, CI [+0.768,+2.712]; 1,850 repairs/1,282 regressions | frozen | Meaningful Train-only single-side control |
| Generated-history Protein fit, Val205 known-partner greedy, one seed | +0.261pp, CI [-0.663,+1.450]; 2,109 repairs/1,818 regressions | frozen | Favorable point estimate, not a stable Val gain |
| Generated-history RNA fit, held Train40, baseline-history covered sites | frozen | -3.742pp; 94 repairs/141 regressions | RNA head rejected without Val |

The generated-history Protein checkpoint's *Val teacher-forced*
recovery was -0.451pp (CI [-1.086,+0.187]), while its greedy result
was +0.261pp. Reporting the teacher-forced score as a proxy for its
deployment performance would also be misleading in this direction.

For scale, the frozen prior's absolute Val205 greedy macro recovery
was 41.561% Protein on the Protein-only/known-partner plan, and
43.207% Protein / 53.376% RNA on the joint/partial-partner plan.
These are *different tasks* and must not be subtracted from each
other. The generated-history Protein-only model reached 41.823%
Protein; the rejected bilateral geometry model reached 43.044%
Protein / 53.113% RNA on joint/partial-partner.

On the *same first 50 Val known-partner plans* of the earlier
teacher-forced Protein geometry checkpoint, fixed-history gain was
+0.384pp but greedy gain was -0.432pp. The paired difference was
+0.816pp (CI [+0.230,+1.533]). This establishes a meaningful
teacher-forced/free-running gap. It does **not** isolate training
history as the sole cause: different later predictions and error
propagation also matter. The later generated-history Protein
checkpoint used a different Train component draw, so its Val contrast
with the old checkpoint is descriptive, not a single-variable
causal experiment.

The matched-component control is complete. Two geometry-only Protein
heads used **exactly the same 80 fit Train components, 40 held Train
components, model class, 200 optimization epochs, loss and global
known-partner protocol**. Only their training-history source changed:
native causal teacher forcing versus genuine frozen-prior greedy
rollout. In the same 40 held complexes with identical generated
baseline sequences, the teacher-trained head gained +1.085pp greedy
macro (95% component CI +0.261 to +2.069), while the
generated-history head gained +1.647pp (+0.768 to +2.712). The
**paired difference is +0.562pp** (CI +0.112 to +1.032;
micro +0.289pp). This is evidence that the history mismatch is a
real contributor to lost Protein performance, but its correction
alone is much smaller than the desired bilateral +10pp and does
not solve RNA generalization. See
`artifacts/audit/matched_generated_vs_teacher_train40_20261124.json`.

The RNA generated-history run fit 79 complexes at +3.211pp on covered
sites, yet its 40 held Train complexes fell -3.742pp; its first 10
free-running complexes averaged -19.489pp, with two severe outliers.
No RNA or combined checkpoint was promoted.

## Evaluation boundary and reproducibility

The two later full-Val evaluations each include all 205 Val
complexes, one declared evaluation seed and exactly paired prior/
adapter runs for their **specified global task only**. They are
exploratory development evaluations, not a complete multi-seed
multi-task certificate. Earlier Val diagnostics influenced model
development; their later use is not a fresh, untouched validation
split. The historical edge-residual full matrix is incomplete and
used an obsolete protocol; it is not substituted for a valid result.
Test remains locked until a model and configuration are frozen.
No local/interface-block, ordering-sensitivity or three-seed Val
matrix is claimed for a candidate that failed bilateral promotion.

Key records:

- `docs/EDGE_RESIDUAL_ROOT_CAUSE_20261123.md`: original radius,
  identifiability and evaluation faults.
- `docs/COMPACT_EDGE_MODEL_20261123.md`: model contracts and
  experiment-by-experiment details.
- `artifacts/audit/generated_geometry_train80_held40_20261124.pt` and
  `.json`: Train-fitted Protein checkpoint and 40-component evidence.
- `artifacts/eval/generated_geometry_held40_free_20261124.json`:
  full Train40 paired greedy evaluation.
- `artifacts/eval/generated_geometry_protein_known_val205_seed20261190_20261124.json`
  and
  `artifacts/audit/generated_geometry_protein_known_val205_seed20261190_summary_20261124.json`:
  Val205 Protein-only records and corrected pairing.
- `artifacts/audit/teacher_geometry_matched_train80_held40_20261124.pt`,
  `artifacts/eval/teacher_geometry_matched_held40_free_20261124.json` and
  `artifacts/audit/matched_generated_vs_teacher_train40_20261124.json`:
  exact-component single-variable training-history control.
- `artifacts/eval/normalized_bilateral_joint_val205_seed20261190_20261123.json`:
  rejected bilateral candidate's Val205 joint task.

Do not extend the Val matrix or unlock Test for a candidate that fails
the bilateral Train gate. The remaining useful work is to determine
whether a legal partner-identity representation and an RNA
generated-history objective can improve *independent* Train
components without severe RNA regressions; only then freeze the
candidate and run matched multi-seed Val tasks.

## Candidate-atom continuation (Train only)

The subsequent investigation confirmed a structural defect in the
normalized geometry adapter: even for a fixed, known partner, neither
partner identity nor its legal full atoms can change its output.
Fit-Train RNA base templates, fixed Protein atom/identity features,
candidate-query ranking, exact prior-step logging and on-policy
history checks are now implemented and tested. One RNA-only,
fixed-Protein ranking candidate gave outer Train40 greedy macro
+4.274pp, but its component 95% interval was [-2.839,+12.739]pp,
and an individual small component regressed -69pp. A separate
inner-selected on-policy iteration retained the initial checkpoint;
coupling each candidate contact to its *own* Protein residue
identity also failed its inner Train gate. These are not a bilateral
result, and neither was promoted to Val. The frozen priors remain
selected; Test remains locked. Reproducible controls, information
boundaries and the latest negative result are in
`docs/CANDIDATE_ATOM_ROOT_CAUSE_20261124.md`.
