# PRMPNN candidate-atom audit (Train only, 2026-11-24)

## Correction: stale remote task-builder import

The remote repository contains an obsolete root-level
`train_prmpnn.py` (SHA-256
`1ca2fe39a98f7d571886a969281a427ef12ab92fe0f1e8684a7ebcca26aa7c75`)
alongside the current `scripts/train_prmpnn.py` (SHA-256
`1367d47724c7a421c87de03c38a831330056fcf0fe2a812149fd657c0269b3f9`).
Several candidate-atom scripts prepended the repository root before
`scripts/` and thus imported the obsolete `_prepare` in their **remote**
experiments. The stale builder lacks the requested candidate-pair
geometry, among other task-protocol changes. Those old candidate-atom
artifacts are archived as historical diagnostics but are **not
eligible for promotion or comparison** against states constructed
under the corrected builder. The older caches did not record a
task-builder source hash.

The affected entrypoints now prioritize `scripts/`, assert the loaded
source path and reject old caches without a matching builder hash.
The fresh `bilateral_pair_v1` experiment regenerates Train states
using only the current builder. Previous sections below describe
historical observations, not validated results under that corrected
builder. Val and Test remain locked.

## Decision boundary

The direct frozen ProteinMPNN + RNA-MPNN pair remains selected.
The new atom-conditioned candidate head is **not** a validated bilateral
model. Its RNA-only/known-Protein results are exploratory, component-
isolated Train controls. No new Val or Test run was used to select it.

## What was structurally wrong

The earlier deployed `normalized_geometry_v1` RNA and Protein heads
only read frozen-prior log probabilities and ten pooled, identity-
neutral spatial features. Changing a *legally fixed* partner token or
any of the full-atom channels leaves the head's output **bitwise
unchanged**, even when its geometry projection is nonzero.
`tests/test_compact_edge.py` contains this explicit intervention. That
model can discover geometric prior calibration, not base-specific
Protein/RNA recognition. The legacy RNA chemistry descriptor also
encodes the donor and acceptor fields identically for A/C/G/U. A
scalar "has donor/acceptor" property cannot describe which atom can
face which protein group.

The Train-only candidate control instead takes a complete RNA base
atom template from a **fit Train component**, aligns it at each target
site using only identity-neutral sugar atoms, and measures its
candidate-specific donor/acceptor distances to *fixed* Protein atoms.
The initial head pooled atom contacts and amino-acid identities
**separately**, however. That erases which residue supplies a specific
atom contact. An additional, explicitly identity-coupled feature
`[target site, candidate base, atom contact channel, partner amino acid]`
now ties the fixed partner identity to the *same edge* before pooling.
This is a mechanistically distinct architecture under Train evaluation,
not yet an accepted model.

A target base's native atom coordinates and identity are never read as
model features; Protein native full atoms are masked when that Protein
position is designable. Synthetic unknown-partner, fixed-atom
intervention and rigid-transform tests pass in
`tests/test_candidate_atom_contact.py`.

```mermaid
flowchart LR
    accTitle: Legal known-partner candidate decision
    accDescr: Fit-Train base templates are aligned from the target sugar, compared only with truly fixed Protein atoms and identities, and used to score each candidate against the current frozen RNA prior.
    S["Target RNA sugar backbone"] --> T["Four fit-Train base templates"]
    T --> C["Candidate-specific atom distances"]
    P["Fixed Protein atoms and identities"] --> C
    C --> H["Shared candidate-query head"]
    R["Frozen RNA-MPNN<br/>current generated history"] --> H
    H --> O["Bounded residual + prior"]
    U["Unknown/designable Protein native atoms"] -. "masked" .-> C
```

This branch is **not yet deployable for joint/partial-partner tasks**:
designed Protein sidechains have no legally known native full-atom
coordinates. A safe generated-partner candidate representation would
need to be trained and validated separately before deployment.
`fixed_partner_full` is a diagnostic input condition here, not a
geometry-only or joint result.

## How much information is present?

`scripts/audit_base_contact_opportunity.py` uses the native base atoms
only for **analysis labels**, never to determine a model edge or
generation order. It defines a deliberately narrow label: a canonical
base donor/acceptor atom within 4.5 Å of a Protein sidechain N/O.
It does not include all aromatic, Hoogsteen, sugar/backbone or
long-range interactions and is **not** an upper bound on total
attainable recovery.

| Train subset | RNA design | Safe 12 Å covered | Native base-contact label | Prior-wrong at native base contact | Candidate-predicted atom evidence | Prior-wrong with predicted atom evidence |
|---|---:|---:|---:|---:|---:|---:|
| 80 fit components | 6,930 | 4,433 (64.0%) | 1,502 (21.7%) | 840 (12.1%) | 3,055 (44.1%) | 1,636 (23.6%) |
| 40 held components | 4,278 | 1,844 (43.1%) | 562 (13.1%) | 323 (7.6%) | 1,205 (28.2%) | 677 (15.8%) |

The candidate-atom eligibility is calculated without native target
atoms and recovers 500 of the 562 held native contact labels, but
also admits many other sites. Merely expanding a 12 Å backbone graph
does not create base-discriminative Protein contacts. The unequal
Train/held contact prevalence is a measurable distribution shift.
The opportunity fractions do not establish that a model can
reliably repair those prior errors or that +10pp is achievable.
See `artifacts/audit/base_contact_opportunity_train80_held40_20261124.json`.

## Controlled learning results

All rows below compare with the same frozen prior and use Train
component isolation. A macro percentage point delta is averaged by
component; CIs resample components. The static-site rows use the
**frozen prior's actual greedy history**, not the adapted model's
history. `rep/reg` means repairs/regressions.

| Control | Held Train result | Interpretation |
|---|---|---|
| 80-fit simple linear contact field, held40 static covered sites | -0.168pp, 42/40 rep/reg | Fits Train (+2.264pp) but not reliably held |
| 160-fit explicit Protein donor/acceptor roles, independent held40 static covered sites | +0.067pp, CI [-0.711,+0.927], 38/34 | Chemical role path works, gain uncertain |
| Candidate-query MLP, 209-component fit pool, held40 static overall | +0.093pp, CI [-1.864,+2.230], 92/74 | Larger MLP and more data do not resolve directionality |
| Same MLP, self-generated greedy RNA on held40 | +1.629pp, CI [-5.492,+9.662], micro +3.020pp, 285/181 | Free-running effect is unstable |

The MLP's fit-subset gain must **not** be reported as transfer.
Disabling fixed Protein identity on the held static states decreased
macro recovery by 1.119pp, but the paired CI still includes zero;
disabling atom contacts had almost no net static effect. Free-running
identity/contact interventions also have wide component uncertainty.
These are mechanism probes, not matched-information formal baselines.

CE is not an adequate checkpoint-selection surrogate in this setup:
on 20 additional inner Train components, the CE-trained head improved
NLL while **every** inspected checkpoint reduced top-1 recovery. The
inner rule consequently selected the exact zero-residual prior. With
the *same cached fit/inner/outer states and initialization*, replacing
CE's main term with a candidate-vs-best-incorrect ranking objective
selected epoch 100 instead: inner +1.130pp and outer40 static
+0.839pp (CI [-0.141,+1.893]; 56/37). This is evidence of an
objective/decision mismatch, not evidence of bilateral success.

The inner-selected ranking head produced outer40 **RNA-only** greedy
macro +4.274pp (95% component CI [-2.839,+12.739]), micro +3.746pp,
246 repairs/117 regressions. A cluster bootstrap of its micro delta
also includes zero (approximately [-0.089,+9.896]pp). Sixteen
components improved, eleven worsened and thirteen were unchanged;
the range includes +100pp and -69pp on short RNA chains. Free-running
outcomes are highly sensitive to early token changes. Neither
static accuracy nor NLL can serve as the free-running result.
See `artifacts/audit/candidate_atom_mlp_matched_rank_20261124.json`
and `artifacts/eval/candidate_atom_mlp_matched_rank_free_20261124.json`.

## Why a final generated sequence is not the rollout history

The archived decoder refreshes the whole already-generated prefix
after every committed token. Passing the *final* generated RNA tokens
through one apparently rank-causal `forward_teacher_forced` call
does **not** reproduce the logits that were available at each decision:
the maximum differences on three Train complexes were 0.593, 0.755
and 0.774 logits. By contrast, recomputing the entire frozen decoder
at **each exact prefix state** matches the generation cache within
1.1e-6 logits. This distinction was checked in
`scripts/audit_onpolicy_history_parity.py`.

`generate_autoregressive` now records the original frozen-prior step
logits separately from the adapter step logits. A one-iteration
on-policy diagnostic used 100 fit Train components' **actual adapter
generated trajectories** and replay-verified the candidate head's
stored step logits with zero observed error. Continuing the
component-balanced ranking loss did **not** improve the independent
Train inner free-running score: epoch 0 was +3.125pp, versus
+2.920pp at epoch 5 and +2.155pp at epoch 20. The inner selection
retained epoch 0; outer40 is unchanged at +4.274pp, with the wide
confidence interval above. This rules out a simple one-step
frozen-prior-to-adapter history adjustment as a sufficient solution,
while avoiding an invalid final-sequence reconstruction.
See `artifacts/audit/candidate_atom_onpolicy_inner20_outer40_20261124.json`.

## Explicit atom-contact x partner-identity correspondence

The initial atom-aware candidate head still combined two independent
node summaries: atomic contact fields and the distribution of Protein
identities nearby. It could not tell whether a *particular contact*
was supplied by the charged sidechain or a different residue. The
follow-up `couple_partner_identity=True` feature retains a
`[candidate base, atom-role/distance channel, partner amino acid]`
tensor for every RNA target, multiplying contact evidence and the
identity of its **own fixed partner residue on each edge before**
node aggregation. Changing a fixed Protein identity now changes the
associated candidate contact feature, even when the uncoupled
atom-only features are unchanged. An unknown/designable Protein
contributes neither native full atoms nor native identity.

Using the same fit/inner/outer Train component IDs, frozen-prior
generated history, deterministic model initialization and ranking
objective, the coupled head's inner20 fixed-history macro deltas
were negative at all eight inspected checkpoints (best evaluated
step: -0.091pp; epoch 25: -0.199pp). The predeclared selection rule
therefore chose the exactly zero residual at epoch 0. The outer40
was not used to rescue another epoch, and no coupled-model
free-running or Val number is claimed. The intervention fixes an
expressivity defect but **does not by itself establish transferable
biochemical directionality**. Its input size/capacity is also larger
than the uncoupled control; this is an architectural test, not a
perfectly capacity-matched causal effect estimate. See
`artifacts/audit/candidate_atom_coupled_rank_inner20_outer40_20261124.json`.

## Remaining work and provenance

This is a **diagnostic, single-direction known-partner** candidate
model, not a promoted PRMPNN checkpoint. Next architecture work must
provide candidate-dependent evidence under partial/generated partner
histories *without* exposing unknown native full atoms, fit both
directions, and control RNA rollout failures rather than optimizing
static CE alone. It must pass both polymers on component-disjoint
Train greedy generation before any new Val matrix. The Test lock
remains in force.

The remote test suite passes in full after synchronizing its
outdated task-contract test and updating synthetic training tests to
provide a legal fixed partner for categorical pair labels and the
causal rollout API. Those changes do not relax causal masking or
make a rejected model pass promotion; they remove incorrect test
assumptions that an unknown designed partner could supply its
native pair identity.

- `prmpnn_benchmark/candidate_atom_contact.py`: fit-Train base templates,
  legal atom/identity features and zero-initialized candidate-query head.
- `scripts/probe_candidate_atom_train.py`: linear atom/role and
  evidence-scope controls.
- `scripts/train_candidate_atom_mlp.py`: component-balanced generated-
  prior-history CE/ranking objectives and inner-only checkpoint
  selection, including explicit partner-identity-coupled contact
  features. Cache integrity verifies component manifest, feature
  implementation, config and Test status.
- `scripts/eval_candidate_atom_holdout.py`: paired self-history
  Train-only greedy decoding, repair/regression counts and component
  bootstrap.
- `scripts/audit_onpolicy_history_parity.py`: full-prefix reference
  versus recorded prior-step and invalid final-sequence causal pass.
- `scripts/train_candidate_atom_onpolicy.py`: rank fine-tuning on
  genuinely model-generated histories with Train inner free-running
  checkpoint selection.
- `artifacts/audit/candidate_atom_mlp_matched_ce_20261124.json` and
  `artifacts/audit/candidate_atom_mlp_matched_rank_20261124.json`:
  same-state/same-initialization objective comparison.
