# Loop round 1 pre-registration (2026-11-25)

Written before T1 pilot results land. Purpose: force evidence-driven branching
instead of post-hoc rationalization. Facts / hypotheses / falsifying
measurements / stop conditions per the 11-22 discipline.

## Running experiment

T1 = full bilateral_pair_v1 Train-only pilot (fit 140 / inner 20 / held 40,
20 epochs, lr 3e-4), launched 2026-11-25 ~18:10 remote time, PID 461615,
log `runs/bilateral_pair_v1_pilot_20261125.log`,
cache `artifacts/cache/bilateral_pair_v1_pilot_cache.pt`,
report `artifacts/audit/bilateral_pair_v1_pilot_train_only_20261125.json`.
Cache construction dominates early runtime; first `cached_components` line
establishes the rate. GPU 82–92% util, no crash sign.

## Hypotheses and falsifying measurements

### H1 — coverage ceiling
Loss and correction exist only at sites with safe cross edges. RNA design-site
safe-coverage was 43.1% (held) in the candidate-atom audit. If pilot coverage
is similar or lower, a large fraction of positions carries an exactly-zero
residual and +10pp bilateral is structurally unreachable regardless of fit.

*Measurement*: `scripts/audit_pair_evidence_coverage.py --cache
artifacts/cache/bilateral_pair_v1_pilot_cache.pt --output
artifacts/audit/pair_evidence_coverage_20261125.json`
(already on remote). Outputs per task/side: coverage fraction,
prior-wrong-covered fraction, and `ideal_one_step_macro_gain_pp` = the
macro gain if **every** covered prior error were repaired with zero
regressions. Decision rule: if ideal macro gain averaged over the four
directions is below +10pp, coverage expansion (radius, multi-hop, or
non-interface correction) becomes the primary bottleneck, not the network.

### H2 — joint-direction identity starvation
In joint/partial-partner decoding, most partners are undesigned-or-unknown at
the target decode rank, so q = all-hidden structure-only proposal. If the
legal-known edge fraction in joint tasks is small (say <20%), the identity
table E(a,b) marginalizes to near geometry-only there — the exact regime that
already failed Val in normalized_geometry_v1. The two single-side
known-partner tasks do not suffer this.

*Measurement*: same script, `edge_partner_legal_known_fraction` per task/side
plus partner-proposal entropy in nats (max: protein 2.996, rna 1.386).
Decision rule: if joint legal fraction is low **and** pilot joint directions
fail while known-partner directions pass, the next architecture must change
the *decision mechanism* (iterated draft-rescore, hardened generated-partner
commitment, or two-pass inference), not the network capacity. If joint legal
fraction is high, H2 is falsified and attention shifts to H3/H4.

### H3 — off-policy training/deployment mismatch
Training teaches corrections along frozen-prior trajectories; deployment walks
the adapter's own. Falsifier: compare `held_static` vs `held_free` in the
pilot report, and inner free-running curves across epochs (degradation with
training = the candidate-atom on-policy pattern repeating).

### H4 — RNA cascade brittleness
Watch per-component held_rows for joint/rna and rna_only/rna: severe negative
outliers (below −20pp on a component) confirm E12 persists even with the pair
table; then RNA rollout stabilization (bounded early-commitment or smaller
rna_bound) outranks further fit.

## Branch matrix after T1

| Observed | Reading | Next action |
|---|---|---|
| gate pass (all 4 CI lower bounds > 0) | first validated bilateral Train result | freeze checkpoint; write pre-registered multi-seed Val plan for user approval before touching Val |
| known-partner directions pass CI, joint fail + low joint legal fraction | H2 confirmed | design two-pass/iterated decode experiment; do not retrain same architecture |
| all directions positive point estimate but CI crosses zero | underpowered or unstable | inspect per-component outliers (H4) before any scale-up; CI width is component-driven |
| static positive, free negative | H3 confirmed | off-policy correction becomes the research question; consider ranking loss evaluated on adapter replay states |
| epoch 0 selected (zero residual) | nothing learned | loss/geometry input audit; do not iterate blind |

## Stop conditions

- Process crash → diagnose from log tail before relaunch; do not silently retry.
- Any temptation to evaluate Val "just to look" → stop; Val enters only after a
  frozen Train-gated checkpoint and a written pre-registration.
- User stop request → immediate.
