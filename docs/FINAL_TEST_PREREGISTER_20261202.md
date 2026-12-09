# PRMPNN Final Test Evaluation Pre-Registration (2026-12-02)

**Status: committed BEFORE any Test-split access. The Test split (205 complexes)
has never been touched by any training, selection, or evaluation code up to this
commit; all prior artifacts carry `test_accessed: false`.**

This document freezes the final model-selection and single-shot Test evaluation
protocol. It is written before the v4.2 training run completes and before any
Val-205 v4.2 numbers exist, so the champion rule below cannot be tuned to its
outcome.

## 1. Candidates

| Candidate | Composition | Status at pre-registration |
|---|---|---|
| **v4.1** | frozen v4 Protein branch (ep12) + v4.1 RNA branch (ep2): hard exact-atom base gate, initial-visibility WC kernel | fully trained; Val-205 dual-tier results already known (24/24 net-positive) |
| **v4.2** | frozen v4 Protein branch (ep12, identical) + v4.2 RNA branch: rank-causal WC training featurization with 0.18 partner corruption + soft safe-mode base envelope | not yet trained at the time of this writing |

Both candidates share the same frozen Protein branch weights, so champion
selection is effectively an RNA-branch comparison; protein-side differences can
arise only through joint-decode coupling.

## 2. Champion selection rule (fixed, encoded in `scripts/select_champion.py`)

Selection uses ONLY Val-205 (the designated validation split). Test is never
used for selection.

**RNA panel** (10 entries): for each tier in {Tier-A `safe_only`, Tier-B
`task_aware_full`}: the 5Å-interface macro delta (pp) of
1. `interface_region | joint (alternating) / rna`
2. `interface_region | joint (rna_first) / rna`
3. `interface_region | joint (joint_random) / rna`
4. `interface_region | rna_only / rna`
5. `global | rna_only / rna` (5Å interface)

- `panel_score` = mean of the 10 entries.
- A candidate is **catastrophic** if any of the 10 entries < **-0.75 pp**.
- Rule: if exactly one candidate is catastrophic -> the other wins.
  Otherwise the higher `panel_score` wins. Ties (|diff| < 1e-9) -> v4.1
  (incumbent).
- **Contingency (pre-registered):** if the v4.2 RNA retrain fails its
  train-split-only Held-40 dual-tier gate (mean macro delta > 0 and
  repairs > regressions in BOTH tiers), v4.2 never reaches Val; it is
  definitionally catastrophic and **v4.1 becomes champion by default without
  any further comparison**, avoiding wasted compute on a disqualified model.
- The champion checkpoint path, sha256, and the full decision record are frozen
  into `artifacts/eval/final_test/champion_decision.json` before Test eval starts.

## 3. Test evaluation protocol (single shot)

Exactly one Test pass with the champion checkpoint, mirroring the Val-205
protocol:

- Split: `baselines/common/test.jsonl` (205 complexes; cluster bootstrap over
  `data/split/component_manifest.csv`, 2000 bootstrap draws, seed 20261111).
- Tier-B (`--atom-policy task_aware_full`) and Tier-A (`--atom-policy safe_only`).
- `interface_region`: extended decode set {protein_only, rna_only,
  joint_random, alternating, rna_first}, seeds 20261190/20261191/20261192.
- `global`: primary decode set {protein_only, rna_only, joint_random},
  seed 20261190.
- Baseline: paired free-running direct frozen-prior (`DirectPrior`) decoding
  with identical masks/ranks/seeds — the strict same-input comparison.
- Metrics per condition: macro delta pp with component-cluster bootstrap 95%
  CI; repair/regression counts; single-seed-normalized paired McNemar-style
  normal-approximation p-values; absolute before/after macro recovery;
  `<=4.0 A` direct base-readout stratification; short (L<=12) vs long fragment
  stratification.

## 4. Primary endpoints (headline claims stand or fall on these)

1. Tier-A `interface_region | joint` RNA and Protein macro deltas (3 seeds).
2. Tier-A `interface_region | rna_only / protein_only` single-sided design.
3. Tier-A `global | rna_only` and `global | joint` (both sides).

Tier-B is reported as the richer-input secondary benchmark, clearly labeled.

## 5. Leakage invariants (unchanged, unit-tested)

- Designed positions never expose native sidechain/base heavy atoms.
- Fixed-partner heavy atoms only in Tier-B and only at `fixed & ~design`.
- Causal decoding never reads future nucleotide/amino-acid identity (self-rank
  WC kernel reads only fixed or earlier-rank partners).
- Frozen priors' parameter SHA256 verified unchanged in training audit.

## 6. Honest limitations acknowledged up front

- Val-205 was used for architecture iteration during the project (v4/v4.1
  design decisions), so Val numbers are optimistically biased; the Test numbers
  reported here are the single unbiased final estimate.
- Inner epoch selection uses only the 249-complex train split (fit/inner/held).
