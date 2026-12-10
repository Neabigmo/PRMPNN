# PRMPNN Final Frozen Test-205 Evaluation Report

- Champion: **final** (`/root/autodl-tmp/pri/experiments/PRMPNN/runs/rerun_20261209/output/prmpnn_final.pt`, sha256 `ac3dceff1e668571...`)
- Selection rule: Only the final architecture was run
- Final architecture fixed before this run. Validation used the final checkpoint.
- Protocol: `docs/FINAL_TEST_PREREGISTER_20261202.md` (pre-registered before any Test access)
- Reproduction on the previously evaluated Test-205 partition using the new, validation-selected checkpoint.

## Tier-A strict `safe_only` (same-input fair comparison vs frozen priors)

Net-positive conditions: **12/12**, CI-significant: **8/12**

| condition | iface5A dpp [CI95] | rep/reg | acc before->after | base-readout4A dpp [CI95] | br rep/reg | global dpp | p(seed1) |
|---|---|---|---|---|---|---|---|
| `interface_region|joint|alternating/protein` | +5.741 [+2.474, +9.600] **sig** | 762/354 | 33.1% -> 38.9% | +5.741 [+2.474, +9.600] | 762/354 | +5.677 | 2.57e-12 |
| `interface_region|joint|alternating/rna` | +0.657 [-0.379, +2.055] | 84/54 | 67.0% -> 67.6% | +0.939 [-0.237, +2.490] | 75/42 | +0.646 | 1.85e-01 |
| `interface_region|joint|rna_first/protein` | +5.978 [+2.569, +10.014] **sig** | 792/360 | 33.1% -> 39.1% | +5.978 [+2.569, +10.014] | 792/360 | +5.911 | 2.93e-13 |
| `interface_region|joint|rna_first/rna` | +0.518 [-0.470, +1.864] | 72/54 | 67.0% -> 67.5% | +0.860 [-0.148, +2.325] | 63/42 | +0.508 | 4.40e-01 |
| `interface_region|joint|joint_random/protein` | +5.427 [+2.495, +9.028] **sig** | 764/385 | 33.4% -> 38.8% | +5.427 [+2.495, +9.028] | 764/385 | +5.372 | 1.94e-12 |
| `interface_region|joint|joint_random/rna` | +1.388 [+0.514, +2.837] **sig** | 96/40 | 65.7% -> 67.1% | +1.714 [+0.534, +3.498] | 88/36 | +1.370 | 4.11e-02 |
| `interface_region|protein_only|protein_first/protein` | +5.806 [+2.444, +9.632] **sig** | 777/351 | 33.1% -> 38.9% | +5.806 [+2.444, +9.632] | 777/351 | +5.741 | 3.55e-13 |
| `interface_region|rna_only|rna_first/rna` | +0.503 [-0.832, +1.991] | 111/72 | 67.0% -> 67.5% | +1.418 [-0.156, +3.302] | 99/48 | +0.493 | 1.24e-01 |
| `global|protein_only|protein_first/protein` | +5.793 [+3.854, +8.088] **sig** | 819/449 | 27.4% -> 33.2% | +5.793 [+3.854, +8.088] | 819/449 | +1.977 | 3.67e-25 |
| `global|rna_only|rna_first/rna` | +0.775 [-0.991, +3.178] | 135/110 | 46.8% -> 47.5% | +0.252 [-2.070, +3.035] | 91/72 | +0.432 | 1.25e-01 |
| `global|joint|joint_random/protein` | +4.574 [+2.598, +6.636] **sig** | 784/465 | 30.0% -> 34.5% | +4.574 [+2.598, +6.636] | 784/465 | +1.354 | 2.30e-19 |
| `global|joint|joint_random/rna` | +0.763 [+0.102, +1.592] **sig** | 44/28 | 48.3% -> 49.1% | +1.074 [+0.110, +2.288] | 38/20 | +0.572 | 7.71e-02 |

### Fragment stratification (RNA design length)

| condition | short L<=12 (n, macro pp) | long L>12 (n, macro pp) |
|---|---|---|
| `global|joint|joint_random/rna` | 35 complexes, +2.080 | 167 complexes, +0.487 |
| `global|rna_only|rna_first/rna` | 35 complexes, +2.111 | 167 complexes, +0.495 |
| `interface_region|joint|alternating/rna` | 35 complexes, +1.719 | 166 complexes, +0.433 |
| `interface_region|joint|joint_random/rna` | 35 complexes, +4.240 | 166 complexes, +0.787 |
| `interface_region|joint|rna_first/rna` | 35 complexes, +1.311 | 166 complexes, +0.351 |
| `interface_region|rna_only|rna_first/rna` | 35 complexes, +0.171 | 166 complexes, +0.573 |

## Methodological notes

- Deltas are free-running sequence-recovery differences vs the paired direct frozen-prior baseline (identical inputs, masks, ranks, seeds).
- CIs are official split-component cluster bootstrap 95% intervals (2000 draws).
- p-values are paired McNemar normal approximations on the single pre-specified seed 20261190 only.
- Val-205 was evaluated before Test-205. Test-205 reuses the original partition; this report includes the strict safe_only condition.
