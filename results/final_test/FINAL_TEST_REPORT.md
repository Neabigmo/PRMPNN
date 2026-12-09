# PRMPNN Final Frozen Test-205 Evaluation Report

- Champion: **v42** (`artifacts/audit/deep_phys_v42_full249_train_only_20261202.pt`, sha256 `106771d082308283...`)
- Selection rule: higher pre-registered RNA panel score
- v4.1 panel score +1.259 vs v4.2 panel score +1.525
- Protocol: `docs/FINAL_TEST_PREREGISTER_20261202.md` (pre-registered before any Test access)
- Test split evaluated exactly ONCE with the frozen champion; 4 shard-merged dual-tier evals.

## Tier-A strict `safe_only` (same-input fair comparison vs frozen priors)

Net-positive conditions: **12/12**, CI-significant: **8/12**

| condition | iface5A dpp [CI95] | rep/reg | acc before->after | base-readout4A dpp [CI95] | br rep/reg | global dpp | p(seed1) |
|---|---|---|---|---|---|---|---|
| `interface_region|joint|alternating/protein` | +5.741 [+2.474, +9.600] **sig** | 762/354 | 33.1% -> 38.9% | +5.741 [+2.474, +9.600] | 762/354 | +5.677 | 0.00e+00 |
| `interface_region|joint|alternating/rna` | +0.657 [-0.379, +2.055] | 84/54 | 67.0% -> 67.6% | +0.939 [-0.237, +2.490] | 75/42 | +0.646 | 1.85e-01 |
| `interface_region|joint|rna_first/protein` | +5.978 [+2.569, +10.014] **sig** | 792/360 | 33.1% -> 39.1% | +5.978 [+2.569, +10.014] | 792/360 | +5.911 | 0.00e+00 |
| `interface_region|joint|rna_first/rna` | +0.518 [-0.470, +1.864] | 72/54 | 67.0% -> 67.5% | +0.860 [-0.148, +2.325] | 63/42 | +0.508 | 4.40e-01 |
| `interface_region|joint|joint_random/protein` | +5.427 [+2.495, +9.028] **sig** | 764/385 | 33.4% -> 38.8% | +5.427 [+2.495, +9.028] | 764/385 | +5.372 | 0.00e+00 |
| `interface_region|joint|joint_random/rna` | +1.388 [+0.514, +2.837] **sig** | 96/40 | 65.7% -> 67.1% | +1.714 [+0.534, +3.498] | 88/36 | +1.370 | 4.11e-02 |
| `interface_region|protein_only|protein_first/protein` | +5.806 [+2.444, +9.632] **sig** | 777/351 | 33.1% -> 38.9% | +5.806 [+2.444, +9.632] | 777/351 | +5.741 | 0.00e+00 |
| `interface_region|rna_only|rna_first/rna` | +0.503 [-0.832, +1.991] | 111/72 | 67.0% -> 67.5% | +1.418 [-0.156, +3.302] | 99/48 | +0.493 | 1.24e-01 |
| `global|protein_only|protein_first/protein` | +5.793 [+3.854, +8.088] **sig** | 819/449 | 27.4% -> 33.2% | +5.793 [+3.854, +8.088] | 819/449 | +1.977 | 0.00e+00 |
| `global|rna_only|rna_first/rna` | +0.775 [-0.991, +3.178] | 135/110 | 46.8% -> 47.5% | +0.252 [-2.070, +3.035] | 91/72 | +0.432 | 1.25e-01 |
| `global|joint|joint_random/protein` | +4.574 [+2.598, +6.636] **sig** | 784/465 | 30.0% -> 34.5% | +4.574 [+2.598, +6.636] | 784/465 | +1.354 | 0.00e+00 |
| `global|joint|joint_random/rna` | +0.763 [+0.102, +1.592] **sig** | 44/28 | 48.3% -> 49.1% | +1.074 [+0.110, +2.288] | 38/20 | +0.572 | 7.71e-02 |

### Fragment stratification (RNA design length)

| condition | short L<=12 (n, macro pp) | long L>12 (n, macro pp) |
|---|---|---|
| `global|joint|joint_random/rna` | 35 complexes, +2.080 | 167 complexes, +0.487 |
| `global|rna_only|rna_first/rna` | 35 complexes, +2.111 | 167 complexes, +0.495 |
| `interface_region|joint|alternating/rna` | - | 201 complexes, +0.657 |
| `interface_region|joint|joint_random/rna` | - | 201 complexes, +1.388 |
| `interface_region|joint|rna_first/rna` | - | 201 complexes, +0.518 |
| `interface_region|rna_only|rna_first/rna` | - | 201 complexes, +0.503 |

## Tier-B `known_partner_full_context` (fixed non-design partner heavy atoms)

Net-positive conditions: **12/12**, CI-significant: **8/12**

| condition | iface5A dpp [CI95] | rep/reg | acc before->after | base-readout4A dpp [CI95] | br rep/reg | global dpp | p(seed1) |
|---|---|---|---|---|---|---|---|
| `interface_region|joint|alternating/protein` | +6.018 [+2.680, +9.867] **sig** | 780/342 | 33.1% -> 39.1% | +6.018 [+2.680, +9.867] | 780/342 | +5.951 | 0.00e+00 |
| `interface_region|joint|alternating/rna` | +0.516 [-1.109, +2.250] | 132/87 | 67.0% -> 67.5% | +1.504 [-0.706, +3.924] | 126/69 | +0.504 | 1.01e-01 |
| `interface_region|joint|rna_first/protein` | +6.285 [+2.771, +10.208] **sig** | 810/342 | 33.1% -> 39.4% | +6.285 [+2.771, +10.208] | 810/342 | +6.216 | 0.00e+00 |
| `interface_region|joint|rna_first/rna` | +0.544 [-1.084, +2.341] | 132/87 | 67.0% -> 67.5% | +1.347 [-1.130, +3.839] | 123/66 | +0.532 | 1.01e-01 |
| `interface_region|joint|joint_random/protein` | +5.388 [+2.362, +9.003] **sig** | 773/378 | 33.4% -> 38.8% | +5.388 [+2.362, +9.003] | 773/378 | +5.333 | 0.00e+00 |
| `interface_region|joint|joint_random/rna` | +1.880 [+0.741, +3.643] **sig** | 153/62 | 65.7% -> 67.6% | +2.725 [+1.214, +4.855] | 143/49 | +1.858 | 4.13e-03 |
| `interface_region|protein_only|protein_first/protein` | +6.215 [+3.477, +9.519] **sig** | 804/327 | 33.1% -> 39.3% | +6.215 [+3.477, +9.519] | 804/327 | +6.146 | 0.00e+00 |
| `interface_region|rna_only|rna_first/rna` | +0.451 [-1.198, +2.450] | 195/156 | 67.0% -> 67.4% | +1.753 [-0.423, +4.387] | 171/105 | +0.442 | 2.67e-01 |
| `global|protein_only|protein_first/protein` | +6.022 [+3.748, +8.825] **sig** | 830/449 | 27.4% -> 33.4% | +6.022 [+3.748, +8.825] | 830/449 | +2.126 | 0.00e+00 |
| `global|rna_only|rna_first/rna` | +1.956 [-0.076, +4.879] | 170/118 | 46.8% -> 48.7% | +1.827 [-0.499, +5.149] | 124/73 | +1.401 | 2.65e-03 |
| `global|joint|joint_random/protein` | +4.574 [+2.598, +6.636] **sig** | 784/465 | 30.0% -> 34.5% | +4.574 [+2.598, +6.636] | 784/465 | +1.354 | 0.00e+00 |
| `global|joint|joint_random/rna` | +0.763 [+0.102, +1.592] **sig** | 44/28 | 48.3% -> 49.1% | +1.074 [+0.110, +2.288] | 38/20 | +0.572 | 7.71e-02 |

### Fragment stratification (RNA design length)

| condition | short L<=12 (n, macro pp) | long L>12 (n, macro pp) |
|---|---|---|
| `global|joint|joint_random/rna` | 35 complexes, +2.080 | 167 complexes, +0.487 |
| `global|rna_only|rna_first/rna` | 35 complexes, +5.380 | 167 complexes, +1.238 |
| `interface_region|joint|alternating/rna` | - | 201 complexes, +0.516 |
| `interface_region|joint|joint_random/rna` | - | 201 complexes, +1.880 |
| `interface_region|joint|rna_first/rna` | - | 201 complexes, +0.544 |
| `interface_region|rna_only|rna_first/rna` | - | 201 complexes, +0.451 |

## Methodological notes

- Deltas are free-running sequence-recovery differences vs the paired direct frozen-prior baseline (identical inputs, masks, ranks, seeds).
- CIs are official split-component cluster bootstrap 95% intervals (2000 draws).
- p-values are paired McNemar normal approximations on the single pre-specified seed 20261190 only.
- Val-205 was used during architecture iteration, so Val numbers are selection-biased; the Test numbers above are the single unbiased final estimate.
- Tier-B uses fixed non-design partner heavy atoms (legal, richer input) and is reported separately from the strict same-input Tier-A benchmark.
