# PRMPNN Final Evaluation & Mechanistic Report

- **Architecture**: PRMPNN asymmetric adapters (`rounds=2`, `site_steps=2`, `damping=0.65`)
- **Trainable Parameters**: `143,432` (`127,526` protein + `15,906` RNA)
- **Input Policy**: Strict identity-neutral backbone coordinates (`N, CA, C, O, virtual CB*` & `12` RNA sugar–phosphate heavy atoms)
- **Checkpoint SHA-256**: `720a07bac572072120bd80a67e8c0cfc55087e58f90752263b02170f00b09d9c` (selected on Val-205. Earlier models used the same Test-205)

## 1. Historical Test-205 benchmark (73 manifest components)

Complexes are weighted equally after averaging over orders. Counts pool actual predictions. Only interface joint-random uses three orders. Intervals are pointwise cluster bootstrap intervals.

| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes | Repairs | Regressions | Cluster sign p (Holm, 12 endpoints) |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `global\|joint\|joint_random/protein` | `global` | 39.50 | 40.68 | **+1.175** | [+0.611, +1.727] | 205 | 1654 | 1219 | — |
| `global\|joint\|joint_random/protein` | `interface_5A` | 29.97 | 35.44 | **+5.477** | [+3.364, +7.646] | 202 | 790 | 367 | 0.00024 |
| `global\|joint\|joint_random/rna` | `global` | 47.99 | 49.48 | **+1.487** | [+0.582, +2.935] | 205 | 95 | 48 | — |
| `global\|joint\|joint_random/rna` | `interface_5A` | 48.32 | 50.46 | **+2.137** | [+0.902, +4.150] | 202 | 74 | 39 | 0.0013 |
| `global\|joint\|joint_random/rna` | `base_readout_4A` | 47.41 | 49.43 | **+2.028** | [+0.114, +4.133] | 201 | 57 | 27 | — |
| `global\|protein_only\|protein_first/protein` | `global` | 38.11 | 39.55 | **+1.445** | [+0.921, +2.025] | 205 | 2273 | 1788 | — |
| `global\|protein_only\|protein_first/protein` | `interface_5A` | 27.44 | 33.49 | **+6.056** | [+4.426, +7.545] | 202 | 799 | 372 | 0.00024 |
| `global\|rna_only\|rna_first/rna` | `global` | 47.16 | 47.83 | **+0.666** | [-0.370, +2.118] | 205 | 106 | 76 | — |
| `global\|rna_only\|rna_first/rna` | `interface_5A` | 46.77 | 47.91 | **+1.136** | [+0.029, +2.691] | 202 | 79 | 47 | 0.21 |
| `global\|rna_only\|rna_first/rna` | `base_readout_4A` | 46.61 | 48.64 | **+2.031** | [+0.877, +3.622] | 201 | 58 | 25 | — |
| `interface_region\|joint\|alternating/protein` | `global` | 33.36 | 42.02 | **+8.660** | [+6.192, +12.093] | 203 | 322 | 116 | — |
| `interface_region\|joint\|alternating/protein` | `interface_5A` | 33.12 | 41.87 | **+8.749** | [+6.243, +12.294] | 201 | 322 | 116 | 0.00024 |
| `interface_region\|joint\|alternating/rna` | `global` | 67.31 | 67.63 | **+0.321** | [-0.633, +1.754] | 203 | 22 | 21 | — |
| `interface_region\|joint\|alternating/rna` | `interface_5A` | 66.96 | 67.30 | **+0.331** | [-0.641, +1.774] | 201 | 22 | 21 | 1 |
| `interface_region\|joint\|alternating/rna` | `base_readout_4A` | 60.12 | 60.65 | **+0.532** | [-0.503, +2.111] | 195 | 21 | 16 | — |
| `interface_region\|joint\|joint_random/protein` | `global` | 33.61 | 42.38 | **+8.767** | [+6.536, +11.853] | 203 | 1006 | 365 | — |
| `interface_region\|joint\|joint_random/protein` | `interface_5A` | 33.37 | 42.23 | **+8.861** | [+6.576, +12.078] | 201 | 1006 | 365 | 0.00024 |
| `interface_region\|joint\|joint_random/rna` | `global` | 66.11 | 67.60 | **+1.493** | [+0.667, +2.736] | 203 | 101 | 38 | — |
| `interface_region\|joint\|joint_random/rna` | `interface_5A` | 65.75 | 67.26 | **+1.511** | [+0.674, +2.770] | 201 | 101 | 38 | 0.0012 |
| `interface_region\|joint\|joint_random/rna` | `base_readout_4A` | 58.99 | 60.99 | **+2.007** | [+0.945, +3.746] | 195 | 96 | 36 | — |
| `interface_region\|joint\|rna_first/protein` | `global` | 33.36 | 41.79 | **+8.432** | [+5.983, +11.792] | 203 | 319 | 117 | — |
| `interface_region\|joint\|rna_first/protein` | `interface_5A` | 33.12 | 41.64 | **+8.518** | [+6.017, +11.925] | 201 | 319 | 117 | 0.00024 |
| `interface_region\|joint\|rna_first/rna` | `global` | 67.31 | 67.63 | **+0.321** | [-0.633, +1.754] | 203 | 22 | 21 | — |
| `interface_region\|joint\|rna_first/rna` | `interface_5A` | 66.96 | 67.30 | **+0.331** | [-0.641, +1.774] | 201 | 22 | 21 | 1 |
| `interface_region\|joint\|rna_first/rna` | `base_readout_4A` | 60.12 | 60.65 | **+0.532** | [-0.503, +2.111] | 195 | 21 | 16 | — |
| `interface_region\|protein_only\|protein_first/protein` | `global` | 33.36 | 42.24 | **+8.877** | [+6.415, +12.241] | 203 | 324 | 112 | — |
| `interface_region\|protein_only\|protein_first/protein` | `interface_5A` | 33.12 | 42.09 | **+8.968** | [+6.504, +12.472] | 201 | 324 | 112 | 0.00024 |
| `interface_region\|rna_only\|rna_first/rna` | `global` | 67.31 | 67.76 | **+0.446** | [-0.492, +1.801] | 203 | 23 | 19 | — |
| `interface_region\|rna_only\|rna_first/rna` | `interface_5A` | 66.96 | 67.42 | **+0.457** | [-0.495, +1.835] | 201 | 23 | 19 | 1 |
| `interface_region\|rna_only\|rna_first/rna` | `base_readout_4A` | 60.12 | 60.93 | **+0.806** | [-0.270, +2.191] | 195 | 22 | 14 | — |

## 2. External Baselines (`Train-1641` Retrained & Official Upstream Pretrained)

### NA-MPNN_retrained

| Condition | 5Å Interface Gain (pp) | Cluster 95% CI (pp) | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| `global\|joint\|joint_random/protein` | -1.987 | [-4.927, +0.954] | 1026 | 1230 | 202 |
| `global\|joint\|joint_random/rna` | -10.898 | [-18.495, -4.973] | 532 | 942 | 202 |
| `global\|protein_only\|protein_first/protein` | +0.633 | [-2.709, +4.076] | 1057 | 1121 | 202 |
| `global\|rna_only\|rna_first/rna` | -12.248 | [-20.186, -6.522] | 514 | 924 | 202 |
| `interface_region\|joint\|alternating/protein` | -1.015 | [-4.153, +3.145] | 353 | 349 | 201 |
| `interface_region\|joint\|alternating/rna` | -12.881 | [-23.030, -1.788] | 170 | 386 | 201 |
| `interface_region\|joint\|joint_random/protein` | -0.786 | [-3.797, +2.912] | 1077 | 1029 | 201 |
| `interface_region\|joint\|joint_random/rna` | -10.764 | [-19.888, -1.427] | 550 | 1057 | 201 |
| `interface_region\|joint\|rna_first/protein` | -0.834 | [-3.877, +3.168] | 357 | 345 | 201 |
| `interface_region\|joint\|rna_first/rna` | -13.252 | [-23.337, -2.351] | 170 | 389 | 201 |
| `interface_region\|protein_only\|protein_first/protein` | +0.060 | [-3.191, +3.872] | 376 | 333 | 201 |
| `interface_region\|rna_only\|rna_first/rna` | -13.421 | [-23.621, -2.252] | 171 | 394 | 201 |

### LigandMPNN_retrained

| Condition | 5Å Interface Gain (pp) | Cluster 95% CI (pp) | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| `global\|joint\|joint_random/protein` | +0.448 | [-3.889, +5.136] | 1183 | 1153 | 202 |
| `global\|protein_only\|protein_first/protein` | +2.763 | [-1.498, +7.062] | 1255 | 1087 | 202 |
| `interface_region\|joint\|alternating/protein` | +3.350 | [-2.015, +9.426] | 431 | 359 | 201 |
| `interface_region\|joint\|joint_random/protein` | +3.033 | [-2.534, +9.391] | 1287 | 1094 | 201 |
| `interface_region\|joint\|rna_first/protein` | +3.350 | [-2.015, +9.426] | 431 | 359 | 201 |
| `interface_region\|protein_only\|protein_first/protein` | +3.350 | [-2.015, +9.426] | 431 | 359 | 201 |

### NA-MPNN_official

| Condition | 5Å Interface Gain (pp) | Cluster 95% CI (pp) | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| `global\|joint\|joint_random/protein` | +18.636 | [+13.443, +22.929] | 2207 | 650 | 202 |
| `global\|joint\|joint_random/rna` | +0.167 | [-5.773, +5.144] | 605 | 641 | 202 |
| `global\|protein_only\|protein_first/protein` | +19.562 | [+14.469, +23.980] | 2242 | 607 | 202 |
| `global\|rna_only\|rna_first/rna` | +1.210 | [-4.296, +6.553] | 611 | 597 | 202 |
| `interface_region\|joint\|alternating/protein` | +23.409 | [+18.412, +28.159] | 777 | 186 | 201 |
| `interface_region\|joint\|alternating/rna` | -5.884 | [-14.471, +3.562] | 185 | 292 | 201 |
| `interface_region\|joint\|joint_random/protein` | +23.331 | [+18.608, +27.980] | 2317 | 562 | 201 |
| `interface_region\|joint\|joint_random/rna` | -2.064 | [-9.871, +5.821] | 614 | 735 | 201 |
| `interface_region\|joint\|rna_first/protein` | +22.597 | [+17.513, +27.282] | 763 | 185 | 201 |
| `interface_region\|joint\|rna_first/rna` | -5.624 | [-14.000, +3.663] | 182 | 286 | 201 |
| `interface_region\|protein_only\|protein_first/protein` | +23.067 | [+18.279, +27.881] | 764 | 184 | 201 |
| `interface_region\|rna_only\|rna_first/rna` | -5.370 | [-13.914, +3.960] | 190 | 288 | 201 |

### LigandMPNN_official

| Condition | 5Å Interface Gain (pp) | Cluster 95% CI (pp) | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| `global\|joint\|joint_random/protein` | +13.783 | [+11.539, +15.746] | 1612 | 557 | 202 |
| `global\|protein_only\|protein_first/protein` | +15.616 | [+12.645, +18.662] | 1673 | 531 | 202 |
| `interface_region\|joint\|alternating/protein` | +15.732 | [+12.168, +19.761] | 538 | 137 | 201 |
| `interface_region\|joint\|joint_random/protein` | +15.697 | [+12.625, +19.546] | 1626 | 442 | 201 |
| `interface_region\|joint\|rna_first/protein` | +15.732 | [+12.168, +19.761] | 538 | 137 | 201 |
| `interface_region\|protein_only\|protein_first/protein` | +15.732 | [+12.168, +19.761] | 538 | 137 | 201 |

## 3. Nested data fractions and a control conditional on design masks and ranks

Each fraction arm is an independently trained model with its own templates and calibration fitted on its own subset; the checkpoint reference carried by this file identifies the sealed benchmark the arms are aligned against, not a shared model. Predictions across arms are matched by content fingerprint.

| Training Regimen | Train Complexes | Protein 5Å Gain (pp) | RNA 5Å Gain (pp) |
|---|---:|---:|---:|
| Partner-blind calibration control | 1641 | +0.428 | +1.003 |
| PRMPNN (`10%` nested clusters) | 174 | **+6.118** | **+0.321** |
| PRMPNN (`25%` nested clusters) | 410 | **+7.328** | **+1.149** |
| PRMPNN (`50%` nested clusters) | 822 | **+7.048** | **+0.953** |
| PRMPNN (`100%` nested clusters) | 1641 | **+8.450** | **+1.374** |

## 4. Architectural, Dueling & Iterative Ablations

| Variant | Protein Gain (pp) | RNA Gain (pp) | Prot Rep/Reg | RNA Rep/Reg |
|---|---:|---:|---:|---:|
| `dueling_logit_only` | +8.238 | +0.793 | 286/91 | 18/6 |
| `dueling_node_only` | +1.634 | +0.885 | 120/77 | 19/6 |
| `full_prmpnn` | +9.704 | +1.463 | 348/121 | 31/10 |
| `hard_sterics_no_soft_gate` | +8.936 | +1.346 | 338/123 | 30/11 |
| `no_conformer_peak_pool` | +8.307 | +1.563 | 324/116 | 32/10 |
| `no_global_iteration` | +9.597 | +1.563 | 343/120 | 32/10 |
| `no_local_self_consistency` | +1.203 | +0.925 | 105/75 | 21/8 |
| `no_rna_stem_shield` | +9.704 | +1.345 | 348/121 | 31/13 |
| `protein_no_candidate_competition` | +5.455 | +1.576 | 301/162 | 32/10 |
| `protein_no_competition_block` | +1.521 | +1.353 | 149/92 | 30/11 |
| `protein_no_cross_pose_attention` | +9.689 | +1.408 | 344/123 | 30/10 |
| `rounds_1` | +9.704 | +1.463 | 348/121 | 31/10 |
| `rounds_3` | +9.704 | +1.463 | 348/121 | 31/10 |
| `single_pass_no_iter` | +1.684 | +0.885 | 120/75 | 19/6 |

## 4b. Alternating-Schedule Hybrid Comparison

Full-model alternating rows are verified row-by-row against the paired benchmark predictions above.

| Variant | Protein Gain (pp) | RNA Gain (pp) | Prot Rep/Reg | RNA Rep/Reg |
|---|---:|---:|---:|---:|
| `alternating_same_data` | +3.350 | -13.333 | 431/359 | 168/390 |
| `ligandmpnn_retrained` | +3.350 | — | 431/359 | — |
| `na_mpnn_retrained` | -1.015 | -12.881 | 353/349 | 170/386 |
| `prmpnn` | +8.749 | +0.331 | 322/116 | 22/21 |

## 5. Reciprocal Belief Dynamics & Cross-Order Decoding Consistency

| Stage | Protein NLL ↓ | RNA NLL ↓ | Protein Acc (%) | RNA Acc (%) | Protein Acidic D/E (%) |
|---|---:|---:|---:|---:|---:|
| `frozen_prior` | 2.109 | 0.799 | 33.08 | 65.59 | 16.34 |
| `round_0` | 1.851 | 0.774 | 42.01 | 67.44 | 7.38 |
| `round_1` | 1.851 | 0.775 | 42.18 | 67.50 | 7.45 |
| `round_2` | 1.851 | 0.774 | 42.18 | 67.33 | 7.45 |
| `final_rollout` | 1.868 | 0.837 | 42.65 | 66.80 | 7.19 |

- **`prior` across 4 joint orders**: Protein agreement `94.88%` (spread `2.27 pp`), RNA agreement `94.63%` (spread `5.40 pp`).
- **`single_pass` across 4 joint orders**: Protein agreement `95.26%` (spread `2.18 pp`), RNA agreement `94.64%` (spread `5.34 pp`).
- **`prmpnn` across 4 joint orders**: Protein agreement `94.59%` (spread `3.69 pp`), RNA agreement `94.78%` (spread `4.69 pp`).

## 6. Biophysical Localization ('Where') & Channel Attribution ('Why')

### 6.1 Radial Distance Shells (Whole-Complex Joint Design)

| Polymer | Shell | Sites | Prior (%) | PRMPNN (%) | Net Gain (pp) | Modified (%) |
|---|---|---:|---:|---:|---:|---:|
| `protein` | <3.5 A (core contact) | 1808 | 32.96 | 41.65 | **+8.68** | 44.63 |
| `protein` | 3.5-5.0 A (interface rim) | 3299 | 30.92 | 35.77 | **+4.85** | 41.74 |
| `protein` | 5.0-7.5 A (proximal shell) | 6854 | 39.22 | 40.53 | **+1.31** | 21.86 |
| `protein` | >7.5 A (non-interface) | 52072 | 42.92 | 42.97 | **+0.05** | 7.29 |
| `rna` | <3.5 A (core contact) | 1215 | 47.57 | 49.38 | **+1.81** | 7.82 |
| `rna` | 3.5-5.0 A (interface rim) | 1152 | 49.91 | 50.00 | **+0.09** | 4.34 |
| `rna` | 5.0-7.5 A (proximal shell) | 996 | 53.11 | 53.82 | **+0.70** | 3.21 |
| `rna` | >7.5 A (non-interface) | 12912 | 53.40 | 53.53 | **+0.13** | 0.37 |

### 6.2 RNA Microzones & Stem Canonical Base-Pair Integrity

- **`ssRNA_base_hotspot_4A`** (`n=590`): Prior `53.90%`, Same-Data NA-MPNN `43.22%`, **PRMPNN `57.12%`**.
- **`paired_dsRNA_stem`** (`n=701`): Prior `78.46%`, Same-Data NA-MPNN `68.19%`, **PRMPNN `78.74%`**.
- **`phosphate_only_contact`** (`n=324`): Prior `61.42%`, Same-Data NA-MPNN `50.00%`, **PRMPNN `61.42%`**.
- **Stem pairing (`Native`, `n=157` pairs)**: Canonical WC+Wobble `53.50%` (WC `34.39%`, Wobble `19.11%`).
- **Stem pairing (`Frozen Prior`, `n=157` pairs)**: Canonical WC+Wobble `47.13%` (WC `37.58%`, Wobble `9.55%`).
- **Stem pairing (`Same-Data NA-MPNN`, `n=157` pairs)**: Canonical WC+Wobble `31.85%` (WC `24.20%`, Wobble `7.64%`).
- **Stem pairing (`PRMPNN`, `n=157` pairs)**: Canonical WC+Wobble `47.77%` (WC `38.22%`, Wobble `9.55%`).

### 6.2b Paired stem base-pair transitions at identical proxy pairs

Aggregated over `73` of `203` analysed complexes with designed stem pairs (`130` contribute no pairs and are excluded). `retained` = canonical before and after, `lost` = canonical only before, `gained` = canonical only after, `neither` = non-canonical in both.

| Definition | Retained | Lost | Gained | Neither |
|---|---:|---:|---:|---:|
| `wc` | 59 | 0 | 1 | 97 |
| `wc_or_wobble` | 74 | 0 | 1 | 82 |

### 6.3 Decision-time channel interventions on repaired sites

At each repaired interface site the exact greedy trajectory is replayed and one channel group is masked at the causal decision moment (only earlier positions visible). Positive signed margin drops mean the group helped the native identity win; negative values mean it argued against the repair. A complex contributes only when its replayed sequence is bit-identical to the sealed benchmark's certified model fingerprint for the same task; complexes diverging internally or against the benchmark are excluded and counted here, not silently dropped.

**Certified complexes**: `160`; excluded for internal divergence: `0`, for benchmark divergence: `0`.

| Side | Channel group | Sites | Mean signed drop | Median signed drop | Fraction positive |
|---|---|---:|---:|---:|---:|
| `protein` | Electrostatics & PO4 Potential | 348 | +0.413 | +0.081 | 0.60 |
| `protein` | Directional H-Bonding | 348 | +0.322 | +0.207 | 0.64 |
| `protein` | Coplanar Aromatic & Cation-Pi | 348 | +0.136 | +0.025 | 0.59 |
| `protein` | Steric Fit & Conformer Volume | 348 | +0.743 | +0.541 | 0.76 |
| `rna` | Directional H-Bond & Bidentate | 30 | +0.565 | +0.202 | 0.87 |
| `rna` | Electrostatic Dipoles | 30 | -0.000 | +0.003 | 0.70 |
| `rna` | Coplanar Pi & Cation-Pi Stacking | 30 | +0.011 | +0.000 | 0.60 |
| `rna` | Steric Pocket Fit | 30 | +0.011 | +0.007 | 0.63 |
| `rna` | Intra-RNA Base-Pair Compatibility | 30 | +0.001 | +0.000 | 0.20 |

## 7. AlphaFold 3 Single-Sequence Co-Folding Validation — NOT EXECUTED

**This validation was not executed in the current run.** AlphaFold 3 co-folding
requires external structure-prediction inference (AF3 model weights and a separate
folding pipeline) which was not available in the execution environment. No panel
was folded and no co-folding metrics exist. This section is reported as absent
rather than fabricated; the validation remains open for a future environment
with AF3 access.


## 8. Coordinate-Noise Robustness, Sampling Pareto & Bilateral Specificity

- **Backbone noise `σ = 0.0 Å` (Protein / RNA %)**: Prior `32.95 / 65.34`, Same-Data NA-MPNN `32.52 / 54.76`, **PRMPNN `42.65 / 66.80`**.
- **Backbone noise `σ = 0.15 Å` (Protein / RNA %)**: Prior `32.48 / 66.52`, Same-Data NA-MPNN `30.33 / 55.49`, **PRMPNN `38.84 / 66.48`**.
- **Backbone noise `σ = 0.3 Å` (Protein / RNA %)**: Prior `28.92 / 61.06`, Same-Data NA-MPNN `23.75 / 51.23`, **PRMPNN `33.92 / 61.43`**.
- **Backbone noise `σ = 0.5 Å` (Protein / RNA %)**: Prior `19.63 / 56.24`, Same-Data NA-MPNN `19.70 / 47.51`, **PRMPNN `23.50 / 55.34`**.
- **Backbone noise `σ = 0.8 Å` (Protein / RNA %)**: Prior `12.87 / 44.73`, Same-Data NA-MPNN `15.31 / 37.66`, **PRMPNN `16.11 / 45.21`**.
- **Decoy `charge_swap` (`n=179`)**: Prior win rate `71.5%` (AUROC `57.9%`) vs **PRMPNN `87.2%` (AUROC `67.2%`)**.
- **Decoy `composition_shuffle` (`n=191`)**: Prior win rate `100.0%` (AUROC `98.8%`) vs **PRMPNN `100.0%` (AUROC `99.3%`)**.
- **Decoy `cross_complex_partner_swap` (`n=191`)**: Prior win rate `92.2%` (AUROC `91.0%`) vs **PRMPNN `94.2%` (AUROC `91.0%`)**.

**Sampling temperature Pareto** (mean interface accuracy / sequence diversity trade-off):

| Temperature | Method | Prot Mean Acc (%) | Prot Diversity (%) | RNA Mean Acc (%) | RNA Diversity (%) |
|---:|---|---:|---:|---:|---:|
| `0.1` | `frozen_prior` | 32.74 | 13.98 | 67.53 | 7.03 |
| `0.1` | `prmpnn` | 42.90 | 10.96 | 68.98 | 6.42 |
| `0.2` | `frozen_prior` | 32.19 | 25.89 | 66.89 | 12.35 |
| `0.2` | `prmpnn` | 42.07 | 20.48 | 68.42 | 11.61 |
| `0.4` | `frozen_prior` | 30.78 | 44.94 | 65.75 | 20.86 |
| `0.4` | `prmpnn` | 39.96 | 36.76 | 66.18 | 21.22 |
| `0.7` | `frozen_prior` | 27.38 | 63.67 | 63.09 | 30.70 |
| `0.7` | `prmpnn` | 35.39 | 55.68 | 63.02 | 31.68 |
| `1.0` | `frozen_prior` | 23.49 | 75.44 | 58.92 | 41.55 |
| `1.0` | `prmpnn` | 30.18 | 69.49 | 58.99 | 41.65 |

## 9. Representative Bilateral Co-Repaired Complexes

- **`5WWR-ASSEMBLY1`**: Protein `+21.05 pp` (`5/1`), RNA `+8.33 pp` (`1/0`).
- **`3IYR-ASSEMBLY1`**: Protein `+16.67 pp` (`4/0`), RNA `+5.88 pp` (`1/0`).
- **`5F8N-ASSEMBLY1`**: Protein `+14.29 pp` (`5/2`), RNA `+8.33 pp` (`1/0`).
- **`3IYQ-ASSEMBLY1`**: Protein `+14.29 pp` (`3/0`), RNA `+7.14 pp` (`1/0`).
- **`7ACT-ASSEMBLY1`**: Protein `+33.33 pp` (`2/0`), RNA `+20.00 pp` (`1/0`).
- **`1P6V-ASSEMBLY1`**: Protein `+25.00 pp` (`2/0`), RNA `+16.67 pp` (`1/0`).

## 10. Prospective Temporal-Holdout Cohort

Complexes released after the benchmark construction cutoff, never touched during model selection. Small cohort; intervals are wide by construction.

**full cohort**:

| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes |
|---|---:|---:|---:|---:|---:|---:|
| `interface_region\|joint\|joint_random/protein` | interface_5A | 28.65 | 35.42 | **+6.771** | [-12.831, +24.575] | 8 |
| `interface_region\|joint\|joint_random/rna` | interface_5A | 69.28 | 61.49 | **-7.790** | [-28.571, +1.630] | 8 |

**complete-anchor sensitivity**:

| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes |
|---|---:|---:|---:|---:|---:|---:|
| `interface_region\|joint\|joint_random/protein` | interface_5A | 28.47 | 31.75 | **+3.274** | [-20.408, +26.786] | 6 |
| `interface_region\|joint\|joint_random/rna` | interface_5A | 65.70 | 66.43 | **+0.725** | [+0.000, +2.609] | 6 |

