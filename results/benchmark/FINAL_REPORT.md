# PRMPNN Final Evaluation & Mechanistic Report

- **Architecture**: PRMPNN Unified Conformer-Physics Dueling Adapter (`rounds=2`, `site_steps=2`, `damping=0.65`)
- **Trainable Parameters**: `143,432` (`127,526` protein + `15,906` RNA)
- **Input Policy**: Strict identity-neutral backbone coordinates (`N, CA, C, O, virtual CB*` & `12` RNA sugar–phosphate heavy atoms)
- **Checkpoint SHA-256**: `a1c7f493f5b2c65bc34742101cb1035d97b96b41577f811d46030fcc4999d5df` (selected exclusively on `Val-205` prior to unlocking `Test-205`)

## 1. Locked `Test-205` Benchmark (`73` Independent Structural Clusters)

| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes | Repairs | Regressions | McNemar p |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `global|joint|joint_random/protein` | `global` | 39.50 | 40.70 | **+1.193** | [+0.512, +1.899] | 205 | 1647 | 1221 | 2.09e-15 |
| `global|joint|joint_random/protein` | `interface_5A` | 29.97 | 35.17 | **+5.208** | [+3.184, +7.353] | 202 | 752 | 367 | 1.68e-30 |
| `global|joint|joint_random/rna` | `global` | 47.99 | 49.32 | **+1.331** | [+0.457, +2.704] | 205 | 74 | 39 | 0.00138 |
| `global|joint|joint_random/rna` | `interface_5A` | 48.32 | 49.87 | **+1.550** | [+0.509, +3.225] | 202 | 57 | 33 | 0.0153 |
| `global|joint|joint_random/rna` | `base_readout_4A` | 47.41 | 48.69 | **+1.280** | [-0.389, +2.953] | 201 | 48 | 24 | 0.00672 |
| `global|protein_only|protein_first/protein` | `global` | 38.11 | 39.46 | **+1.350** | [+0.771, +1.982] | 205 | 2234 | 1687 | 2.79e-18 |
| `global|protein_only|protein_first/protein` | `interface_5A` | 27.44 | 33.19 | **+5.753** | [+4.024, +7.465] | 202 | 780 | 366 | 3.11e-34 |
| `global|rna_only|rna_first/rna` | `global` | 47.16 | 47.89 | **+0.725** | [-0.293, +2.253] | 205 | 110 | 86 | 0.1 |
| `global|rna_only|rna_first/rna` | `interface_5A` | 46.77 | 47.73 | **+0.959** | [-0.136, +2.452] | 202 | 86 | 58 | 0.0244 |
| `global|rna_only|rna_first/rna` | `base_readout_4A` | 46.61 | 48.07 | **+1.461** | [+0.369, +2.908] | 201 | 64 | 30 | 0.000665 |
| `interface_region|joint|alternating/protein` | `global` | 33.36 | 41.33 | **+7.969** | [+4.430, +12.504] | 203 | 963 | 369 | 8.83e-21 |
| `interface_region|joint|alternating/protein` | `interface_5A` | 33.12 | 41.17 | **+8.055** | [+4.499, +12.736] | 201 | 963 | 369 | 8.83e-21 |
| `interface_region|joint|alternating/rna` | `global` | 67.31 | 68.53 | **+1.217** | [+0.032, +3.010] | 203 | 114 | 63 | 0.0372 |
| `interface_region|joint|alternating/rna` | `interface_5A` | 66.96 | 68.20 | **+1.239** | [+0.032, +3.047] | 201 | 114 | 63 | 0.0372 |
| `interface_region|joint|alternating/rna` | `base_readout_4A` | 60.12 | 62.01 | **+1.892** | [+0.512, +3.823] | 195 | 90 | 39 | 0.0147 |
| `interface_region|joint|joint_random/protein` | `global` | 33.61 | 41.46 | **+7.854** | [+4.666, +12.079] | 203 | 975 | 386 | 3.61e-22 |
| `interface_region|joint|joint_random/protein` | `interface_5A` | 33.37 | 41.31 | **+7.937** | [+4.690, +12.287] | 201 | 975 | 386 | 3.61e-22 |
| `interface_region|joint|joint_random/rna` | `global` | 66.11 | 67.60 | **+1.485** | [+0.694, +2.640] | 203 | 103 | 40 | 0.0148 |
| `interface_region|joint|joint_random/rna` | `interface_5A` | 65.75 | 67.26 | **+1.505** | [+0.710, +2.674] | 201 | 103 | 40 | 0.0148 |
| `interface_region|joint|joint_random/rna` | `base_readout_4A` | 58.99 | 61.12 | **+2.139** | [+0.991, +3.819] | 195 | 93 | 37 | 0.0176 |
| `interface_region|joint|rna_first/protein` | `global` | 33.36 | 41.35 | **+7.988** | [+4.492, +12.532] | 203 | 960 | 369 | 1.25e-20 |
| `interface_region|joint|rna_first/protein` | `interface_5A` | 33.12 | 41.19 | **+8.074** | [+4.547, +12.754] | 201 | 960 | 369 | 1.25e-20 |
| `interface_region|joint|rna_first/rna` | `global` | 67.31 | 68.58 | **+1.267** | [+0.077, +3.090] | 203 | 114 | 60 | 0.0256 |
| `interface_region|joint|rna_first/rna` | `interface_5A` | 66.96 | 68.25 | **+1.289** | [+0.085, +3.159] | 201 | 114 | 60 | 0.0256 |
| `interface_region|joint|rna_first/rna` | `base_readout_4A` | 60.12 | 62.08 | **+1.956** | [+0.631, +3.901] | 195 | 90 | 36 | 0.00871 |
| `interface_region|protein_only|protein_first/protein` | `global` | 33.36 | 41.34 | **+7.977** | [+4.570, +12.456] | 203 | 960 | 372 | 2.16e-20 |
| `interface_region|protein_only|protein_first/protein` | `interface_5A` | 33.12 | 41.18 | **+8.062** | [+4.601, +12.669] | 201 | 960 | 372 | 2.16e-20 |
| `interface_region|rna_only|rna_first/rna` | `global` | 67.31 | 68.53 | **+1.214** | [+0.088, +2.911] | 203 | 120 | 63 | 0.0212 |
| `interface_region|rna_only|rna_first/rna` | `interface_5A` | 66.96 | 68.20 | **+1.235** | [+0.094, +2.967] | 201 | 120 | 63 | 0.0212 |
| `interface_region|rna_only|rna_first/rna` | `base_readout_4A` | 60.12 | 62.18 | **+2.061** | [+0.603, +3.982] | 195 | 99 | 36 | 0.00287 |

## 2. External Baselines (`Train-1641` Retrained & Official Upstream Pretrained)

### NA-MPNN_retrained

| Condition | 5Å Interface Gain (pp) | Cluster 95% CI (pp) | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| `global|joint|joint_random/protein` | -1.987 | [-4.927, +0.954] | 1026 | 1230 | 202 |
| `global|joint|joint_random/rna` | -10.898 | [-18.495, -4.973] | 532 | 942 | 202 |
| `global|protein_only|protein_first/protein` | +0.633 | [-2.709, +4.076] | 1057 | 1121 | 202 |
| `global|rna_only|rna_first/rna` | -12.248 | [-20.186, -6.522] | 514 | 924 | 202 |
| `interface_region|joint|alternating/protein` | -1.015 | [-4.153, +3.145] | 1059 | 1047 | 201 |
| `interface_region|joint|alternating/rna` | -12.881 | [-23.030, -1.788] | 510 | 1158 | 201 |
| `interface_region|joint|joint_random/protein` | -0.786 | [-3.797, +2.912] | 1077 | 1029 | 201 |
| `interface_region|joint|joint_random/rna` | -10.764 | [-19.888, -1.427] | 550 | 1057 | 201 |
| `interface_region|joint|rna_first/protein` | -0.834 | [-3.877, +3.168] | 1071 | 1035 | 201 |
| `interface_region|joint|rna_first/rna` | -13.252 | [-23.337, -2.351] | 510 | 1167 | 201 |
| `interface_region|protein_only|protein_first/protein` | +0.060 | [-3.191, +3.872] | 1128 | 999 | 201 |
| `interface_region|rna_only|rna_first/rna` | -13.421 | [-23.621, -2.252] | 513 | 1182 | 201 |

### LigandMPNN_retrained

| Condition | 5Å Interface Gain (pp) | Cluster 95% CI (pp) | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| `global|joint|joint_random/protein` | +0.448 | [-3.889, +5.136] | 1183 | 1153 | 202 |
| `global|protein_only|protein_first/protein` | +2.763 | [-1.498, +7.062] | 1255 | 1087 | 202 |
| `interface_region|joint|alternating/protein` | +3.350 | [-2.015, +9.426] | 1293 | 1077 | 201 |
| `interface_region|joint|joint_random/protein` | +3.033 | [-2.534, +9.391] | 1287 | 1094 | 201 |
| `interface_region|joint|rna_first/protein` | +3.350 | [-2.015, +9.426] | 1293 | 1077 | 201 |
| `interface_region|protein_only|protein_first/protein` | +3.350 | [-2.015, +9.426] | 1293 | 1077 | 201 |

### NA-MPNN_official

| Condition | 5Å Interface Gain (pp) | Cluster 95% CI (pp) | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| `global|joint|joint_random/protein` | +18.636 | [+13.443, +22.929] | 2207 | 650 | 202 |
| `global|joint|joint_random/rna` | +0.167 | [-5.773, +5.144] | 605 | 641 | 202 |
| `global|protein_only|protein_first/protein` | +19.562 | [+14.469, +23.980] | 2242 | 607 | 202 |
| `global|rna_only|rna_first/rna` | +1.210 | [-4.296, +6.553] | 611 | 597 | 202 |
| `interface_region|joint|alternating/protein` | +23.409 | [+18.412, +28.159] | 2331 | 558 | 201 |
| `interface_region|joint|alternating/rna` | -5.884 | [-14.471, +3.562] | 555 | 876 | 201 |
| `interface_region|joint|joint_random/protein` | +23.331 | [+18.608, +27.980] | 2317 | 562 | 201 |
| `interface_region|joint|joint_random/rna` | -2.064 | [-9.871, +5.821] | 614 | 735 | 201 |
| `interface_region|joint|rna_first/protein` | +22.597 | [+17.513, +27.282] | 2289 | 555 | 201 |
| `interface_region|joint|rna_first/rna` | -5.624 | [-14.000, +3.663] | 546 | 858 | 201 |
| `interface_region|protein_only|protein_first/protein` | +23.067 | [+18.279, +27.881] | 2292 | 552 | 201 |
| `interface_region|rna_only|rna_first/rna` | -5.370 | [-13.914, +3.960] | 570 | 864 | 201 |

### LigandMPNN_official

| Condition | 5Å Interface Gain (pp) | Cluster 95% CI (pp) | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| `global|joint|joint_random/protein` | +13.783 | [+11.539, +15.746] | 1612 | 557 | 202 |
| `global|protein_only|protein_first/protein` | +15.616 | [+12.645, +18.662] | 1673 | 531 | 202 |
| `interface_region|joint|alternating/protein` | +15.732 | [+12.168, +19.761] | 1614 | 411 | 201 |
| `interface_region|joint|joint_random/protein` | +15.697 | [+12.625, +19.546] | 1626 | 442 | 201 |
| `interface_region|joint|rna_first/protein` | +15.732 | [+12.168, +19.761] | 1614 | 411 | 201 |
| `interface_region|protein_only|protein_first/protein` | +15.732 | [+12.168, +19.761] | 1614 | 411 | 201 |

## 3. Data-Efficiency Scaling Law & Partner-Blind Negative Control

*Scaling-law rows below were measured with the compact symmetric predecessor architecture (15,906 parameters per polymer); the asymmetric 143,432-parameter champion additionally improves protein interface recovery by ~+1.7 pp on top of this plateau (see capacity-scaling analysis in the manuscript).*

| Training Regimen | Train Complexes | Protein 5Å Gain (pp) | RNA 5Å Gain (pp) |
|---|---:|---:|---:|
| Partner-blind calibration control | 1641 | +1.372 | +0.783 |
| PRMPNN (`10%` nested clusters) | 174 | **+4.836** | **+0.459** |
| PRMPNN (`25%` nested clusters) | 410 | **+7.343** | **+1.064** |
| PRMPNN (`50%` nested clusters) | 822 | **+6.821** | **+1.257** |
| PRMPNN (`100%` nested clusters) | 1641 | **+6.334** | **+1.495** |

## 4. Architectural, Dueling & Iterative Ablations

| Variant | Protein Gain (pp) | RNA Gain (pp) | Prot Rep/Reg | RNA Rep/Reg |
|---|---:|---:|---:|---:|
| `dueling_logit_only` | +8.300 | +1.032 | 279/93 | 22/6 |
| `dueling_node_only` | +2.011 | +0.197 | 127/79 | 7/6 |
| `full_prmpnn` | +8.652 | +1.121 | 338/128 | 24/9 |
| `no_conformer_peak_pool` | +8.824 | +1.121 | 335/116 | 24/9 |
| `no_global_iteration` | +8.546 | +1.021 | 338/130 | 23/9 |
| `no_local_self_consistency` | +8.569 | +1.100 | 337/130 | 24/9 |
| `no_rna_stem_shield` | +8.652 | +1.383 | 339/129 | 28/9 |
| `protein_no_candidate_competition` | +1.581 | +1.079 | 143/86 | 23/9 |
| `protein_no_cross_pose_attention` | +9.508 | +1.063 | 338/119 | 24/9 |
| `rounds_1` | +8.625 | +1.162 | 338/129 | 25/9 |
| `rounds_3` | +8.652 | +1.121 | 338/128 | 24/9 |
| `single_pass_no_iter` | +8.882 | +1.080 | 343/129 | 23/8 |

- **In-context component lesions (protein adapter, paired across complexes)**: bypassing candidate competition collapses the protein gain (`protein_no_candidate_competition`), whereas zeroing cross-chain pose attention or disabling conformer peak pooling leaves mean recovery statistically unchanged -- after joint training their geometric information is encoded redundantly in the competition pathway. Lesions measure necessity given trained weights, not sufficiency in isolation.
- `hard_sterics_no_soft_gate` is omitted from the table: the post-hoc steric-cutoff toggle is a no-op at inference because clash filtering is baked into the precomputed conformer fields, so soft steric gating cannot be isolated without a dedicated re-evaluation.

## 5. Reciprocal Belief Dynamics & Cross-Order Decoding Consistency

| Stage | Protein NLL ↓ | RNA NLL ↓ | Protein Acc (%) | RNA Acc (%) | Protein Acidic D/E (%) |
|---|---:|---:|---:|---:|---:|
| `frozen_prior` | 2.109 | 0.799 | 33.08 | 65.59 | 16.34 |
| `round_0` | 1.864 | 0.774 | 41.47 | 67.25 | 8.00 |
| `round_1` | 1.864 | 0.775 | 41.30 | 67.21 | 8.11 |
| `round_2` | 1.864 | 0.775 | 41.30 | 67.21 | 8.11 |
| `final_rollout` | 1.870 | 0.838 | 41.60 | 66.46 | 7.85 |

- **`prior` across 4 joint orders**: Protein agreement `94.88%` (spread `2.27 pp`), RNA agreement `94.63%` (spread `5.40 pp`).
- **`single_pass` across 4 joint orders**: Protein agreement `95.08%` (spread `3.27 pp`), RNA agreement `94.83%` (spread `5.12 pp`).
- **`prmpnn` across 4 joint orders**: Protein agreement `94.98%` (spread `3.25 pp`), RNA agreement `94.86%` (spread `5.04 pp`).

## 6. Biophysical Localization ('Where') & Channel Attribution ('Why')

### 6.1 Radial Distance Shells (Whole-Complex Joint Design)

| Polymer | Shell | Sites | Prior (%) | PRMPNN (%) | Net Gain (pp) | Modified (%) |
|---|---|---:|---:|---:|---:|---:|
| `protein` | <3.5 A (core contact) | 1808 | 32.96 | 41.10 | **+8.13** | 43.31 |
| `protein` | 3.5-5.0 A (interface rim) | 3299 | 30.92 | 35.25 | **+4.33** | 39.74 |
| `protein` | 5.0-7.5 A (proximal shell) | 6854 | 39.22 | 40.30 | **+1.08** | 21.78 |
| `protein` | >7.5 A (non-interface) | 52072 | 42.92 | 43.03 | **+0.12** | 7.34 |
| `rna` | <3.5 A (core contact) | 1215 | 47.57 | 49.30 | **+1.73** | 6.67 |
| `rna` | 3.5-5.0 A (interface rim) | 1152 | 49.91 | 50.00 | **+0.09** | 3.30 |
| `rna` | 5.0-7.5 A (proximal shell) | 996 | 53.11 | 52.91 | **-0.20** | 2.21 |
| `rna` | >7.5 A (non-interface) | 12912 | 53.40 | 53.52 | **+0.12** | 0.29 |

### 6.2 RNA Microzones & Stem Canonical Base-Pair Integrity

- **`ssRNA_base_hotspot_4A`** (`n=590`): Prior `53.90%`, Same-Data NA-MPNN `43.22%`, **PRMPNN `56.27%`**.
- **`paired_dsRNA_stem`** (`n=701`): Prior `78.46%`, Same-Data NA-MPNN `68.19%`, **PRMPNN `78.46%`**.
- **`phosphate_only_contact`** (`n=324`): Prior `61.42%`, Same-Data NA-MPNN `50.00%`, **PRMPNN `61.73%`**.
- **Stem pairing (`Native`, `n=157` pairs)**: Canonical WC+Wobble `53.50%` (WC `34.39%`, Wobble `19.11%`).
- **Stem pairing (`Frozen Prior`, `n=157` pairs)**: Canonical WC+Wobble `47.13%` (WC `37.58%`, Wobble `9.55%`).
- **Stem pairing (`Same-Data NA-MPNN`, `n=157` pairs)**: Canonical WC+Wobble `31.85%` (WC `24.20%`, Wobble `7.64%`).
- **Stem pairing (`PRMPNN`, `n=157` pairs)**: Canonical WC+Wobble `47.13%` (WC `37.58%`, Wobble `9.55%`).

### 6.3 Counterfactual Physical-Channel Attribution on Repaired Sites

- **`protein` · Electrostatics & PO4 Potential**: `20.4%` of positive margin (`Δlogit = 0.420`).
- **`protein` · Directional H-Bonding**: `21.0%` of positive margin (`Δlogit = 0.432`).
- **`protein` · Coplanar Aromatic & Cation-Pi**: `6.5%` of positive margin (`Δlogit = 0.133`).
- **`protein` · Steric Fit & Conformer Volume**: `52.2%` of positive margin (`Δlogit = 1.075`).
- **`rna` · Directional H-Bond & Bidentate**: `92.3%` of positive margin (`Δlogit = 1.052`).
- **`rna` · Electrostatic Dipoles**: `4.2%` of positive margin (`Δlogit = 0.048`).
- **`rna` · Coplanar Pi & Cation-Pi Stacking**: `1.0%` of positive margin (`Δlogit = 0.011`).
- **`rna` · Steric Pocket Fit**: `2.5%` of positive margin (`Δlogit = 0.028`).
- **`rna` · Intra-RNA Base-Pair Compatibility**: `0.0%` of positive margin (`Δlogit = 0.000`).

## 7. AlphaFold 3 Single-Sequence Co-Folding Validation (`20` Independent Clusters)

| Condition | Mean ipTM ↑ | Median ipTM ↑ | Mean iPAE_min (Å) ↓ | Median Pocket iRMSD (Å) ↓ | ipTM ≥ 0.50 (%) |
|---|---:|---:|---:|---:|---:|
| `native` | **0.469** | 0.485 | 6.76 | 11.70 | 45.0 |
| `prior_interface_region` | **0.412** | 0.375 | 7.76 | 13.02 | 40.0 |
| `nampnn_interface_region` | **0.410** | 0.425 | 7.73 | 13.04 | 35.0 |
| `prmpnn_interface_region` | **0.406** | 0.460 | 7.82 | 13.84 | 45.0 |
| `prior_global` | **0.354** | 0.355 | 8.74 | 15.88 | 15.0 |
| `nampnn_global` | **0.255** | 0.235 | 11.74 | 15.85 | 10.0 |
| `prmpnn_global` | **0.409** | 0.470 | 8.43 | 13.47 | 35.0 |

## 8. Coordinate-Noise Robustness, Sampling Pareto & Bilateral Specificity

- **Backbone noise `σ = 0.0 Å` (Protein / RNA %)**: Prior `32.95 / 65.34`, Same-Data NA-MPNN `32.52 / 54.76`, **PRMPNN `41.60 / 66.46`**.
- **Backbone noise `σ = 0.15 Å` (Protein / RNA %)**: Prior `32.48 / 66.52`, Same-Data NA-MPNN `30.33 / 55.49`, **PRMPNN `39.16 / 66.69`**.
- **Backbone noise `σ = 0.3 Å` (Protein / RNA %)**: Prior `28.92 / 61.06`, Same-Data NA-MPNN `23.75 / 51.23`, **PRMPNN `32.87 / 60.85`**.
- **Backbone noise `σ = 0.5 Å` (Protein / RNA %)**: Prior `19.63 / 56.24`, Same-Data NA-MPNN `19.70 / 47.51`, **PRMPNN `23.67 / 55.84`**.
- **Backbone noise `σ = 0.8 Å` (Protein / RNA %)**: Prior `12.87 / 44.73`, Same-Data NA-MPNN `15.31 / 37.66`, **PRMPNN `17.12 / 45.23`**.
- **Decoy `charge_swap` (`n=199`)**: Prior win rate `96.5%` (AUROC `71.9%`) vs **PRMPNN `98.0%` (AUROC `74.7%`)**.
- **Decoy `composition_shuffle` (`n=199`)**: Prior win rate `100.0%` (AUROC `100.0%`) vs **PRMPNN `100.0%` (AUROC `100.0%`)**.
- **Decoy `cross_complex_partner_swap` (`n=189`)**: Prior win rate `91.5%` (AUROC `91.0%`) vs **PRMPNN `91.5%` (AUROC `91.3%`)**.

## 9. Representative Bilateral Co-Repaired Complexes

- **`6LSF-ASSEMBLY1`**: Protein `+21.05 pp` (`5/1`), RNA `+8.33 pp` (`1/0`).
- **`1P6V-ASSEMBLY1`**: Protein `+37.50 pp` (`3/0`), RNA `+16.67 pp` (`1/0`).
- **`4PMW-ASSEMBLY1`**: Protein `+27.27 pp` (`3/0`), RNA `+12.50 pp` (`1/0`).
- **`11GK-ASSEMBLY1`**: Protein `+16.67 pp` (`3/0`), RNA `+11.11 pp` (`1/0`).
- **`7ACT-ASSEMBLY1`**: Protein `+33.33 pp` (`2/0`), RNA `+20.00 pp` (`1/0`).
- **`8E28-ASSEMBLY1`**: Protein `+18.18 pp` (`2/0`), RNA `+12.50 pp` (`1/0`).
