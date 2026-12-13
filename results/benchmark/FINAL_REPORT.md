# PRMPNN Final Evaluation & Mechanistic Report

- **Architecture**: PRMPNN Unified Conformer-Physics Dueling Adapter (`rounds=2`, `site_steps=2`, `damping=0.65`)
- **Trainable Parameters**: `31,812` (`15,906` protein + `15,906` RNA)
- **Input Policy**: Strict identity-neutral backbone coordinates (`N, CA, C, O, virtual CB*` & `12` RNA sugar–phosphate heavy atoms)
- **Checkpoint SHA-256**: `67ce6936183169ab525c77a110a6c2016ef7ba1b7b3445c41ea1536da55a707c` (selected exclusively on `Val-205` prior to unlocking `Test-205`)

## 1. Locked `Test-205` Benchmark (`73` Independent Structural Clusters)

| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes | Repairs | Regressions | McNemar p |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `global|joint|joint_random/protein` | `global` | 39.50 | 40.59 | **+1.092** | [+0.538, +1.627] | 205 | 1574 | 1159 | 2.39e-15 |
| `global|joint|joint_random/protein` | `interface_5A` | 29.97 | 34.71 | **+4.741** | [+2.737, +6.679] | 202 | 721 | 370 | 3.1e-26 |
| `global|joint|joint_random/rna` | `global` | 47.99 | 49.22 | **+1.235** | [+0.420, +2.508] | 205 | 78 | 40 | 0.000659 |
| `global|joint|joint_random/rna` | `interface_5A` | 48.32 | 49.82 | **+1.501** | [+0.528, +3.062] | 202 | 61 | 34 | 0.00764 |
| `global|joint|joint_random/rna` | `base_readout_4A` | 47.41 | 48.73 | **+1.320** | [-0.360, +2.965] | 201 | 53 | 26 | 0.00344 |
| `global|protein_only|protein_first/protein` | `global` | 38.11 | 39.48 | **+1.376** | [+0.788, +2.064] | 205 | 2226 | 1764 | 2.92e-13 |
| `global|protein_only|protein_first/protein` | `interface_5A` | 27.44 | 33.25 | **+5.809** | [+3.915, +7.790] | 202 | 753 | 366 | 8.38e-31 |
| `global|rna_only|rna_first/rna` | `global` | 47.16 | 47.69 | **+0.524** | [-0.649, +2.121] | 205 | 104 | 87 | 0.247 |
| `global|rna_only|rna_first/rna` | `interface_5A` | 46.77 | 47.52 | **+0.745** | [-0.515, +2.378] | 202 | 80 | 59 | 0.0898 |
| `global|rna_only|rna_first/rna` | `base_readout_4A` | 46.61 | 47.80 | **+1.186** | [+0.015, +2.787] | 201 | 62 | 31 | 0.00187 |
| `interface_region|joint|alternating/protein` | `global` | 33.36 | 39.54 | **+6.176** | [+3.799, +9.474] | 203 | 843 | 366 | 3.53e-15 |
| `interface_region|joint|alternating/protein` | `interface_5A` | 33.12 | 39.36 | **+6.242** | [+3.844, +9.604] | 201 | 843 | 366 | 3.53e-15 |
| `interface_region|joint|alternating/rna` | `global` | 67.31 | 68.66 | **+1.349** | [+0.176, +3.120] | 203 | 120 | 60 | 0.0142 |
| `interface_region|joint|alternating/rna` | `interface_5A` | 66.96 | 68.34 | **+1.372** | [+0.190, +3.193] | 201 | 120 | 60 | 0.0142 |
| `interface_region|joint|alternating/rna` | `base_readout_4A` | 60.12 | 62.25 | **+2.127** | [+0.678, +4.036] | 195 | 96 | 33 | 0.00229 |
| `interface_region|joint|joint_random/protein` | `global` | 33.61 | 39.87 | **+6.265** | [+3.850, +9.588] | 203 | 872 | 384 | 1.15e-17 |
| `interface_region|joint|joint_random/protein` | `interface_5A` | 33.37 | 39.70 | **+6.334** | [+3.885, +9.705] | 201 | 872 | 384 | 1.15e-17 |
| `interface_region|joint|joint_random/rna` | `global` | 66.11 | 67.59 | **+1.475** | [+0.678, +2.696] | 203 | 105 | 39 | 0.0101 |
| `interface_region|joint|joint_random/rna` | `interface_5A` | 65.75 | 67.25 | **+1.495** | [+0.695, +2.723] | 201 | 105 | 39 | 0.0101 |
| `interface_region|joint|joint_random/rna` | `base_readout_4A` | 58.99 | 61.17 | **+2.186** | [+1.038, +3.933] | 195 | 95 | 35 | 0.0119 |
| `interface_region|joint|rna_first/protein` | `global` | 33.36 | 39.57 | **+6.205** | [+3.820, +9.586] | 203 | 837 | 363 | 4.16e-15 |
| `interface_region|joint|rna_first/protein` | `interface_5A` | 33.12 | 39.39 | **+6.272** | [+3.838, +9.678] | 201 | 837 | 363 | 4.16e-15 |
| `interface_region|joint|rna_first/rna` | `global` | 67.31 | 68.66 | **+1.349** | [+0.176, +3.120] | 203 | 120 | 60 | 0.0142 |
| `interface_region|joint|rna_first/rna` | `interface_5A` | 66.96 | 68.34 | **+1.372** | [+0.190, +3.193] | 201 | 120 | 60 | 0.0142 |
| `interface_region|joint|rna_first/rna` | `base_readout_4A` | 60.12 | 62.25 | **+2.127** | [+0.678, +4.036] | 195 | 96 | 33 | 0.00229 |
| `interface_region|protein_only|protein_first/protein` | `global` | 33.36 | 39.50 | **+6.141** | [+3.719, +9.702] | 203 | 828 | 360 | 6.75e-15 |
| `interface_region|protein_only|protein_first/protein` | `interface_5A` | 33.12 | 39.33 | **+6.207** | [+3.758, +9.786] | 201 | 828 | 360 | 6.75e-15 |
| `interface_region|rna_only|rna_first/rna` | `global` | 67.31 | 68.53 | **+1.214** | [+0.088, +2.911] | 203 | 117 | 60 | 0.0191 |
| `interface_region|rna_only|rna_first/rna` | `interface_5A` | 66.96 | 68.20 | **+1.235** | [+0.094, +2.967] | 201 | 117 | 60 | 0.0191 |
| `interface_region|rna_only|rna_first/rna` | `base_readout_4A` | 60.12 | 62.18 | **+2.061** | [+0.603, +3.982] | 195 | 96 | 33 | 0.00229 |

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

| Training Regimen | Train Complexes | Protein 5Å Gain (pp) | RNA 5Å Gain (pp) |
|---|---:|---:|---:|
| Partner-blind calibration control | 1641 | +1.372 | +0.783 |
| PRMPNN (`10%` nested clusters) | 174 | **+5.659** | **+0.496** |
| PRMPNN (`25%` nested clusters) | 410 | **+8.379** | **+0.471** |
| PRMPNN (`50%` nested clusters) | 822 | **+9.310** | **+0.788** |
| PRMPNN (`100%` nested clusters) | 1641 | **+7.126** | **+1.139** |

## 4. Architectural, Dueling & Iterative Ablations

| Variant | Protein Gain (pp) | RNA Gain (pp) | Prot Rep/Reg | RNA Rep/Reg |
|---|---:|---:|---:|---:|
| `dueling_logit_only` | +5.751 | +0.997 | 234/88 | 21/6 |
| `dueling_node_only` | +1.760 | +0.238 | 127/69 | 8/6 |
| `full_prmpnn` | +7.126 | +1.139 | 300/123 | 25/9 |
| `no_conformer_peak_pool` | +7.195 | +1.197 | 313/118 | 25/9 |
| `no_global_iteration` | +7.334 | +1.098 | 304/120 | 24/9 |
| `no_local_self_consistency` | +7.125 | +1.114 | 298/121 | 25/9 |
| `no_rna_stem_shield` | +7.126 | +1.305 | 300/123 | 27/9 |
| `rounds_1` | +7.151 | +1.139 | 301/123 | 25/9 |
| `rounds_3` | +7.104 | +1.139 | 299/122 | 25/9 |
| `single_pass_no_iter` | +6.810 | +1.135 | 294/118 | 24/8 |

## 5. Reciprocal Belief Dynamics & Cross-Order Decoding Consistency

| Stage | Protein NLL ↓ | RNA NLL ↓ | Protein Acc (%) | RNA Acc (%) | Protein Acidic D/E (%) |
|---|---:|---:|---:|---:|---:|
| `frozen_prior` | 2.109 | 0.799 | 33.08 | 65.59 | 16.34 |
| `round_0` | 1.828 | 0.774 | 39.80 | 67.25 | 7.79 |
| `round_1` | 1.830 | 0.775 | 39.33 | 67.15 | 7.89 |
| `round_2` | 1.830 | 0.775 | 39.30 | 67.21 | 7.89 |
| `final_rollout` | 1.835 | 0.837 | 40.08 | 66.48 | 7.55 |

- **`prior` across 4 joint orders**: Protein agreement `94.88%` (spread `2.27 pp`), RNA agreement `94.63%` (spread `5.40 pp`).
- **`single_pass` across 4 joint orders**: Protein agreement `95.41%` (spread `3.14 pp`), RNA agreement `94.94%` (spread `5.07 pp`).
- **`prmpnn` across 4 joint orders**: Protein agreement `95.25%` (spread `3.08 pp`), RNA agreement `94.85%` (spread `5.11 pp`).

## 6. Biophysical Localization ('Where') & Channel Attribution ('Why')

### 6.1 Radial Distance Shells (Whole-Complex Joint Design)

| Polymer | Shell | Sites | Prior (%) | PRMPNN (%) | Net Gain (pp) | Modified (%) |
|---|---|---:|---:|---:|---:|---:|
| `protein` | <3.5 A (core contact) | 1808 | 32.96 | 41.43 | **+8.46** | 40.93 |
| `protein` | 3.5-5.0 A (interface rim) | 3299 | 30.92 | 35.07 | **+4.15** | 38.71 |
| `protein` | 5.0-7.5 A (proximal shell) | 6854 | 39.22 | 40.11 | **+0.89** | 20.32 |
| `protein` | >7.5 A (non-interface) | 52072 | 42.92 | 43.04 | **+0.12** | 6.92 |
| `rna` | <3.5 A (core contact) | 1215 | 47.57 | 49.38 | **+1.81** | 7.33 |
| `rna` | 3.5-5.0 A (interface rim) | 1152 | 49.91 | 50.00 | **+0.09** | 3.56 |
| `rna` | 5.0-7.5 A (proximal shell) | 996 | 53.11 | 53.11 | **+0.00** | 2.21 |
| `rna` | >7.5 A (non-interface) | 12912 | 53.40 | 53.52 | **+0.12** | 0.29 |

### 6.2 RNA Microzones & Stem Canonical Base-Pair Integrity

- **`ssRNA_base_hotspot_4A`** (`n=590`): Prior `53.90%`, Same-Data NA-MPNN `43.22%`, **PRMPNN `56.44%`**.
- **`paired_dsRNA_stem`** (`n=701`): Prior `78.46%`, Same-Data NA-MPNN `68.19%`, **PRMPNN `78.46%`**.
- **`phosphate_only_contact`** (`n=324`): Prior `61.42%`, Same-Data NA-MPNN `50.00%`, **PRMPNN `61.73%`**.
- **Stem pairing (`Native`, `n=157` pairs)**: Canonical WC+Wobble `53.50%` (WC `34.39%`, Wobble `19.11%`).
- **Stem pairing (`Frozen Prior`, `n=157` pairs)**: Canonical WC+Wobble `47.13%` (WC `37.58%`, Wobble `9.55%`).
- **Stem pairing (`Same-Data NA-MPNN`, `n=157` pairs)**: Canonical WC+Wobble `31.85%` (WC `24.20%`, Wobble `7.64%`).
- **Stem pairing (`PRMPNN`, `n=157` pairs)**: Canonical WC+Wobble `47.13%` (WC `37.58%`, Wobble `9.55%`).

### 6.3 Counterfactual Physical-Channel Attribution on Repaired Sites

- **`protein` · Electrostatics & PO4 Potential**: `23.4%` of positive margin (`Δlogit = 0.431`).
- **`protein` · Directional H-Bonding**: `11.0%` of positive margin (`Δlogit = 0.202`).
- **`protein` · Coplanar Aromatic & Cation-Pi**: `5.9%` of positive margin (`Δlogit = 0.108`).
- **`protein` · Steric Fit & Conformer Volume**: `59.7%` of positive margin (`Δlogit = 1.099`).
- **`rna` · Directional H-Bond & Bidentate**: `92.3%` of positive margin (`Δlogit = 1.037`).
- **`rna` · Electrostatic Dipoles**: `4.1%` of positive margin (`Δlogit = 0.046`).
- **`rna` · Coplanar Pi & Cation-Pi Stacking**: `1.1%` of positive margin (`Δlogit = 0.013`).
- **`rna` · Steric Pocket Fit**: `2.5%` of positive margin (`Δlogit = 0.028`).
- **`rna` · Intra-RNA Base-Pair Compatibility**: `0.0%` of positive margin (`Δlogit = 0.000`).

## 7. AlphaFold 3 Single-Sequence Co-Folding Validation (`20` Independent Clusters)

| Condition | Mean ipTM ↑ | Median ipTM ↑ | Mean iPAE_min (Å) ↓ | Median Pocket iRMSD (Å) ↓ | ipTM ≥ 0.50 (%) |
|---|---:|---:|---:|---:|---:|
| `native` | **0.469** | 0.485 | 6.76 | 11.70 | 45.0 |
| `prior_interface_region` | **0.412** | 0.375 | 7.76 | 13.02 | 40.0 |
| `nampnn_interface_region` | **0.410** | 0.425 | 7.73 | 13.04 | 35.0 |
| `prmpnn_interface_region` | **0.399** | 0.400 | 8.92 | 13.86 | 35.0 |
| `prior_global` | **0.354** | 0.355 | 8.74 | 15.88 | 15.0 |
| `nampnn_global` | **0.255** | 0.235 | 11.74 | 15.85 | 10.0 |
| `prmpnn_global` | **0.381** | 0.390 | 8.22 | 13.81 | 25.0 |

## 8. Coordinate-Noise Robustness, Sampling Pareto & Bilateral Specificity

- **Backbone noise `σ = 0.0 Å` (Protein / RNA %)**: Prior `32.95 / 65.34`, Same-Data NA-MPNN `32.52 / 54.76`, **PRMPNN `40.08 / 66.48`**.
- **Backbone noise `σ = 0.15 Å` (Protein / RNA %)**: Prior `32.48 / 66.52`, Same-Data NA-MPNN `30.33 / 55.49`, **PRMPNN `38.08 / 66.72`**.
- **Backbone noise `σ = 0.3 Å` (Protein / RNA %)**: Prior `28.92 / 61.06`, Same-Data NA-MPNN `23.75 / 51.23`, **PRMPNN `33.24 / 60.98`**.
- **Backbone noise `σ = 0.5 Å` (Protein / RNA %)**: Prior `19.63 / 56.24`, Same-Data NA-MPNN `19.70 / 47.51`, **PRMPNN `23.74 / 55.73`**.
- **Backbone noise `σ = 0.8 Å` (Protein / RNA %)**: Prior `12.87 / 44.73`, Same-Data NA-MPNN `15.31 / 37.66`, **PRMPNN `16.90 / 45.34`**.
- **Decoy `charge_swap` (`n=199`)**: Prior win rate `96.5%` (AUROC `71.9%`) vs **PRMPNN `97.5%` (AUROC `75.0%`)**.
- **Decoy `composition_shuffle` (`n=199`)**: Prior win rate `100.0%` (AUROC `100.0%`) vs **PRMPNN `100.0%` (AUROC `100.0%`)**.
- **Decoy `cross_complex_partner_swap` (`n=189`)**: Prior win rate `91.5%` (AUROC `91.0%`) vs **PRMPNN `91.5%` (AUROC `91.8%`)**.

## 9. Representative Bilateral Co-Repaired Complexes

- **`4PMW-ASSEMBLY1`**: Protein `+27.27 pp` (`3/0`), RNA `+12.50 pp` (`1/0`).
- **`11GK-ASSEMBLY1`**: Protein `+16.67 pp` (`3/0`), RNA `+11.11 pp` (`1/0`).
- **`7ACT-ASSEMBLY1`**: Protein `+33.33 pp` (`2/0`), RNA `+20.00 pp` (`1/0`).
- **`1P6V-ASSEMBLY1`**: Protein `+25.00 pp` (`2/0`), RNA `+16.67 pp` (`1/0`).
- **`2MJH-ASSEMBLY1`**: Protein `+20.00 pp` (`2/0`), RNA `+16.67 pp` (`1/0`).
- **`8BF8-ASSEMBLY1`**: Protein `+11.76 pp` (`4/2`), RNA `+8.33 pp` (`1/0`).
