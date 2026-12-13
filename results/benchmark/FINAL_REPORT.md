# PRMPNN final report

Selected model: M3. Selection used Val-205 only.
RNA/protein target status recorded at sealing: True.

## Complete Val-205 comparison

| Model | Mean of 12 interface gains (pp) | RNA mean (pp) | RNA cluster 95% CI | Target met |
|---|---:|---:|---|---|
| M3 | +4.054 | +1.268 | [0.5310540200102639, 2.756002360103969] | True |
| M2 | +3.633 | +1.096 | [0.5374057164123717, 2.1728542764589838] | True |
| M1 | +3.446 | +0.983 | [0.2594792732907108, 2.3544809089158862] | True |
Frozen-prior recovery drift from historical reference for M3: maximum 0.0445 pp across conditions. Absolute model differences are retained in VAL_COMPARISON.json.
Frozen-prior recovery drift from historical reference for M2: maximum 0.0445 pp across conditions. Absolute model differences are retained in VAL_COMPARISON.json.
Frozen-prior recovery drift from historical reference for M1: maximum 0.0445 pp across conditions. Absolute model differences are retained in VAL_COMPARISON.json.

Mean of 12 interface condition gains; prefer M3/M2 when paired cluster CI includes equality. Stop for significant negative RNA mean, nonpositive protein interface mean, or significant condition loss below -3 pp.

## Formal Test-205

# PRMPNN · Test benchmark

| Condition | Region | Prior (%) | PRMPNN (%) | Gain (pp) | Cluster 95% CI (pp) | Complexes | Repairs | Regressions | McNemar p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| global\|joint\|joint_random/protein | global | 39.50 | 40.59 | +1.092 | [+0.538, +1.627] | 205 | 1574 | 1159 | 2.39e-15 |
| global\|joint\|joint_random/protein | interface_5A | 29.97 | 34.71 | +4.741 | [+2.737, +6.679] | 202 | 721 | 370 | 3.1e-26 |
| global\|joint\|joint_random/rna | base_readout_4A | 47.41 | 48.73 | +1.320 | [-0.360, +2.965] | 201 | 53 | 26 | 0.00344 |
| global\|joint\|joint_random/rna | global | 47.99 | 49.22 | +1.235 | [+0.420, +2.508] | 205 | 78 | 40 | 0.000659 |
| global\|joint\|joint_random/rna | interface_5A | 48.32 | 49.82 | +1.501 | [+0.528, +3.062] | 202 | 61 | 34 | 0.00764 |
| global\|protein_only\|protein_first/protein | global | 38.11 | 39.48 | +1.376 | [+0.788, +2.064] | 205 | 2226 | 1764 | 2.92e-13 |
| global\|protein_only\|protein_first/protein | interface_5A | 27.44 | 33.25 | +5.809 | [+3.915, +7.790] | 202 | 753 | 366 | 8.38e-31 |
| global\|rna_only\|rna_first/rna | base_readout_4A | 46.61 | 47.80 | +1.186 | [+0.015, +2.787] | 201 | 62 | 31 | 0.00187 |
| global\|rna_only\|rna_first/rna | global | 47.16 | 47.69 | +0.524 | [-0.649, +2.121] | 205 | 104 | 87 | 0.247 |
| global\|rna_only\|rna_first/rna | interface_5A | 46.77 | 47.52 | +0.745 | [-0.515, +2.378] | 202 | 80 | 59 | 0.0898 |
| interface_region\|joint\|alternating/protein | global | 33.36 | 39.54 | +6.176 | [+3.799, +9.474] | 203 | 843 | 366 | 3.53e-15 |
| interface_region\|joint\|alternating/protein | interface_5A | 33.12 | 39.36 | +6.242 | [+3.844, +9.604] | 201 | 843 | 366 | 3.53e-15 |
| interface_region\|joint\|alternating/rna | base_readout_4A | 60.12 | 62.25 | +2.127 | [+0.678, +4.036] | 195 | 96 | 33 | 0.00229 |
| interface_region\|joint\|alternating/rna | global | 67.31 | 68.66 | +1.349 | [+0.176, +3.120] | 203 | 120 | 60 | 0.0142 |
| interface_region\|joint\|alternating/rna | interface_5A | 66.96 | 68.34 | +1.372 | [+0.190, +3.193] | 201 | 120 | 60 | 0.0142 |
| interface_region\|joint\|joint_random/protein | global | 33.61 | 39.87 | +6.265 | [+3.850, +9.588] | 203 | 872 | 384 | 1.15e-17 |
| interface_region\|joint\|joint_random/protein | interface_5A | 33.37 | 39.70 | +6.334 | [+3.885, +9.705] | 201 | 872 | 384 | 1.15e-17 |
| interface_region\|joint\|joint_random/rna | base_readout_4A | 58.99 | 61.17 | +2.186 | [+1.038, +3.933] | 195 | 95 | 35 | 0.0119 |
| interface_region\|joint\|joint_random/rna | global | 66.11 | 67.59 | +1.475 | [+0.678, +2.696] | 203 | 105 | 39 | 0.0101 |
| interface_region\|joint\|joint_random/rna | interface_5A | 65.75 | 67.25 | +1.495 | [+0.695, +2.723] | 201 | 105 | 39 | 0.0101 |
| interface_region\|joint\|rna_first/protein | global | 33.36 | 39.57 | +6.205 | [+3.820, +9.586] | 203 | 837 | 363 | 4.16e-15 |
| interface_region\|joint\|rna_first/protein | interface_5A | 33.12 | 39.39 | +6.272 | [+3.838, +9.678] | 201 | 837 | 363 | 4.16e-15 |
| interface_region\|joint\|rna_first/rna | base_readout_4A | 60.12 | 62.25 | +2.127 | [+0.678, +4.036] | 195 | 96 | 33 | 0.00229 |
| interface_region\|joint\|rna_first/rna | global | 67.31 | 68.66 | +1.349 | [+0.176, +3.120] | 203 | 120 | 60 | 0.0142 |
| interface_region\|joint\|rna_first/rna | interface_5A | 66.96 | 68.34 | +1.372 | [+0.190, +3.193] | 201 | 120 | 60 | 0.0142 |
| interface_region\|protein_only\|protein_first/protein | global | 33.36 | 39.50 | +6.141 | [+3.719, +9.702] | 203 | 828 | 360 | 6.75e-15 |
| interface_region\|protein_only\|protein_first/protein | interface_5A | 33.12 | 39.33 | +6.207 | [+3.758, +9.786] | 201 | 828 | 360 | 6.75e-15 |
| interface_region\|rna_only\|rna_first/rna | base_readout_4A | 60.12 | 62.18 | +2.061 | [+0.603, +3.982] | 195 | 96 | 33 | 0.00229 |
| interface_region\|rna_only\|rna_first/rna | global | 67.31 | 68.53 | +1.214 | [+0.088, +2.911] | 203 | 117 | 60 | 0.0191 |
| interface_region\|rna_only\|rna_first/rna | interface_5A | 66.96 | 68.20 | +1.235 | [+0.094, +2.967] | 201 | 117 | 60 | 0.0191 |


## External baseline NA-MPNN_retrained

| Condition | Gain (pp) | 95% CI | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| global / joint / joint_random/protein | -1.987 | [-4.927310609110933, 0.9537742579479258] | 1026 | 1230 | 202 |
| global / joint / joint_random/rna | -10.898 | [-18.495104751136537, -4.973376262832747] | 532 | 942 | 202 |
| global / protein_only / protein_first/protein | +0.633 | [-2.7088926196628704, 4.075974855055812] | 1057 | 1121 | 202 |
| global / rna_only / rna_first/rna | -12.248 | [-20.186431303768423, -6.522289847163867] | 514 | 924 | 202 |
| interface_region / joint / alternating/protein | -1.015 | [-4.153017992294022, 3.1454252601031287] | 1059 | 1047 | 201 |
| interface_region / joint / alternating/rna | -12.881 | [-23.030429273395914, -1.7880460886927023] | 510 | 1158 | 201 |
| interface_region / joint / joint_random/protein | -0.786 | [-3.796992480523474, 2.9117796983120834] | 1077 | 1029 | 201 |
| interface_region / joint / joint_random/rna | -10.764 | [-19.888243631841338, -1.4271339920694808] | 550 | 1057 | 201 |
| interface_region / joint / rna_first/protein | -0.834 | [-3.87686117469571, 3.1676315887892685] | 1071 | 1035 | 201 |
| interface_region / joint / rna_first/rna | -13.252 | [-23.337064609427955, -2.350959775992522] | 510 | 1167 | 201 |
| interface_region / protein_only / protein_first/protein | +0.060 | [-3.1906571799764527, 3.8722048321252855] | 1128 | 999 | 201 |
| interface_region / rna_only / rna_first/rna | -13.421 | [-23.620980973658156, -2.2520875106197153] | 513 | 1182 | 201 |

## External baseline LigandMPNN_retrained

| Condition | Gain (pp) | 95% CI | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| global / joint / joint_random/protein | +0.448 | [-3.8891540951794163, 5.1357409882141996] | 1183 | 1153 | 202 |
| global / protein_only / protein_first/protein | +2.763 | [-1.4981976027091979, 7.0617697877132075] | 1255 | 1087 | 202 |
| interface_region / joint / alternating/protein | +3.350 | [-2.01516064941308, 9.426370449226418] | 1293 | 1077 | 201 |
| interface_region / joint / joint_random/protein | +3.033 | [-2.533613012839323, 9.391402030244821] | 1287 | 1094 | 201 |
| interface_region / joint / rna_first/protein | +3.350 | [-2.01516064941308, 9.426370449226418] | 1293 | 1077 | 201 |
| interface_region / protein_only / protein_first/protein | +3.350 | [-2.01516064941308, 9.426370449226418] | 1293 | 1077 | 201 |

## External baseline NA-MPNN_official

| Condition | Gain (pp) | 95% CI | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| global / joint / joint_random/protein | +18.636 | [13.44255213251493, 22.928533012864794] | 2207 | 650 | 202 |
| global / joint / joint_random/rna | +0.167 | [-5.773381015823012, 5.1438192800281834] | 605 | 641 | 202 |
| global / protein_only / protein_first/protein | +19.562 | [14.469230491085831, 23.98000716117623] | 2242 | 607 | 202 |
| global / rna_only / rna_first/rna | +1.210 | [-4.296379301979984, 6.5531578156854415] | 611 | 597 | 202 |
| interface_region / joint / alternating/protein | +23.409 | [18.411760996907514, 28.159117101617046] | 2331 | 558 | 201 |
| interface_region / joint / alternating/rna | -5.884 | [-14.471107672104797, 3.5615319808914108] | 555 | 876 | 201 |
| interface_region / joint / joint_random/protein | +23.331 | [18.607790048204176, 27.97954774224959] | 2317 | 562 | 201 |
| interface_region / joint / joint_random/rna | -2.064 | [-9.870897466310629, 5.820841023648018] | 614 | 735 | 201 |
| interface_region / joint / rna_first/protein | +22.597 | [17.51347054624562, 27.282071564332348] | 2289 | 555 | 201 |
| interface_region / joint / rna_first/rna | -5.624 | [-13.999806551764038, 3.662686415608606] | 546 | 858 | 201 |
| interface_region / protein_only / protein_first/protein | +23.067 | [18.278809223614175, 27.88141216429603] | 2292 | 552 | 201 |
| interface_region / rna_only / rna_first/rna | -5.370 | [-13.91362429081284, 3.9600911754218546] | 570 | 864 | 201 |

## External baseline LigandMPNN_official

| Condition | Gain (pp) | 95% CI | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| global / joint / joint_random/protein | +13.783 | [11.53917057361489, 15.746137189503381] | 1612 | 557 | 202 |
| global / protein_only / protein_first/protein | +15.616 | [12.64475858576224, 18.66208627912151] | 1673 | 531 | 202 |
| interface_region / joint / alternating/protein | +15.732 | [12.16771563305202, 19.761294201877313] | 1614 | 411 | 201 |
| interface_region / joint / joint_random/protein | +15.697 | [12.625009839762658, 19.545550475513533] | 1626 | 442 | 201 |
| interface_region / joint / rna_first/protein | +15.732 | [12.16771563305202, 19.761294201877313] | 1614 | 411 | 201 |
| interface_region / protein_only / protein_first/protein | +15.732 | [12.16771563305202, 19.761294201877313] | 1614 | 411 | 201 |

## Ablation study

| Condition | Gain (pp) | 95% CI | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| final/protein | +7.126 | [4.480652812679774, 10.78433687839797] | 300 | 123 | 201 |
| final/rna | +1.139 | [0.39191661015751056, 2.2091346237094216] | 25 | 9 | 201 |
| head_hidden_only/protein | +1.760 | [-0.6530343298132371, 4.134162822733219] | 127 | 69 | 201 |
| head_hidden_only/rna | +0.238 | [-0.16831992767980786, 0.7118849960388461] | 8 | 6 | 201 |
| head_logit_only/protein | +5.751 | [3.9918390671562873, 7.939925461083532] | 234 | 88 | 201 |
| head_logit_only/rna | +0.997 | [0.2740803058403675, 2.011104147105167] | 21 | 6 | 201 |
| iterative/protein | +7.126 | [4.480652812679774, 10.78433687839797] | 300 | 123 | 201 |
| iterative/rna | +1.139 | [0.39191661015751056, 2.2091346237094216] | 25 | 9 | 201 |
| rounds_0/protein | +7.334 | [4.710509746090038, 10.889805218245348] | 304 | 120 | 201 |
| rounds_0/rna | +1.098 | [0.3624350026421087, 2.173182014827412] | 24 | 9 | 201 |
| rounds_1/protein | +7.151 | [4.526434608147281, 10.78433687839797] | 301 | 123 | 201 |
| rounds_1/rna | +1.139 | [0.39191661015751056, 2.2091346237094216] | 25 | 9 | 201 |
| rounds_2/protein | +7.126 | [4.480652812679774, 10.78433687839797] | 300 | 123 | 201 |
| rounds_2/rna | +1.139 | [0.39191661015751056, 2.2091346237094216] | 25 | 9 | 201 |
| rounds_3/protein | +7.104 | [4.474996488561392, 10.69165295338524] | 299 | 122 | 201 |
| rounds_3/rna | +1.139 | [0.39191661015751056, 2.2091346237094216] | 25 | 9 | 201 |
| separate/protein | +6.061 | [3.219908104283881, 9.813834960838511] | 274 | 118 | 201 |
| separate/rna | +1.751 | [0.694614358849693, 3.165137562464565] | 36 | 10 | 201 |
| shared/protein | +6.551 | [3.932803515728254, 10.153783274355897] | 295 | 126 | 201 |
| shared/rna | +0.989 | [0.3666032692868211, 1.8055179063826365] | 22 | 6 | 201 |
| with_pair_refinement/protein | +7.137 | [4.517841500779424, 10.816638450420609] | 300 | 122 | 201 |
| with_pair_refinement/rna | +1.127 | [0.3721579490834242, 2.2115670776431116] | 27 | 12 | 201 |
| without_pair_refinement/protein | +7.126 | [4.480652812679774, 10.78433687839797] | 300 | 123 | 201 |
| without_pair_refinement/rna | +1.139 | [0.39191661015751056, 2.2091346237094216] | 25 | 9 | 201 |

## Alternating hybrid baselines

| Condition | Gain (pp) | 95% CI | Repairs | Regressions | Complexes |
|---|---:|---|---:|---:|---:|
| alternating_same_data/protein | +3.350 | [-2.01516064941308, 9.426370449226418] | 431 | 359 | 201 |
| alternating_same_data/rna | -13.333 | [-23.67064269788921, -2.298849668914579] | 168 | 390 | 201 |
| ligandmpnn_retrained/protein | +3.350 | [-2.01516064941308, 9.426370449226418] | 431 | 359 | 201 |
| na_mpnn_retrained/protein | -1.015 | [-4.153017992294022, 3.1454252601031287] | 353 | 349 | 201 |
| na_mpnn_retrained/rna | -12.881 | [-23.030429273395914, -1.7880460886927023] | 170 | 386 | 201 |
| prmpnn/protein | +6.242 | [3.844229517504573, 9.604436638650899] | 281 | 122 | 201 |
| prmpnn/rna | +1.372 | [0.18978331259349213, 3.1927999184361524] | 40 | 20 | 201 |

## Biophysical anatomy

Evaluated 203 complexes.
- base_readout_4A: mean gain +1.557 pp across 195 complexes.
- stem: mean gain +0.000 pp across 116 complexes.
- unpaired: mean gain +0.266 pp across 144 complexes.
- native: 173 interface D/E residues; 84 compatible RNA pairs.
- prior: 459 interface D/E residues; 74 compatible RNA pairs.
- PRMPNN: 100 interface D/E residues; 74 compatible RNA pairs.

## Noise robustness and temperature Pareto

- Noise 0.0 A, protein: mean gain +7.126 pp, n=201.
- Noise 0.0 A, rna: mean gain +1.139 pp, n=201.
- Noise 0.15 A, protein: mean gain +5.979 pp, n=201.
- Noise 0.15 A, rna: mean gain +0.320 pp, n=201.
- Noise 0.35 A, protein: mean gain +3.154 pp, n=201.
- Noise 0.35 A, rna: mean gain +0.775 pp, n=201.
- Noise 0.6 A, protein: mean gain +3.108 pp, n=201.
- Noise 0.6 A, rna: mean gain +0.399 pp, n=201.

Pareto frontier (recovery and diversity are fractions):
```json
{
  "protein": [
    {
      "temperature": 0.15,
      "complexes": 201,
      "recovery": 0.3901538232350676,
      "diversity": 0.16897156905339625
    },
    {
      "temperature": 0.45,
      "complexes": 201,
      "recovery": 0.36556381507503305,
      "diversity": 0.4415264522956428
    },
    {
      "temperature": 0.8,
      "complexes": 201,
      "recovery": 0.3130686165097712,
      "diversity": 0.6371992699320044
    },
    {
      "temperature": 1.2,
      "complexes": 201,
      "recovery": 0.255653297917834,
      "diversity": 0.7706775464377
    }
  ],
  "rna": [
    {
      "temperature": 0.15,
      "complexes": 201,
      "recovery": 0.6614669461859696,
      "diversity": 0.10328836531484899
    },
    {
      "temperature": 0.45,
      "complexes": 201,
      "recovery": 0.6467621158345125,
      "diversity": 0.23782971272767084
    },
    {
      "temperature": 0.8,
      "complexes": 201,
      "recovery": 0.6187195481815889,
      "diversity": 0.34276252236235794
    },
    {
      "temperature": 1.2,
      "complexes": 201,
      "recovery": 0.5639984359343847,
      "diversity": 0.4652795463886922
    }
  ]
}
```

## Decoy specificity

Eligible complexes: 201.
- Native likelihood exceeds charge_reverse in 108 complexes.
- Native likelihood exceeds composition_shuffle in 105 complexes.
- Native likelihood exceeds partner_blind in 108 complexes.

## Sequence repair cases

Four highest and four lowest net repair counts

- 9YYH-ASSEMBLY1: net repairs {'protein': 7, 'rna': 0}; complete site changes are in `results/experiments/case_studies.json`.
- 8EXA-ASSEMBLY1: net repairs {'protein': 6, 'rna': 0}; complete site changes are in `results/experiments/case_studies.json`.
- 6QIC-ASSEMBLY1: net repairs {'protein': 5, 'rna': 0}; complete site changes are in `results/experiments/case_studies.json`.
- 9K6S-ASSEMBLY1: net repairs {'protein': 6, 'rna': -1}; complete site changes are in `results/experiments/case_studies.json`.
- 9NYB-ASSEMBLY1: net repairs {'protein': -4, 'rna': 0}; complete site changes are in `results/experiments/case_studies.json`.
- 36UK-ASSEMBLY1: net repairs {'protein': -3, 'rna': 0}; complete site changes are in `results/experiments/case_studies.json`.
- 9OWX-ASSEMBLY1: net repairs {'protein': -2, 'rna': 0}; complete site changes are in `results/experiments/case_studies.json`.
- 6LSE-ASSEMBLY1: net repairs {'protein': -2, 'rna': 0}; complete site changes are in `results/experiments/case_studies.json`.

## Precision, storage and execution

All new-model evaluations use float16-stored frozen h/e contexts restored to float32. This numerical precision change is disclosed; historical predictions are not assumed bitwise equal.
The existing Train/Val context cache was compacted from 64.78 GiB to 33.17 GiB, releasing 31.61 GiB. Train-1641 basic contexts require 32.41 GiB; the training memory budget is 35 GiB.
The first M1 epoch includes checkpoint-resume maintenance; its logged final segment alone is not the complete epoch duration. The workflow reloads once after M2 to enable shared M3 refinement evaluation, so M3 initially rebuilds its RAM cache. M3 refinement on/off share one causal rollout with separate scoring. Later epoch timings below are measured training wall time and exclude validation.

- candidate_orthogonal, epoch 1: 731.29 s; cached contexts 1241, cached GiB 25.42; cumulative cache misses 1241.
- candidate_orthogonal, epoch 2: 758.80 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_orthogonal, epoch 3: 679.01 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_orthogonal, epoch 4: 660.41 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_orthogonal, epoch 5: 681.44 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_orthogonal, epoch 6: 680.96 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_shared, epoch 1: 681.53 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_shared, epoch 2: 700.68 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_shared, epoch 3: 692.52 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_shared, epoch 4: 663.81 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_shared, epoch 5: 689.79 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_shared, epoch 6: 679.52 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_iterative, epoch 1: 1924.37 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_iterative, epoch 2: 1686.75 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_iterative, epoch 3: 1644.22 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_iterative, epoch 4: 1615.71 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_iterative, epoch 5: 1649.47 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
- candidate_iterative, epoch 6: 1650.66 s; cached contexts 1641, cached GiB 33.96; cumulative cache misses 1641.
