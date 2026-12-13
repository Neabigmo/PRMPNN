# Data, Fairness & Evaluation Protocol

1. **Cluster-Disjoint Partitioning**: Complexes are partitioned by connected structural/sequence similarity components (`data/splits/component_manifest.csv`) into `Train-1641`, `Val-205`, and `Test-205` (`73` independent clusters). No structural component spans multiple splits.
2. **Strict Identity-Neutral Backbone Input**:
   - Model inputs contain **only** protein main-chain $\{\mathrm{N}, \mathrm{C}_\alpha, \mathrm{C}, \mathrm{O}\}$ (plus analytically derived $\mathrm{C}_\beta^*$) and RNA sugar–phosphate heavy atoms ($12$ atoms).
   - Native side-chain and nucleobase ring coordinates are **never** exposed to model featurization, graph construction, or conformer placement (`tests/test_backbone_and_iteration.py` verifies bit-exact invariance when hidden coordinates and target labels are perturbed).
   - Conformer medoid templates and RMS normalization scales (`feat_scale: [1, 24]`, `geom_scale: [1, 31]`) are fitted exclusively on `Train-1641` representatives.
3. **Benchmark Conditions (`12` Polymer–Task Conditions)**:
   - **Interface design scope (`interface_region`, 3 fixed seeds `20261190..20261192`)**: `protein_only`, `rna_only`, `joint (joint_random)`, `joint (alternating)`, `joint (rna_first)`.
   - **Whole-chain design scope (`global`, seed `20261190`)**: `protein_only`, `rna_only`, `joint (joint_random)`.
   - Every comparison is strictly paired against the frozen single-molecule priors (`ProteinMPNN` + `RNA-MPNN`) evaluated under identical masks, causal decoding ranks, and random seeds.
4. **Endpoints & Statistical Inference**:
   - Primary endpoint: macro-averaged sequence recovery gain ($\Delta\text{pp}$) at $5\,\text{\AA}$ cross-molecular heavy-atom interface positions (`interface_5A`), plus $4\,\text{\AA}$ direct nucleobase–protein contact positions (`base_readout_4A`, used strictly for post-hoc scoring) and whole-task positions (`global`).
   - Uncertainty: $95\%$ confidence intervals via $2,000$-resample bootstrap over the $73$ independent structural clusters, alongside paired repair/regression counts and continuity-corrected McNemar $p$-values.
5. **Single-Shot Test Discipline**: Model hyperparameters and per-branch optimal training epochs (`protein: epoch 4`, `rna: epoch 2`) were selected and sealed exclusively on `Val-205` (`weights/prmpnn/prmpnn_final.selection.json`) prior to unlocking `Test-205`.
