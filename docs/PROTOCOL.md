# Benchmark & Fairness Protocol

1. **Cluster-Disjoint Splits**: Protein–RNA complexes are partitioned by connected sequence and structural similarity clusters (`data/splits/component_manifest.csv`) into `Train-1641`, `Val-205` (`62` clusters), and `Test-205` (`73` clusters), with zero cluster overlap across splits.
2. **Bare-Backbone Input**:
   - Models observe only protein main-chain $\{\mathrm{N}, \mathrm{C}_\alpha, \mathrm{C}, \mathrm{O}\}$ (plus analytically derived $\mathrm{C}_\beta^*$) and the `12` ribose–phosphate heavy atoms of RNA.
   - Side-chain and nucleobase coordinates are never exposed (`tests/test_backbone_and_iteration.py` verifies exact output invariance when hidden coordinates and target identities are perturbed).
   - Conformer templates and RMS scales are fitted strictly on `Train-1641` cluster representatives.
3. **12 Evaluation Conditions**:
   - **Interface redesign (`interface_region`, 3 seeds)**: `protein_only`, `rna_only`, `joint (joint_random)`, `joint (alternating)`, `joint (rna_first)`.
   - **Whole-complex design (`global`, 1 seed)**: `protein_only`, `rna_only`, `joint (joint_random)`.
   - Every condition is paired directly against frozen `ProteinMPNN` + `RNA-MPNN` under identical masks, decoding orders, and seeds.
4. **Statistical Reporting**:
   - Primary metric: macro-averaged recovery gain ($\Delta\text{pp}$) at $5\,\text{\AA}$ cross-chain heavy-atom interface positions (`interface_5A`), alongside $4\,\text{\AA}$ direct nucleobase–protein contacts (`base_readout_4A`) and whole-chain positions (`global`).
   - Confidence intervals use `2,000`-resample bootstrap over the `73` structural clusters, paired with site repair/regression counts and McNemar $p$-values.
5. **Locked Single-Shot Test Evaluation**: Hyperparameters and validation checkpoints were sealed on `Val-205` (`weights/prmpnn/validation_seal.json`) prior to evaluating `Test-205`.
