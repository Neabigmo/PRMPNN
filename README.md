# PRMPNN

**PRMPNN** designs protein–RNA complex sequences directly from bare backbone coordinates—protein `N, CA, C, O` (plus analytically derived `CB*`) and the `12` sugar–phosphate heavy atoms of RNA, with no side-chain or nucleobase coordinates exposed.

Rather than training millions of parameters from scratch on scarce protein–RNA structures, PRMPNN keeps pretrained **ProteinMPNN** and **RNA-MPNN** completely frozen and couples them through two symmetric **31,812-parameter** physical interaction layers (`15,906` per polymer) with two rounds of soft probability exchange prior to sequence commitment.

- **Architecture & Equations**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Benchmark Protocol**: [docs/PROTOCOL.md](docs/PROTOCOL.md)
- **Evaluation Summary**: [results/benchmark/FINAL_REPORT.md](results/benchmark/FINAL_REPORT.md)

---

## Core Design & Key Results

1. **Three Cross-Disciplinary Ideas in 31,812 Parameters**:
   - **Rotamer & Base Trial Packing**: Places standard side-chain rotamers ($20 \times 8$) and nucleobase templates ($4 \times 3$) into local backbone frames, screening steric clashes ($<2.35\,\text{\AA}$) and scoring electrostatics, directional/bidentate hydrogen bonds, and $\pi$/cation–$\pi$ stacking.
   - **Value–Advantage (Dueling) Split**: A single shared MLP encodes each candidate into $\mathbf{u}_{i,c} \in \mathbb{R}^{32}$ and splits into an **average site shift** ($\Delta\mathbf{h}_i \in \mathbb{R}^{128}$, informing the frozen GNN of the binding cleft) and a **zero-mean candidate score** ($\Delta\boldsymbol{\ell}_{i,c}$, ranking competing residues at the same site).
   - **Mean-Field Soft Cloud Exchange**: Two synchronous rounds of damped probability updates align protein and RNA conformational clouds before locking in discrete sequence letters, eliminating decoding-order bias.

2. **Headline Performance on Held-Out `Test-205` (`73` Structural Clusters)**:
   - **11 of 12 conditions statistically significant** (all 12 positive): **`+6.21` to `+6.33 pp`** on protein $5\,\text{\AA}$ interfaces (`2.29:1` repairs/regressions; cutting spurious `Asp/Glu` groove predictions from `18.7%` to `4.1%`) and **`+1.24` to `+1.50 pp`** across RNA interfaces (**`+2.06` to `+2.19 pp`** at $4\,\text{\AA}$ direct base-contact hotspots while preserving `100%` of canonical duplex base pairing).
   - **High Sample Efficiency**: Under identical training hyperparameters, just **10% of the training set (`174` complexes)** (`+4.84 pp` protein, $p=1.8\times 10^{-12}$) already outperforms full-data scratch-trained `LigandMPNN` (`2.62M` params, `+3.03 pp`) and `NA-MPNN` (`2.29M` params, `-0.79 pp` protein / `-10.76 pp` RNA), saturating protein gains by `25%` data (`410` complexes, `+7.34 pp`) while RNA interface recovery climbs monotonically from `+0.46` to `+1.49 pp` across `10%`–`100%` data.
   - **AlphaFold 3 Co-Folding Consistency**: On de novo whole-complex design across `20` independent test clusters, PRMPNN reduces binding-pocket `iRMSD` by **`3.8 Å`** relative to frozen priors (`16/20` clusters improved; whole-complex `scRMSD = 14.7 Å`, matching the native crystal sequence's single-sequence ceiling) and increases complex `ipTM` by **`+0.13`** over same-data `NA-MPNN` (`2.5×` higher high-confidence co-folding rate).

---

## Repository Layout

| Directory | Contents |
|---|---|
| `prmpnn/` | Local $SO(3)$ frames, conformer library, 24-channel physical field, Dueling adapters, and two-level iterative decoding |
| `data_pipeline/` | Bare-backbone extraction, cluster-disjoint split manifests, task/order builders, and zero-leakage checks |
| `training/` | Encoded prior context cache, aligned multi-round + causal-prefix loss, and validation selection |
| `evaluation/` | 12-condition benchmark harness, external baseline runners, AlphaFold 3 co-folding evaluator, and report generator |
| `experiments/` | Pathway ablations, sample-efficiency & partner-blind controls, iterative belief dynamics, spatial/channel attribution, noise/Pareto/specificity, and 3D case studies |
| `visualization/` | Publication figure scripts (`Figures 1–6`) and PyMOL ray-tracing workflow |
| `weights/prmpnn/` | Trained adapter checkpoint (`prmpnn.pt`, `165 KB`), training-derived `conformers.pt` (`28 KB`), and metadata |
| `data/splits/` | `Train-1641` / `Val-205` / `Test-205` manifests, cluster assignments, and $5\,\text{\AA}$ / $4\,\text{\AA}$ interface masks |
| `figures/` | Vector PDFs, 300-DPI PNGs, and PyMOL ray-traced molecular renders |
| `tests/` | Automated unit tests for zero hidden-atom leakage, $SE(3)$ invariance, and causal prefix equivalence |

---

## Quick Start

```bash
python -m pip install -e '.[test]'
python -m pytest tests/ -q
```

### Train & Evaluate
```bash
# Train PRMPNN on Train-1641
python -m training.train \
  --epochs 6 --rounds 2 --site-steps 2 \
  --validation-dir results/benchmark/validation \
  --output weights/prmpnn/prmpnn.pt

# Evaluate 12-condition benchmark on Test-205
python -m evaluation.evaluate_prmpnn \
  --split test --unlock-test-final \
  --checkpoint weights/prmpnn/prmpnn.pt \
  --output results/benchmark/test.json

# Rebuild all publication figures
python -m visualization.build_all_figures
```

---

## License

Original PRMPNN code and adapter weights are released under the [MIT License](LICENSE). Pretrained single-polymer priors and external comparison baselines retain their respective upstream licenses.
