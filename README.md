# PRMPNN

**PRMPNN** designs protein–RNA complex sequences directly from bare backbone coordinates—protein `N, CA, C, O` (plus analytically derived `CB*`) and the `12` sugar–phosphate heavy atoms of RNA, with no side-chain or nucleobase coordinates exposed.

Rather than training millions of parameters from scratch on scarce protein–RNA structures, PRMPNN keeps pretrained **ProteinMPNN** and **RNA-MPNN** completely frozen and couples them through an asymmetric **143,432-parameter** physical interaction layer—a `127,526`-parameter protein adapter with cross-chain $SE(3)$ pose attention and a compact `15,906`-parameter RNA physical core—with two rounds of soft probability exchange prior to sequence commitment.

- **Architecture & Equations**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Benchmark Protocol**: [docs/PROTOCOL.md](docs/PROTOCOL.md)
- **Evaluation Summary**: [results/benchmark/FINAL_REPORT.md](results/benchmark/FINAL_REPORT.md)

---

## Core Design & Key Results

1. **Four Cross-Disciplinary Ideas in 143,432 Asymmetric Parameters**:
   - **Rotamer & Base Trial Packing**: Places standard side-chain rotamers ($20 \times 8$) and nucleobase templates ($4 \times 3$) into local backbone frames, softly scoring the $2.12$--$2.35\,\text{\AA}$ induced-fit steric margin and measuring electrostatics, directional/bidentate hydrogen bonds, and $\pi$/cation–$\pi$ stacking.
   - **Cross-Chain $SE(3)$ Pose Attention**: Each protein interface site attends over its 12 nearest RNA backbone groups through keys built from frozen partner embeddings, real-time soft sequence clouds, and exact relative-pose features (frame cosines and $\mathbf{R}_i^{\top}\mathbf{R}_k$), capturing multi-body geometric recognition motifs.
   - **Value–Advantage (Dueling) Split**: Shared trunks encode each candidate into $\mathbf{u}_{i,c}$ ($\mathbb{R}^{64}$ with across-candidate competition on protein; $\mathbb{R}^{32}$ on RNA) and split into an **average site shift** ($\Delta\mathbf{h}_i \in \mathbb{R}^{128}$, informing the frozen GNN of the binding cleft) and a **zero-mean candidate score** ($\Delta\boldsymbol{\ell}_{i,c}$, ranking competing residues at the same site).
   - **Mean-Field Soft Cloud Exchange**: Two synchronous rounds of damped probability updates align protein and RNA conformational clouds before locking in discrete sequence letters, eliminating decoding-order bias.

2. **Headline Performance on Held-Out `Test-205` (`73` Structural Clusters)**:
   - **11 of 12 conditions statistically significant** (all 12 positive): **`+7.94` to `+8.07 pp`** on protein $5\,\text{\AA}$ interfaces (`2.53:1` repairs/regressions; cutting spurious `Asp/Glu` groove predictions from `18.7%` to `5.0%`, vs `7.0%` native) and **`+1.24` to `+1.55 pp`** across RNA interfaces (**`+1.89` to `+2.14 pp`** at $4\,\text{\AA}$ direct base-contact hotspots while preserving `100%` of canonical duplex base pairing).
   - **High Sample Efficiency**: Under identical training hyperparameters, the compact symmetric variant trained on just **10% of the training set (`174` complexes)** (`+4.84 pp` protein, $p=1.8\times 10^{-12}$) already outperforms full-data scratch-trained `LigandMPNN` (`2.62M` params, `+3.03 pp`) and `NA-MPNN` (`2.29M` params, `-0.79 pp` protein / `-10.76 pp` RNA), saturating protein gains by `25%` data (`410` complexes, `+7.34 pp`) while RNA interface recovery climbs monotonically from `+0.46` to `+1.49 pp` across `10%`–`100%` data.
   - **AlphaFold 3 Co-Folding Consistency**: On de novo whole-complex design across `20` independent test clusters, PRMPNN reduces binding-pocket `iRMSD` by **`4.3 Å`** relative to frozen priors (`17/20` clusters improved; `14.1 Å` vs the native crystal sequence's own `12.6 Å`) and increases complex `ipTM` by **`+0.15`** over same-data `NA-MPNN` (95% CI `[+0.05, +0.25]`; `3.5×` higher high-confidence co-folding rate, `35%` vs `10%`).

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
| `weights/prmpnn/` | Trained adapter checkpoint (`prmpnn.pt`), training-derived `conformers.pt` (`28 KB`), and metadata |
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
