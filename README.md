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

2. **Historical evaluation and current audit**

   The released checkpoint and figures predate the Ser OG correction. The protein branch came from a pose-attention run and the RNA branch from a separate compact model. Current training fits a new candidate. Only global joint design hides both complete sequences.

   All twelve historical 5 Å point estimates were positive. Eleven pointwise intervals excluded zero and eight comparisons passed the subsequent Holm-adjusted cluster sign tests. See [recomputed estimates](results/audit/historical.json), [overlap sensitivity](results/audit/sensitivity.json) and [control audit](results/audit/controls.json). Historical hybrid, data-efficiency and partner-control summaries require matched reruns.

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

## Local prerequisites

Training requires canonical train and validation payloads and frozen priors. External comparators additionally need their repositories and weights. Git excludes these assets. Stage a new candidate separately from published weights.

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
  --output cache/training/prmpnn.pt

# Evaluate 12-condition benchmark on Test-205
python -m evaluation.evaluate_prmpnn \
  --split test --unlock-test-final \
  --checkpoint cache/training/prmpnn.pt \
  --output cache/training/test.json

# Rebuild all publication figures
# Regenerate figures after reconciling results for the same model.
```

---

## License

Original PRMPNN code and adapter weights are released under the [MIT License](LICENSE). Pretrained single-polymer priors and external comparison baselines retain their respective upstream licenses.
