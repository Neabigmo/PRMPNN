# PRMPNN: Bilateral Protein–RNA Inverse Folding via Unified Reciprocal Candidate Fields

**PRMPNN** designs protein–RNA complex sequences strictly from **identity-neutral backbone coordinates** (protein `N, CA, C, O` + analytically reconstructed `CB*`; RNA `12` sugar–phosphate heavy atoms — zero observed side-chain or nucleobase coordinates). Rather than discarding mature single-polymer priors and retraining millions of graph parameters on scarce complex structures, PRMPNN keeps **ProteinMPNN** and **RNA-MPNN** completely frozen and couples them through two symmetric, zero-initialized **Unified Conformer-Physics Dueling Adapters** (**31,812** trainable parameters total: `15,906` protein + `15,906` RNA) with **two-level reciprocal belief iteration**.

- **Mathematical Architecture**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Zero-Leakage & Cluster-Split Protocol**: [docs/PROTOCOL.md](docs/PROTOCOL.md)
- **Complete Benchmark & Mechanistic Report**: [results/benchmark/FINAL_REPORT.md](results/benchmark/FINAL_REPORT.md)

---

## Key Capabilities & Scientific Highlights

1. **Unified Conformer-Physics Representation with Dueling Readouts (`31,812` parameters)**:
   - A single shared trunk encodes collision-screened 3D rotamer/base conformer physics (`24` interaction channels against partner neutral backbones and belief-weighted 3D conformer clouds) alongside sequence-free pocket geometry (`31` dimensions).
   - **Dueling decomposition** projects the site expectation into bounded node-state shifts $\Delta\mathbf{h}_i \in \mathbb{R}^{128}$ (propagating groove awareness across intra-chain GNN layers) and zero-mean candidate contrasts into bounded logit updates $\Delta\boldsymbol{\ell}_{i,c}$ (resolving local steric, electrostatic, H-bonding, and stacking competition).
2. **Two-Level Reciprocal Belief Iteration**:
   - **Stage I — Global Damped Soft Mean-Field (`rounds = 2`)**: Both polymers synchronously exchange soft probability clouds prior to discrete token commitment, eliminating cross-chain decoding-order bias (`rna_first`, `alternating`, and `joint_random` converge to consistent gains).
   - **Stage II — Rank-Causal Decoding with Local Self-Consistency (`site_steps = 2`)**: Exact causal prefix evaluation with two damped fixed-point steps at each active interface site.
3. **Comprehensive Validation on Locked `Test-205` (`73` Independent Structural Clusters)**:
   - **12 / 12** task conditions positive and **11 / 12** statistically significant (`95%` cluster-bootstrap CI excluding zero): **`+6.21` to `+6.33 pp`** on protein interface tasks (`2.29:1` repair-to-regression ratio; eliminating `78%` of frozen-prior acidic `D/E` groove hallucinations) and **`+1.24` to `+1.50 pp`** across RNA interface tasks (**`+2.06` to `+2.19 pp`** at $4\,\text{\AA}$ direct base-readout hotspots while preserving canonical stem pairing).
   - Outperforms million-parameter models retrained from scratch on the identical `Train-1641` split (`NA-MPNN` 2.29M and `LigandMPNN` 2.62M) on both polymers, retains strong gains down to `10–25%` training data, and improves **AlphaFold 3** single-sequence co-folding interface confidence (`ipTM`, `iPAE`, and pocket `scRMSD`).

---

## Repository Structure

| Directory | Responsibility |
|---|---|
| `prmpnn/` | Rigid local frames, conformer library, 24-ch reciprocal physics, Dueling adapters, two-level iterative inference |
| `data_pipeline/` | Identity-neutral backbone extraction, cluster-disjoint split manifests, task/order generators, leakage audits |
| `training/` | Compact `float16` prior context cache, aligned unrolled prefix + multi-round loss, per-branch validation selection |
| `evaluation/` | 12-condition `Val-205` / `Test-205` benchmark harness, external baseline evaluators, AlphaFold 3 co-folding evaluator, report builder |
| `experiments/` | Architectural/Dueling ablations, data-efficiency & partner-blind controls, iterative dynamics, spatial/channel attribution, noise/Pareto/specificity, 3D case extraction |
| `visualization/` | Publication-grade vector figure suite (`figures/fig1_*.pdf` – `figures/fig6_*.pdf`) |
| `weights/prmpnn/` | Sealed final adapter checkpoint (`prmpnn_final.pt`, `165 KB`), training-only `conformers.pt` (`28 KB`), selection & provenance metadata |
| `data/splits/` | `Train-1641` / `Val-205` / `Test-205` manifests, homology component map, audited $5\,\text{\AA}$ / $4\,\text{\AA}$ scoring masks |
| `tests/` | Automated invariance, zero-leakage, causal-prefix equivalence, and memory-compaction test suite |

---

## Installation & Quick Start

```bash
python -m pip install -e '.[test]'
```

Required external assets (excluded from lightweight git tracking via `.gitignore`):
- Preprocessed complex backbones under `data/complexes/{train,val,test}/<complex_id>.pt`.
- Frozen upstream prior weights under `weights/priors/` (`ProteinMPNN` and `RNA-MPNN`).
- Optional baseline sources/weights under `baselines/third_party/` and `weights/baselines/`.

### 1. Run Automated Verification Suite
```bash
python -m pytest tests/ -q
```

### 2. Train PRMPNN from Scratch on `Train-1641`
```bash
python -m training.train \
  --epochs 6 \
  --rounds 2 \
  --site-steps 2 \
  --validation-dir results/benchmark/validation \
  --output weights/prmpnn/prmpnn_final.pt
```

### 3. Reproduce Locked `Test-205` Benchmark & Mechanistic Suite
```bash
# Primary 12-condition Test-205 benchmark
python -m evaluation.evaluate_prmpnn \
  --split test --unlock-test-final \
  --checkpoint weights/prmpnn/prmpnn_final.pt \
  --output results/benchmark/test.json

# Mechanistic, ablation, data-efficiency, and robustness experiments
for exp in ablation_study iteration_dynamics biophysics_localization robustness_pareto_decoys data_efficiency case_studies; do
  python -m "experiments.${exp}" \
    --checkpoint weights/prmpnn/prmpnn_final.pt \
    --output "results/experiments/${exp}.json"
done

# Render all publication figures (PDF + 300-DPI PNG)
python -m visualization.build_all_figures
```

---

## License

Original PRMPNN code and adapter weights are released under the [MIT License](LICENSE). Upstream frozen priors and third-party comparison baselines retain their respective original licenses.
