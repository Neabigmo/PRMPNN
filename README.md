# PRMPNN: Bilateral Protein–RNA Inverse-Folding Adapter on Frozen MPNN Priors

PRMPNN is a small (~21,938 trainable parameters) bilateral adapter that injects
cross-molecular interface information into **frozen** ProteinMPNN and RNA-MPNN
inverse-folding priors. Instead of retraining a large end-to-end model, PRMPNN
learns residual corrections on top of the two frozen priors using explicit
interface geometry and candidate-level physical features, under strict
identity-neutral backbone inputs and causal (autoregressive) decoding.

**核心思想**：不重训大模型，而是在冻结的 ProteinMPNN / RNA-MPNN 双先验之上，
用约 2.2 万个可训练参数的物理适配层"四两拨千斤"地填补单侧模型缺失的跨分子界面信息。

---

## Headline results (Test-205, single frozen evaluation, 73 independent clusters)

Evaluation is free-running autoregressive sequence recovery on 205 held-out
protein–RNA complexes, reported as macro-averaged absolute recovery and
paired delta (percentage points, pp) vs. the frozen dual priors with
cluster-level bootstrap 95% CIs. Test was accessed exactly once, after
pre-registration (`docs/FINAL_TEST_PREREGISTER_20261202.md`) and
validation-only champion selection (`results/final_test/champion_decision.json`).

### Strict identity-neutral backbone inputs (primary, exactly matched to the priors' inputs)

| condition | protein Δ (pp) [95% CI] | rna Δ (pp) [95% CI] |
|---|---|---|
| interface, joint decoding (joint_random) | **+5.43 [+2.50, +9.03]** | **+1.39 [+0.51, +2.84]** |
| interface, joint decoding (alternating)  | **+5.74 [+2.47, +9.60]** | +0.66 [−0.38, +2.06] |
| interface, joint decoding (rna_first)    | **+5.98 [+2.57, +10.01]** | +0.52 [−0.47, +1.86] |
| interface, single-side design            | **+5.81 [+2.44, +9.63]** | +0.50 [−0.83, +1.99] |
| global, joint decoding                   | **+4.57 [+2.60, +6.64]** | **+0.76 [+0.10, +1.59]** |
| global, single-side design               | **+5.79 [+3.85, +8.09]** | +0.78 [−0.99, +3.18] |

All 12/12 strict-backbone conditions positive; 8/12 statistically significant.
Protein interface recovery rises from a 33.1% frozen-prior baseline to ~38.9%.
In the ≤4 Å direct base-recognition hotspot subset, RNA recovery improves by
**+1.71 pp [+0.53, +3.50]**.

### Same-data-budget external baselines (free-running, identical protocol)

| model | trainable params | protein interface recovery | rna interface recovery |
|---|---|---|---|
| frozen dual priors | 0 | 31.5% | 62.5% |
| NA-MPNN, retrained from scratch on the same 1,641 complexes | ~2.29 M | 32.7% | 55.0% |
| LigandMPNN, retrained from scratch on the same data | ~2.62 M | 36.6% | n/a (protein-only) |
| **PRMPNN (this work)** | **~22 k** | **38.8%** | **67.6%** |
| NA-MPNN official pretrained (PDB-scale corpus; overlap uncontrolled — reference only) | — | 56.5% | 63.5% |
| LigandMPNN official pretrained (reference only) | — | 50.1% | n/a |

Under an identical small-data budget, the small adapter on frozen priors
outperforms from-scratch retrained baselines by a wide margin on both sides,
and even exceeds the PDB-scale pretrained NA-MPNN on the RNA side.

Full tables, per-cluster decomposition, RNA-length stratification, ablations,
noise robustness, temperature–diversity Pareto, zero-shot decoy specificity and
3D case studies: `results/final_test/` and `slides/main.pdf` (17-page deck,
Chinese).

## Repository layout

```
prmpnn_benchmark/     core library: frozen-prior wrappers, geometry/physics
                      featurizers, adapter modules (final: deep_phys_v42.py),
                      causal autoregressive generation, losses, metrics
scripts/              training (train_deep_phys_v42.py), evaluation
                      (eval_deep_phys_modes.py), audits, split construction
tests/                unit tests incl. leakage/SE(3)-invariance/zero-init guards
baselines/            NA-MPNN / LigandMPNN same-data retraining pipelines,
                      provenance and mapping audits
priors/               frozen prior weights (ProteinMPNN v_48_020, RNA-MPNN)
                      + vendored licenses
third_party/          vendored NA-MPNN / LigandMPNN inference+training code
data/split/           split manifests: component assignments, cluster tables,
                      FASTA — the exact train/val/test partitioning
checkpoints/          final champion weights (sha256-verified, see below) +
                      training audit JSON
results/final_test/   merged final-test reports, champion decision record,
                      external-baseline and multidimensional-exploration summaries
docs/                 pre-registration documents
slides/               final 17-page presentation deck (XeLaTeX/ctexbeamer source,
                      compiled PDF, figure generator + vector figures)
protocol/ configs/    experiment protocol and configuration files
```

## Installation

```bash
pip install -e .          # requires python >= 3.10, torch, numpy, scipy, pandas, pyyaml
```

## Data availability

`data/split/` contains the complete partitioning metadata (which PDB complexes
belong to train/val/test, cluster assignments). The parsed per-complex structure
payloads (~2.9 GB, derived from public RCSB PDB entries) are not tracked in git;
the raw per-complex evaluation records for every model and every condition are
published as release assets (`final_results_bundle.tar.gz`,
`post_experiments_bundle.tar.gz`) so every number in `results/` can be
recomputed from primary data.

## Reproducibility and provenance

- Champion checkpoint: `checkpoints/deep_phys_v42_full249_train_only_20261202.pt`
  - sha256: `106771d082308283519c1a5f7555d875527ba063705aafa5a54f70aa31bcd9e5`
  - 21,938 trainable parameters (protein branch 12,221 frozen after its own
    train-only selection stage + RNA branch 9,717), zero-init residual outputs
    so the adapter is exactly the frozen prior at initialization.
- Frozen priors are bit-identical throughout: `priors/protein/v_48_020.pt`,
  `priors/rna/best.pt`.
- Model selection used validation only; Test-205 was evaluated exactly once
  under pre-registered rules (`docs/FINAL_TEST_PREREGISTER_20261202.md`).
- Input red lines enforced by unit tests: no designed-side sidechain/base-ring
  atoms ever enter the model; decoding never reads future positions.

## License and citation

Vendored components retain their original licenses (see `priors/prif_pkg/_resources/licenses/`
and the license files inside `third_party/`). If you use PRMPNN in academic
work, please cite this repository and the underlying ProteinMPNN / NA-MPNN /
LigandMPNN publications.
