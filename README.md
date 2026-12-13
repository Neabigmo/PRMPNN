# PRMPNN

PRMPNN designs protein-RNA complex sequences from identity-neutral backbone coordinates. Frozen ProteinMPNN and RNA-MPNN priors are corrected by two small trainable physical adapters. Model inputs exclude observed protein sidechains and RNA base atoms.

[Architecture](docs/ARCHITECTURE.md) | [Evaluation protocol](docs/PROTOCOL.md) | [Final results](results/benchmark/FINAL_REPORT.md)

## Repository layout

| Directory | Contents |
|---|---|
| `prmpnn/` | Conformer geometry, physical features, adapters and causal decoding |
| `data_pipeline/` | Backbone extraction, split manifests and design tasks |
| `training/` | Six-epoch training, compact contexts and full validation selection |
| `evaluation/` | Twelve-condition benchmark, external baselines and reporting |
| `experiments/` | Ablation, biophysics, robustness/Pareto, decoys, hybrid decoding and repair cases |
| `weights/prmpnn/` | Final adapter checkpoint, training-only conformers and selection metadata |
| `data/splits/` | Train/Val/Test manifests and scoring-only masks |
| `configs/default.json` | Reference settings used by the command-line defaults |

## Install and required assets

Use Python 3.10+ and a compatible PyTorch/CUDA installation.

```bash
python -m pip install -e '.[test]'
```

The lightweight repository excludes structural datasets, frozen prior weights, external model weights and encoded training caches. Supply the following assets to reproduce training and evaluation:

- `data/complexes/{train,val,test}/<complex_id>.pt`, in the schema read by `data_pipeline/structures.py`.
- `weights/priors/`, including ProteinMPNN, RNA-MPNN and their loading code/configuration. The expected paths are declared in `pri/priors.py`.
- For external comparisons, `baselines/third_party/{NA-MPNN,LigandMPNN}/` and `weights/baselines/{na_mpnn,na_mpnn_official,ligandmpnn,ligandmpnn_official}.pt`.

Frozen models and third-party sources retain their upstream licenses. The MIT license applies to PRMPNN's original code.

## Training and model selection

```bash
python -m training.run_selection
```

This trains M1 (separate heads), M2 (shared Dueling representation), and M3 (shared representation with two global and two local refinement steps), each for six epochs on Train-1641. Epochs 2/4/6, branch assemblies, and M3 pair refinement settings are compared on all Val-205 complexes. No twenty-example pilot is used for selection. Contexts and frozen validation predictions are reused between candidates.

Protein and RNA use separate optimizer groups. The initial Train-1641 float16 context payload is approximately 32.41 GiB; the training cache has a 35 GiB total budget. The demonstrated container limit is 45 GiB. Actual timing and memory usage are recorded in candidate training logs; a three-minute epoch is not assumed.

For a single candidate:

```bash
python -m training.train --mode M1 --epochs 6 --validation-count 0 \
  --validation-dir results/benchmark/validation/candidate_orthogonal/epochs \
  --output weights/prmpnn/candidate_orthogonal.pt
```

`--validation-count 0` means the complete validation split. Intermediate candidate checkpoints are internal comparison artifacts, excluded from the release.

## Formal evaluation

The final checkpoint is `weights/prmpnn/prmpnn_final.pt`. Its existing selection record must match before Test-205 can be read.

```bash
python -m evaluation.evaluate_prmpnn --split test --unlock-test-final \
  --checkpoint weights/prmpnn/prmpnn_final.pt \
  --output results/benchmark/test.json
```

The cloud workflow's `run_validation.sh` runs selection followed by `run_formal.sh`; the latter seals the validation-selected checkpoint, runs the formal benchmark, aligns/recomputes four external baselines, executes all six experiments, runs tests and builds a lightweight delivery. These scripts resume completed outputs. They must not be used to tune a model against Test results.

## Tests and numerical precision

```bash
python -m pytest tests/ -q
```

The tests require the frozen priors and a designated training structure. They cover hidden-identity exclusion, SE(3) invariance, exact causal query decoding, gradients into trainable corrections, frozen prior weights, compact context storage, lazy conformer geometry and validation release behavior.

Frozen contexts are stored in float16 and converted back to float32 before computation. The same conversion is used in training, validation, Test and supplemental experiments. This reduces storage but is not a claim of bitwise equivalence to unquantized contexts.

## Results and interpretation

The final report contains all Val-205 candidate comparisons, Test-205 gains with cluster confidence intervals, repairs/regressions, external comparisons and six experiments. Validation target attainment is reported explicitly. A model is not described as surpassing a reference when the measured results do not support that claim.
