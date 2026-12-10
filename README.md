# PRMPNN

PRMPNN is a bilateral protein–RNA inverse-folding adapter over frozen ProteinMPNN and RNA-MPNN priors. The current `main` snapshot is the **safe_only final** reproduction. It uses identity-neutral backbone geometry and causal free-running decoding.

## Results

The strict Test-205 reproduction covers 205 held-out complexes in 73 split components. All 12 conditions improved over the paired frozen priors, and 8 had a component-bootstrap 95% confidence interval above zero. In joint random interface decoding, the 5 Å recovery gains were +5.427 percentage points for protein and +1.388 for RNA.

- [Test-205 report](results/final_test/FINAL_TEST_REPORT.md) and [machine-readable report](results/final_test/FINAL_TEST_REPORT.json)
- [Merged Test-205 interface records](results/final_test/test205_final_tierA_safe_interface_region_3seed.json) and [global records](results/final_test/test205_final_tierA_safe_global.json)
- [Val-205 merged results](results/val)
- [External baseline results](results/final_test/external_baselines_test205_freerunning.json), [LigandMPNN and NA-MPNN alternating decoding comparison](results/final_test/alternating_external_test205.json), and [exploratory results](results/final_test/multidim_explorations_test205.json)

## Code and runtime

- `prmpnn/model_final.py` defines the final model and generation path. `prmpnn_benchmark/` provides legacy module aliases for saved research assets.
- `training/train_final.py` trains the RNA adapter using the frozen protein branch. The small final and protein-branch checkpoints and training audit are in `checkpoints/`.
- `evaluation/eval_deep_phys_modes.py` runs the main evaluation with `--atom-policy safe_only`. The external comparison uses `evaluation/eval_external_baselines_test205_freerunning.py` and `evaluation/compare_alternating_external.py`. Additional analyses use `evaluation/run_multidim_explorations_test205.py`.
- `data_pipeline/build_final_report.py --safe-only` builds the strict report from merged evaluation results. The checked-in result files retain the original experiment paths as provenance.

Install the Python package with `pip install -e .`. To rerun experiments, supply the original structure payloads, prior runtime assets and baseline weights, and configure the data and prior paths for the host. The archived manifests and configuration retain their AutoDL paths. Training caches, raw per-worker shards, and the two baseline weight files are kept outside this snapshot. The historical GitHub release describes the earlier experiment.
