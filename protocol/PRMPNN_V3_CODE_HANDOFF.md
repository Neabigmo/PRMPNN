# PRMPNN-v3 code handoff

This handoff covers code only. No PRMPNN-v3 training, validation, Test access,
or GPU experiment was run while producing it.

## Implemented data flow

- Frozen protein/RNA priors remain separate and become explicit `SideState`
  values: structure state, causal decoder state, logits, uncertainty, tokens,
  fixed mask, and one global decode rank.
- `ExplicitPairFactor` predicts unscaled `J_raw[e,20,4]`. Contact confidence
  and degree normalization affect only `J_aggregate`; supervision is wired to
  `J_raw` with `pair_loss_mode: v3_raw_conditioned`.
- Candidate amino-acid/base chemistry is fixed and identity-independent.
- `InterfaceConstraintMemory` carries selected interface tokens and pair
  compatibility into shell completion while preserving prior identity at zero
  initialization.
- Interface generation performs joint beam search over both vocabularies,
  freezes the selected block, and then completes graph-distance shells.
- Formal v3 generation uses predicted interface priority. Native interface
  masks remain training/evaluation labels and do not choose formal inference
  order.
- Protein-first, RNA-first, joint-random and alternating policies remain.

## Main files

- `prmpnn_benchmark/v3.py`: state contract, pair factor, memory, shells, search.
- `prmpnn_benchmark/v3_inference.py`: interface-first free-running generation.
- `prmpnn_benchmark/v3_losses.py`: raw/weighted/count loss accounting.
- `prmpnn_benchmark/chemistry.py`: separate 20-AA and 4-base descriptors.
- `prmpnn_benchmark/v3_audit.py`: candidate graph coverage.
- `configs/benchmark_v3_interface_first.yaml`: runnable v3 configuration.
- `scripts/train_prmpnn.py`, `scripts/evaluate_prmpnn.py`: v3 registration.

## Commands for the execution model

```bash
python -m pytest tests -q

python scripts/train_prmpnn.py \
  --config configs/benchmark_v3_interface_first.yaml \
  --model-type pairwise_v3 \
  --manifest-dir baselines/common --audit-dir artifacts/audit \
  --output runs/prmpnn_v3/smoke \
  --steps 2 --val-interval 2 --val-count 2 --device cuda:0
```

The two-step command is an integration smoke, not a scientific result. After
it passes, choose the budget from Val convergence and use early stopping. Do
not open Test. Evaluate a selected checkpoint with:

```bash
python scripts/evaluate_prmpnn.py \
  --config configs/benchmark_v3_interface_first.yaml \
  --manifest-dir baselines/common --split val \
  --checkpoint runs/prmpnn_v3/main/best.pt \
  --mlp-checkpoint runs/prmpnn/mlp_fast_seed20261115_retry2/best.pt \
  --output runs/prmpnn_v3/main/val.json \
  --generation-output runs/prmpnn_v3/main/val_sequences.jsonl \
  --device cuda:0
```

## Required experiment matrix

Use the fixed Val plan for frozen priors, Direct Dual Prior, MLP, v2 pair
adapter, v3, LigandMPNN (protein/fixed-RNA scope), and NA-MPNN. Required v3
ablations are no-edge, shuffled-edge, no-pair-factor, no-partner-prior,
geometry-only, known-partner, no-interface-memory, oracle-interface-order
(upper bound only), and predicted-interface-order. Report recovery/PPL and
calibration by side and Interface/Shell1/2/3/Distal, pair ranking, graph
coverage, and interface-to-distal influence. Never relabel a smoke,
teacher-forced argmax accuracy, or constructed decoy as a formal result.

## Verification in this handoff

- Full local suite: 73 passed, 2 skipped.
- Python compilation passed for modified train/evaluation entry points.
- No training checkpoint or metric result was created.

