# D9. 实验登记模板与字段规范

本文件提供空模板和配置示例。所有示例中的路径、hash、样本数均为占位符，必须由实际项目文件填写。

## 1. Baseline registry

每个已完成基线一行。至少包括：

-   `baseline_id`
-   `model_name`
-   `status`
-   `checkpoint_path`
-   `checkpoint_sha256`
-   `config_path`
-   `config_sha256`
-   `code_commit`
-   `train_manifest_hash`
-   `val_manifest_hash`
-   `test_manifest_hash`
-   `preprocess_version`
-   `atom_policy`
-   `task_capabilities`
-   `seed`
-   `best_epoch`
-   `selection_metric`
-   `prediction_path`
-   `test_coverage`
-   `notes`

## 2. Run registry

每个 PRMPNN run 一行：

-   `run_id`
-   `stage`
-   `model_variant`
-   `task_sampling`
-   `mask_sampling`
-   `partner_condition`
-   `decode_policy`
-   `seed`
-   `split_hash`
-   `prior_P_hash`
-   `prior_R_hash`
-   `config_hash`
-   `code_commit`
-   `best_val_score`
-   `test_status`
-   `checkpoint_path`

## 3. Metrics long table

一行代表一个 run × complex × task × side × metric：

-   `run_id`
-   `complex_id`
-   `task_type`
-   `mask_mode`
-   `partner_condition`
-   `decode_policy`
-   `side`
-   `region`（overall/interface/non_interface）
-   `metric`
-   `value`
-   `n_valid_tokens`
-   `seed`
-   `candidate_count`
-   `temperature`

## 4. Prediction record

每个位点至少保存： - `run_id` - `complex_id` - `chain_id` - `side` -
`residue_index_internal` - `residue_number_original` -
`insertion_code` - `native_token`（仅评估文件） - `prior_logits` -
`adapted_logits` - `prior_log_probs` - `adapted_log_probs` -
`sampled_token` - `valid_mask` - `design_mask` - `visible_mask` -
`interface_eval_mask` - `decode_rank` - `partner_visible_count` -
`atom_policy` - `seed` - `candidate_id`

## 5. 任务配置 YAML 示例

``` yaml
task:
  task_type: joint
  mask_mode: global
  partner_condition: partial_partner
  atom_policy: safe_only

  protein:
    design_mask: from_task_manifest
    within_chain_order: random

  rna:
    design_mask: from_task_manifest
    within_chain_order: random

  decode:
    policy: joint_random
    seed: 20261110
    temperature_protein: 0.1
    temperature_rna: 0.1
    candidate_count: 8

model:
  protein_prior_checkpoint: PATH_TO_PROTEINMPNN
  rna_prior_checkpoint: PATH_TO_RNA_ONLY_MPNN
  freeze_protein_prior: true
  freeze_rna_prior: true
  adapter_dim: 128
  adapter_layers: 1
  residual_output_zero_init: true

training:
  task_sampling:
    protein_only: 0.333333
    rna_only: 0.333333
    joint: 0.333334
  complex_sampling:
    natural: 0.70
    hard_interface: 0.30
  optimizer: adamw
  learning_rate: 0.0003
  weight_decay: 0.0001
  gradient_clip_norm: 1.0
  auxiliary_prior_preservation: false
  auxiliary_pair_ranking: false

data:
  split_manifest: PATH_TO_EXISTING_SPLIT_MANIFEST
  split_hash: FILL_REAL_HASH
  do_not_resplit: true
```

温度示例值仅用于展示配置字段，不是推荐的最终温度。应在 validation
上确定并锁定。

## 6. 必需汇总文件

-   `baseline_registry.csv`
-   `run_registry.csv`
-   `split_integrity_audit.csv`
-   `baseline_split_reconciliation.csv`
-   `metrics_long.csv`
-   `summary_by_side.csv`
-   `summary_by_task.csv`
-   `summary_by_interface.csv`
-   `summary_by_decode_policy.csv`
-   `summary_efficiency.csv`
