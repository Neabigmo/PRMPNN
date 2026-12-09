# D7. 实验日志、预测记录、Checkpoint 与复现规范

## 1. 每次运行唯一 run_id

格式：

`YYYYMMDD_PRMPNN_stage_model_task_seed_codehash`

例如格式示意： `20261110_PRMPNN_stageB_adapter_joint_s2023_ab12cd`

同一配置不同 seed 必须是不同 run_id。失败 run
保留并标记，不删除、不覆盖。

## 2. 每个 run 必须登记的元数据

-   `run_id`；
-   git commit / code hash；
-   config hash；
-   dataset version；
-   split manifest hash；
-   preprocess version；
-   train/val/test complex counts（从真实 manifest 读取）；
-   prior checkpoint path/hash；
-   baseline checkpoint hash（若适用）；
-   adapter initialization；
-   random seed；
-   PyTorch/CUDA/Python versions；
-   GPU 型号、显存；
-   batch/token budget；
-   optimizer、LR、scheduler；
-   atom policy；
-   interface graph config；
-   task sampling config；
-   decode policy；
-   start/end time；
-   status / failure reason。

## 3. Step-level 训练日志

每固定 N steps 记录：

-   `loss_total`；
-   `loss_task`；
-   `loss_P`、`loss_R`；
-   `loss_pres_P/R`；
-   `loss_pair`；
-   每个 loss 的 raw 与 weighted value；
-   task type、mask mode、partner condition；
-   Protein/RNA valid/design/interface token counts；
-   P/R gradient norms；
-   P/R correction RMS；
-   learning rate；
-   step time；
-   GPU allocated/reserved memory；
-   NaN/overflow count。

## 4. Epoch-level 与 validation 指标

按 task 与 side 记录：

-   Protein overall/interface/non-interface NLL；
-   RNA overall/interface/non-interface NLL；
-   Protein/RNA recovery；
-   PPL；
-   Brier/ECE；
-   local contiguous/scattered/global；
-   partner condition；
-   decode policy；
-   pair ranking（若可计算）；
-   validation time。

Validation 使用自然 complex 分布，不做 train hard oversampling。mask
benchmark 使用固定 mask manifest。

## 5. Checkpoint 选择

建议预先定义主选择指标：

`Score_val = 0.5 * NLL_P_interface + 0.5 * NLL_R_interface`

仅当对应 side 在该 validation task
有有效设计位点时计算；缺失侧按有效任务重新归一化。若模型训练了多任务，建议先对预先声明的核心任务分别计算，再按
task macro average 汇总。

同时设约束： - Protein/RNA overall NLL 不出现不可接受的恶化； -
关键单侧任务不出现明显灾难性遗忘； - adapter correction 不出现数值爆炸。

选择指标与约束必须在查看 test 前锁定。不要只用 recovery 选 checkpoint。

## 6. Checkpoint 内容

保存： - adapter P/R state dict； - geometry edge projection； -
residual heads； - optimizer/scheduler/scaler state； - epoch/step； -
best validation metrics； - config； - split hash； - prior checkpoint
hashes； - code commit； - Python/NumPy/PyTorch/CUDA RNG states； - task
sampler state； - normalization/feature version。

冻结 prior 可不重复保存权重，但必须记录原始路径、SHA256 和下载来源。

## 7. Prediction-level 输出

推荐 `predictions.parquet` 或分片 CSV/NPZ。每条记录至少包含：

-   complex ID；
-   chain ID；
-   residue index / original residue number / insertion code；
-   side（P/R）；
-   native token（仅评估文件）；
-   prior logits/probabilities；
-   adapted logits/probabilities；
-   sampled token；
-   valid/design/fixed/visible/interface masks；
-   decode rank/order；
-   partner visibility state；
-   atom policy；
-   temperature；
-   seed；
-   candidate index；
-   run ID。

Native token 不应进入部署输出文件；训练/评估产物中需与输入特征分离保存。

## 8. 固定汇总表

-   `summary_overall.csv`
-   `summary_by_side.csv`
-   `summary_by_task.csv`
-   `summary_by_interface.csv`
-   `summary_by_partner_condition.csv`
-   `summary_by_mask_mode.csv`
-   `summary_by_decode_policy.csv`
-   `summary_pair_decoy.csv`
-   `summary_structure_plausibility.csv`
-   `summary_efficiency.csv`
-   `summary_model_coverage.csv`

所有论文图表由这些机器可读表生成，不手工复制数字。

## 9. 训练/测试隔离

-   train：可反复更新模型；
-   validation：选 checkpoint、温度、loss weight、mask 配置；
-   test：模型和配置锁定后运行；
-   test 结果一旦用于调参，该 test 就不再是独立最终测试，应另行标记。

测试期间不实时根据结果改变阈值、候选数、temperature 或解码策略。

## 10. 追踪工具

可选 W&B、MLflow 或
TensorBoard，项目选一个主要平台。无论使用哪一个，本地必须保留
config、CSV/JSONL、checkpoint 和预测文件。在线平台不是唯一数据源。

## 11. 复现验收

-   同 config + seed 能复现主要指标范围；
-   split hash、prior hash、code hash 均可追溯；
-   checkpoint 可 resume；
-   prediction file 可重新计算所有主要指标；
-   baseline 结果可由原始预测重算；
-   失败运行日志保留；
-   论文表格数值可由汇总脚本生成。
