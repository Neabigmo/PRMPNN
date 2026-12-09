# PRMPNN 正式研究与工程实施方案 v1.1

**本版本是 v1.0 的修订版。** 以用户已完成的 2000+ 个复合物
train/val/test 划分，以及已完成的同划分 LigandMPNN、NA-MPNN
重训练版本为当前项目状态。

## 最重要的状态修正

1.  **不重新划分数据。** 现有 train/val/test membership
    是唯一主划分；本方案只做完整性审计、split hash 固定和基线数据对齐。
2.  **不重训已经完成的 LigandMPNN 和 NA-MPNN。**
    它们作为已完成的核心基线。先核对配置、checkpoint、样本覆盖和预测结果；缺少测试预测时只补
    inference，不重跑训练。
3.  **重点转向 PRMPNN 的 prior
    wrapper、因果信息流、无泄漏界面特征、任务/解码统一接口、适配器训练与公平评估。**
4.  **Protein 与 RNA 全程分开。**
    两侧独立先验、投影、消息函数、输出头、损失和指标；只通过明确的
    protein--RNA 跨边交换信息。
5.  **所有性能结论都以实际运行结果为准。** 当前文档不声称 PRMPNN
    已经获得任何性能提升。

## 文件目录

  ------------------------------------------------------------------------------------------------------
  文件                                              内容
  ------------------------------------------------- ----------------------------------------------------
  `00_MAIN_PROTOCOL.md`                             主文档：研究定位、决策、系统总览与执行门

  `01_EXISTING_SPLIT_AUDIT.md`                      已有划分冻结、数据审计、界面标签与训练难例

  `02_PRIOR_WRAPPERS_AND_CAUSAL_FLOW.md`            ProteinMPNN/RNA-MPNN 接口、张量、因果可见性和数据流

  `03_GEOMETRY_FEATURES_AND_LEAKAGE.md`             原子策略、局部坐标系、稀疏跨边、特征构建与防泄漏

  `04_TASKS_LOSSES_AND_OPTIMIZATION.md`             TaskSpec、多任务采样、双侧损失平衡和训练阶段

  `05_DECODING_AND_INFERENCE.md`                    顺序/逆序/随机、Protein-first、RNA-first、交替解码

  `06_BASELINE_FAIRNESS_AND_BENCHMARK.md`           已完成基线接入、公平性分层、指标、困难测试

  `07_LOGGING_CHECKPOINTS_AND_REPRODUCIBILITY.md`   日志字段、预测文件、checkpoint、复现

  `08_IMPLEMENTATION_ROADMAP_AND_QA.md`             工程顺序、验收、风险、停止条件

  `09_EXPERIMENT_TEMPLATES.md`                      配置与 CSV/JSON 记录模板

  `templates/`                                      可复制的 YAML、CSV、JSON 模板
  ------------------------------------------------------------------------------------------------------

## 推荐阅读与执行顺序

1.  先读 `00_MAIN_PROTOCOL.md`，锁定项目决策。
2.  读 D1，**审计但不改动**现有 split。
3.  读 D6，登记已完成的 LigandMPNN、NA-MPNN checkpoint 和训练记录。
4.  完成 D2 prior wrapper parity test。
5.  完成 D3 的 task-aware 几何和防泄漏测试。
6.  按 D4/D5 实现任务训练和解码。
7.  最后用 D6/D7 进行同样本 benchmark 与日志归档。

## 本版尚待用户项目文件填入的信息

本次没有收到实际 `split_manifest`、基线
checkpoint、基线配置或预测文件，因此文档不虚构 split
数量、hash、模型训练轮数、测试指标或 checkpoint
路径。请在模板中填入真实值。现有 split
和已完成基线的状态以用户确认信息为准。
