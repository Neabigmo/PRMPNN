# D8. 工程实施路线、验收标准与风险控制

## 1. 执行原则

当前不是从零准备数据和 baseline。已完成的 train/val/test、LigandMPNN
same-split retrained、NA-MPNN same-split retrained 都作为已有资产。

本阶段不重复： - 不重分 train/val/test； - 不重训已完成的两项
baseline； - 不先做大型 Transformer； - 不先做多层 GVP 或能量模型； -
不先叠加 Focal、contrastive、ranking 等多种 loss。

## 2. Phase 0：资产冻结与基线登记

输入： - 现有 split files； - 2000+ complex manifest； - LigandMPNN
checkpoint/config/log/predictions； - NA-MPNN
checkpoint/config/log/predictions。

交付： - `dataset_lock.json`； - `split_integrity_audit.csv`； -
`baseline_registry.csv`； - `baseline_split_reconciliation.csv`； -
checkpoint/config hashes。

验收： - split 不变； - 已完成 baseline 可追溯； - baseline
训练和测试样本范围清楚； - 若缺少预测，明确标记只需 inference。

## 3. Phase 1：prior wrapper parity

交付： - `ProteinPriorWrapper`； - `RNAPriorWrapper`； -
`forward_teacher_forced`； - `sample`； - `score_sequence`； - parity
tests。

验收： - 相同输入/顺序下 wrapper logits 与原模型一致； - causal mask
正确； - prior 参数冻结； - hidden state 与 decoder state 区分清楚； -
20 类与 4 类输出映射正确。

## 4. Phase 2：geometry 与 leakage

交付： - atom policy； - local frame； - sparse interface graph； - edge
feature cache； - interface QC。

验收： - 设计位点 sidechain/base coordinates 不进入模型； -
geometry-only 隐藏 partner sequence/identity； -
整体旋转/平移测试通过； - edge 不跨 complex； - missing atom 无 NaN； -
`I_eval` 与 `G_safe` 分开。

## 5. Phase 3：无适配器与简单适配器对照

运行： - Protein prior； - RNA prior； - direct dual prior； - dual
prior + MLP。

这些是新 PRMPNN 训练流程的必要参照。LigandMPNN/NA-MPNN
不重训，只接入既有结果。

验收： - 同一 test manifest； - 同一 task/mask/partner condition； -
NLL/recovery 由统一 evaluator 重算； - model coverage 清楚。

## 6. Phase 4：最小 PRMPNN

只实现： - frozen dual priors； - one-layer sparse bipartite adapter； -
两侧独立 residual logits heads； - CE/NLL； - 初始 geometry-only +
known-partner 场景。

验收： - adapter zero init 时 prior 输出不变； - prior 无梯度； - P/R
adapter 均有梯度； - 训练/validation 无 NaN； - 至少一个界面概率指标相对
direct prior/MLP 有稳定改善，才进入下一阶段。

## 7. Phase 5：partner sequence conditioning 与统一任务

加入： - fixed partner token embedding； - partial decoded partner
token； - Protein-only / RNA-only / Joint； - global / contiguous /
scattered masks； - Protein-first / RNA-first / joint random； -
alternating 作为独立 iterative sampler。

验收： - visibility mask 与 decode rank 一致； - 未生成 native token
不可见； - 各 task 运行输出维度正确； - 两侧指标独立。

## 8. Phase 6：主 benchmark

-   用现成 LigandMPNN/NA-MPNN checkpoint/predictions；
-   补齐必要 inference；
-   建立 common test intersection；
-   统一计算 NLL、PPL、recovery、calibration；
-   按任务与信息条件分层报告；
-   固定候选数/温度/seed；
-   统计检验按 complex 配对。

## 9. Phase 7：扩展消融（按结果决定）

优先级： 1. one-way vs bidirectional adapter； 2. static geometry vs
visible partner sequence； 3. MLP vs sparse bipartite message passing；
4. residual logits vs gated mixture； 5. interface-balanced loss vs
natural token loss； 6. prior preservation； 7. pair ranking； 8.
two-layer adapter / LoRA / GVP。

一次只改变一个因素，保留相同 split、训练预算和验证规则。

## 10. 自动化测试清单

### 数据

-   split membership hash；
-   residue/chain mapping；
-   complex grouping；
-   atom mask；
-   `I_eval` 与 `G_safe` 不混用。

### Prior

-   logits parity；
-   decode order；
-   fixed/design mask；
-   output vocab；
-   checkpoint hash。

### Adapter

-   zero residual；
-   P/R 参数隔离；
-   gradient flow；
-   no-edge delta=0；
-   batch edge isolation。

### Leakage

-   target token mutation invariance；
-   future token mutation invariance；
-   hidden partner token mutation invariance；
-   design-site sidechain/base deletion invariance；
-   fixed-visible partner mutation sensitivity。

### Geometry

-   rotation/translation；
-   missing atom；
-   frame degeneracy；
-   top-K truncation；
-   edge cache invalidation。

### Evaluation

-   same sample IDs；
-   macro vs micro metric；
-   NLL order metadata；
-   candidate count；
-   seed;
-   common intersection.

## 11. 风险与处理

  -------------------------------------------------------------------------------
  风险                    识别方式                处理
  ----------------------- ----------------------- -------------------------------
  既有 baseline 与 split  manifest reconciliation 不改原结果；建立 common subset
  文件不完全一致                                  并说明

  NA-MPNN 设计位点使用    config + featurizer     单独标记 richer/oracle
  native base/sidechain   audit                   input；不与 strict 主排名混合
  atoms                                           

  LigandMPNN 只支持       task capability audit   只作为 protein-side baseline
  protein design                                  

  RNA prior 与 test RNA   PDB/sequence overlap    披露或训练排除重叠版本
  有预训练重叠            audit                   

  prior logits 顺序依赖   order parity test       每次评分记录 order

  两侧 loss 不平衡        gradient/loss logs      先排查数据/mask，再做权重消融

  adapter 只提高 recovery NLL/decoy tests         不宣称学到结合选择性

  decoy 不代表真实        label provenance        只称 constructed decoy
  non-binder                                      

  缓存使用了旧 atom       cache key               policy hash 纳入缓存 key
  policy                                          
  -------------------------------------------------------------------------------

## 12. 最终交付物

-   固定 split 与数据审计文件；
-   已完成 baseline registry 和统一预测文件；
-   两侧 prior wrapper；
-   RNA-only prior checkpoint；
-   geometry/interface builder；
-   PRMPNN adapter；
-   TaskSpec 与 decoder；
-   训练/评估配置；
-   所有 run logs/checkpoints/predictions；
-   benchmark 汇总表；
-   单元测试和 README。
