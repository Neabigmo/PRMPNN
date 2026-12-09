# D4. 统一任务、多任务采样、损失平衡与优化策略

## 1. TaskSpec：任务、mask、条件与解码正交

建议 TaskSpec：

``` python
TaskSpec(
    task_type="protein_only | rna_only | joint",
    protein_design_mask=...,        # [B,Lp], 1=design
    rna_design_mask=...,            # [B,Lr], 1=design
    protein_fixed_sequence=...,
    rna_fixed_sequence=...,
    partner_condition="geometry_only | known_partner | partial_partner",
    atom_policy="safe_only | known_partner_full_context",
    mask_mode="global | contiguous | scattered | interface_region",
    decode_policy="protein_first | rna_first | joint_random | alternating",
    protein_decode_order=...,
    rna_decode_order=...,
    global_decode_rank=...,
)
```

`valid_mask`、`design_mask`、`visible_sequence_mask`、`interface_label`
是不同概念，必须分别存储。

## 2. 核心任务定义

### T1 Protein-only

-   Protein：选定残基或全链设计；
-   RNA：固定；
-   对侧条件分别测试 `known_partner` 与 `geometry_only`；
-   主要比较 ProteinMPNN、LigandMPNN、NA-MPNN fixed-RNA mode、PRMPNN。

### T2 RNA-only

-   RNA：选定核苷酸或全链设计；
-   Protein：固定；
-   对侧条件分别测试 `known_partner` 与 `geometry_only`；
-   主要比较 RNA prior、NA-MPNN fixed-protein mode、PRMPNN。

### T3 Joint

-   Protein 与 RNA 同时设计；
-   采用 `partial_partner`；
-   通过 decode policy 决定哪些对侧 token 已可见；
-   主要比较 NA-MPNN joint mode、direct dual prior、MLP
    adapter、PRMPNN。

### Mask mode

-   `global`：该任务允许设计的一侧/两侧全部有效位置；
-   `contiguous`：每条目标链抽一个或多个连续片段；
-   `scattered`：抽离散位点；
-   `interface_region`：针对指定界面区域设计；
-   `mixed`：界面和非界面位点均有设计位点。

Local/global 是 mask 模式，不是新的模型。

## 3. 训练任务采样

首版按 task type 均匀采样 optimizer steps：

-   Protein-only：1/3；
-   RNA-only：1/3；
-   Joint：1/3。

每个 batch 尽量同一 task type，便于正确构造 visibility mask 和
loss。变长结构按 token budget 组 batch，但 loss 按 complex
归一化，不能让长链复合物因 token 多而主导。

mask mode 初始在 global / contiguous / scattered
间均衡采样。interface_region 作为专门场景，训练中可占部分 local
mask；每个 epoch 记录真实任务分布。

单侧任务 partner condition： - 约一半 `known_partner`； - 约一半
`geometry_only`。 该比例是初始训练配置，最终验证是否需要调整。Joint
主要使用 `partial_partner`。

若某任务在数据中缺少有效样本，记录缺失并按可用任务重新归一化采样概率，不要制造空
loss。

## 4. Train-only 难例策略

在 D1 定义的固定 train split 内： - 70% complex sampling：train
complexes 均匀抽样； - 30%：从 train-only 高界面复杂度池抽样； -
难度依据可用的 interface edge count/degree、界面大小等； - 不使用
val/test 指标挑 hard cases； - 不把低质量结构直接定义为 hard sample； -
validation/test 不做 hard oversampling。

对于同一 complex 的多个任务/mask，保留同一 complex ID，统计时按 complex
聚合，避免把多个 mask 当独立复合物。

## 5. 解码顺序训练分布

训练中对 joint task： - Protein-first； - RNA-first； - joint random
interleaving。

初始可均衡采样这三类。Alternating 是迭代块更新，不是单一自回归
order，作为独立训练/推理场景或后续扩展，不混入严格 autoregressive
likelihood 的主损失。

Protein 内部可测试随机 residue order；RNA 内部可测试 5'→3'、3'→5' 和随机
order。训练时使用随机 order，评估时固定 order seed 并报告 order
sensitivity。

## 6. 双侧交叉熵的归一化

对 complex c、side s，先选出有效且被设计的位点集合 `D_s^c`。再按
`I_eval` 分为界面与非界面：

`CE_int(s,c) = mean_{i in D_s^c ∩ I_s^c} CE_i`

`CE_non(s,c) = mean_{i in D_s^c \ I_s^c} CE_i`

若两类都非空：

`L_s^c = 0.5 * CE_int(s,c) + 0.5 * CE_non(s,c)`

若只有一类，`L_s^c` 等于该类均值。最后：

`L_s = mean_c L_s^c`

其中 protein 与 RNA 各自计算，绝不先把两侧 token 拼接再求一个全局 CE。

该分层目标用于防止界面少数位点被长非界面链淹没。另行记录自然 token 加权
NLL，不能将分层训练 loss 冒充自然分布 NLL。

## 7. 多任务主损失

Protein-only：

`L_task = L_P`

RNA-only：

`L_task = L_R`

Joint：

`L_task = 0.5 * L_P + 0.5 * L_R`

一个 batch 若某侧无有效设计 token，该侧记为 NA 并跳过，不记为 0。task
sampler 均匀时，两侧在单侧任务与 joint 任务中的累计机会近似平衡。

## 8. 辅助目标：默认逐项开启，不一次性叠加

### 8.1 Prior preservation（第二阶段可选）

只在非界面位置施加：

`L_pres_P = KL(stopgrad(p_prior_P) || p_adapt_P)`

`L_pres_R = KL(stopgrad(p_prior_R) || p_adapt_R)`

按 complex 和 side 分别归一化。不要在界面位点强制复制
prior，否则会抵消适配器的研究目标。

### 8.2 Pair ranking（需要先定义可审计 decoy）

若有真实配对/实验标签，可用真实监督。若没有，只能构造序列/partner
decoy： - 保持结构骨架不变，替换/打乱可见 partner sequence； -
或在长度和同源关系受控的情况下做 sequence swap； - 对每个 decoy
记录生成规则和映射； - 人工 decoy 不标记为实验 non-binder。

可选 pair score head 对 interface pooled representation 输出
`score(P,R,C)`，使用 margin ranking：

`L_pair = max(0, margin - score(positive) + score(decoy))`

每个 complex 负样本数固定或按 complex 平均。首版先做评价，不急于把 pair
loss 加入主训练；确认 decoy 有区分难度后再加入。

### 8.3 Focal loss 与 class weighting

Focal Loss 不是默认选项。先检查： - 每侧类别频率； -
界面与非界面样本量； - 预测置信度； - 各类 NLL 和 calibration。

若确有严重类别不均衡，再做 class-weighted CE 或 focal loss
的独立消融。不得因为 RNA 只有 4 类、protein 有 20
类就直接对某侧加任意权重。

## 9. 最终训练目标

Stage 1 主模型：

`L_total = L_task`

Stage 2：

`L_total = L_task + lambda_pres * L_pres`

Stage 3（仅在有可审计 decoy/标签时）：

`L_total = L_task + lambda_pres * L_pres + lambda_pair * L_pair`

每个 loss 同时记录 raw value、coefficient 和 weighted
contribution。辅助系数只由 validation 选择，test 不参与。

## 10. 优化器建议

-   Optimizer：AdamW；
-   Adapter/head 初始 LR 可从 `3e-4` 起，另测 `1e-3`；
-   weight decay 可从 `1e-4` 起；
-   gradient clipping：1.0 作为初始值；
-   prior 全冻结、eval、no_grad；
-   AMP 可用，但 validation NLL 统一用 FP32 累计；
-   warmup + cosine 或 plateau scheduler 二选一，整个项目固定；
-   early stopping 监控预先声明的 validation 主指标；
-   保存 best validation checkpoint 和 last checkpoint。

不要预设训练 epoch 数。根据 validation 曲线、过拟合和训练预算决定。

## 11. 双侧 loss/gradient 监测

每个 epoch 记录： - `loss_P`、`loss_R`； -
`grad_norm_adapter_P`、`grad_norm_adapter_R`； - 两侧 correction RMS； -
两侧有效设计位点数； - 两侧界面/非界面 NLL； - task type sample count。

若两侧 gradient norm 长期相差一个数量级，先检查 mask、token
mapping、有效样本数和 prior logits scale；不要第一反应就用
GradNorm。只有确认数据/实现正确后，才把 GradNorm/uncertainty weighting
作为独立 ablation。

## 12. 训练阶段

-   A：prior wrapper parity；
-   B：静态 geometry-only adapter + CE；
-   C：加入 visible partner sequence embedding；
-   D：多任务与 joint decode；
-   E：prior preservation；
-   F：pair ranking（有可信 decoy/标签才做）。

每一阶段单独保存 checkpoint，不覆盖上一阶段最佳模型。
