# PRMPNN 正式研究与工程实施方案

**版本：v1.1（项目状态修订与技术细节补全）**\
**日期：2026-11-10**\
**项目：PRMPNN --- Protein--RNA Complex-conditioned Inverse Folding
Adapter**

------------------------------------------------------------------------

## 0. 本版首先纠正什么

上一版有几处会影响实际执行或造成实验偏差的问题，本版逐项修正：

  ---------------------------------------------------------------------------------------------
  上一版不足                               本版修正
  ---------------------------------------- ----------------------------------------------------
  仍建议 80/10/10 重新划分                 删除。现有 train/val/test 原样冻结，只做审计和 hash

  把 LigandMPNN、NA-MPNN 重训写成待做基线  改为已完成基线；只登记、核对、统一评估，必要时补
                                           inference

  把 prior logits                          明确 logits 是给定当前可见序列与 decode order
  当作静态、与解码顺序无关的概率           的条件输出

  没有严格定义对侧序列何时可见             加入 fixed / decoded / hidden 三态和跨侧 causal
                                           visibility mask

  没有区分 all-atom interface label        分为评估标签 `I_eval`、可用输入图 `G_safe`、任务指定
  与模型可用几何                           mask

  没有讲清楚设计位点的 sidechain/base atom 按设计 mask
  泄漏                                     动态限制原子；设计位点只用允许的骨架/糖磷酸坐标

  任务比例、双侧 loss 平衡缺少可执行定义   规定任务采样、每复合物归一化、界面/非界面分层 loss

  把 alternating 当成普通自回归解码        明确它是 block-coordinate iterative
                                           sampling，不报告为同一因子分解下的精确联合 NLL

  困难负样本容易被误称为真实 non-binder    明确人工 decoy 仅用于计算配对排序，不代表实验不结合

  公平比较没有区分模型可用范围和输入信息   增加比较层级、共同样本集、输入条件与模型覆盖率记录
  ---------------------------------------------------------------------------------------------

本版以用户确认的项目状态为准：**2000+ 复合物已有
train/val/test；LigandMPNN 和 NA-MPNN
在同一数据划分上的重训练版本已经完成。** 不再重复规划这两项工作。

## 1. 研究目标与边界

PRMPNN 不重新训练一个大型统一 protein--RNA 模型。目标是：

> 在保留成熟蛋白质和 RNA
> 单侧逆折叠先验的条件下，用小规模、稀疏、双向的跨分子适配器学习复合物特有的条件约束，并分别修正两侧的序列概率。

需要验证的不是"能否同时输出两条序列"，而是：

1.  适配器能否在固定结构上改善 protein/RNA 界面位点的条件 NLL；
2.  适配器能否利用已知或已解码的对侧序列，而不泄漏未生成的 native
    token；
3.  适配器能否在相同复合物和相同任务条件下优于 direct-prior 与简单 MLP；
4.  能否在 joint design 中保持两侧表现平衡；
5.  能否以较少可训练参数获得有意义的增益。

**不预先承诺**优于 NA-MPNN，也不把 sequence recovery
当成真实结合能力的充分证据。

## 2. 已有项目资产与本阶段工作边界

### 2.1 已完成资产

  ------------------------------------------------------------------------------
  资产                    当前状态                本版处理
  ----------------------- ----------------------- ------------------------------
  2000+ protein--RNA      已准备                  仅做审计和统一预处理检查
  complexes                                       

  train/val/test          已划分                  原样冻结，不重新 split

  LigandMPNN same-split   已完成                  登记配置/权重/预测，统一重评
  retrained                                       

  NA-MPNN same-split      已完成                  登记配置/权重/预测，统一重评
  retrained                                       
  ------------------------------------------------------------------------------

### 2.2 本阶段真正要做

-   锁定现有 split 文件和样本 ID；
-   核对已完成基线使用的 split、预处理、mask 和样本覆盖；
-   接通 ProteinMPNN prior；
-   训练 RNA-only MPNN prior（采用 NA-MPNN 风格 MPNN 架构，RNA-only
    训练数据来自指定 gRNAde 公共数据版本）；
-   构建 task-aware、design-safe 的复合物跨分子几何；
-   实现双侧独立 adapter 和 residual logits；
-   统一任务、训练、解码、日志与评估。

## 3. 主架构决策

正式主模型：

**PRMPNN-v1 = Frozen ProteinMPNN + Frozen RNA-only MPNN + Sparse
Bidirectional Interface Adapter + Two Independent Residual Logit Heads**

### 3.1 两个 prior

-   Protein prior：官方 ProteinMPNN 权重，主实验冻结。
-   RNA prior：采用 NA-MPNN 的 MPNN/几何编码思路，使用 RNA-only
    数据训练，输出 4 类 A/C/G/U 概率；不得将蛋白质--RNA
    复合物训练样本混入 RNA prior 训练而不登记。
-   gRNAde：作为 RNA prior 数据/几何设计的参考来源与独立对照，不将
    gRNAde 本身误称为 NA-MPNN 的 RNA-only 版本。
-   两侧 hidden dimension 可以不同；只在适配器入口使用独立投影映射到统一
    `d_adapter=128`。

### 3.2 适配器

-   一个稀疏 bipartite interface graph；
-   两套独立方向消息函数：`RNA -> Protein` 和 `Protein -> RNA`；
-   两套独立更新网络和 gate；
-   两套独立 residual logits head；
-   不共享 token embedding、不共享输出 softmax、不把 protein/RNA token
    拼成同一词表；
-   第一版只做一层消息传递。第二层、GVP、LoRA、energy head
    均作为后续消融。

### 3.3 概率修正

对每一侧分别：

`logits_adapted = logits_prior + delta_logits`

`delta_logits` 由该侧当前 decoder state、对侧结构
hidden、跨边几何以及当前可见的对侧 token embedding 产生。

输出层零初始化，确保训练起点 `delta_logits=0`，适配器初始不破坏单侧
prior。训练时记录 adapter 对每个位置的修正幅度。

## 4. 总体数据流

输入：

-   protein 结构、RNA 结构；
-   protein/RNA native sequence（只作 label，按 task visibility 受控进入
    decoder）；
-   `valid_mask`、`design_mask`、`visible_sequence_mask`；
-   两侧 decode rank；
-   任务指定的 atom policy。

并行单侧编码：

-   `H_P_struct = ProteinMPNN.encode(X_P)`；
-   `H_R_struct = RNA_MPNN.encode(X_R)`。

各自 decoder：

-   `H_P_dec, L_P_prior = ProteinMPNN.decode(H_P_struct, S_P_visible, order_P)`；
-   `H_R_dec, L_R_prior = RNA_MPNN.decode(H_R_struct, S_R_visible, order_R)`。

界面适配：

-   结构-only消息来自对侧 `H_struct`；
-   序列条件消息只来自 `visible_sequence_mask=1` 的固定或已解码 token；
-   每条跨边根据两侧 decode rank 计算因果可见性；
-   未可见对侧 token 不得从 native sequence 读取。

概率输出：

-   `L_P_adapted = L_P_prior + delta_L_P`；
-   `L_R_adapted = L_R_prior + delta_L_R`。

详细张量和函数见 D2；几何细节见 D3；解码见 D5。

## 5. 三种输入信息条件必须分开报告

  -------------------------------------------------------------------------------------------------------
  条件                对侧序列               对侧原子几何                               用途
  ------------------- ---------------------- ------------------------------------------ -----------------
  `geometry_only`     不可见                 只允许不泄漏身份的骨架/糖磷酸几何          检验纯结构条件

  `known_partner`     固定对侧序列全可见     固定对侧可使用完整可靠原子；设计侧仍受限   单侧设计主任务

  `partial_partner`   只可见已固定或已解码   按设计 mask 动态限制                       joint/交错解码
                      token                                                             
  -------------------------------------------------------------------------------------------------------

**不能把三种条件的结果混在同一列。** LigandMPNN 使用 RNA
全原子上下文时，属于固定 RNA 已知的 protein-side 条件，不是
geometry-only。

## 6. 任务总表

核心任务：

1.  Protein-only：RNA 固定，设计 protein；
2.  RNA-only：protein 固定，设计 RNA；
3.  Joint：两侧同时设计；
4.  Local contiguous：一侧或两侧指定连续片段；
5.  Local scattered：一侧或两侧指定离散位点；
6.  Global masked：对指定链全部可设计位点进行设计。

`local/global` 是 mask 模式；`protein-only/RNA-only/joint`
是任务类型；`decode_policy`
是推理策略。三者是正交字段，不应为每种组合单独训练一个模型。

## 7. 数据与基线状态管理

-   split membership 由用户已有文件决定，主实验不更改。
-   所有模型用相同 `complex_id`、链映射、设计 mask 和测试样本。
-   已完成 LigandMPNN/NA-MPNN 不重训；先审计其训练 manifest 和
    checkpoint。
-   如果已有预测文件，直接统一重算指标；如果只有
    checkpoint，则在锁定测试集上补 inference。
-   若某基线不能处理部分结构，报告覆盖率并提供所有模型共同可运行的
    intersection subset。
-   不同原子输入条件、不同任务能力必须分层比较，不能硬凑一个总排名。

## 8. 训练总决策

训练分阶段：

-   Stage 0：数据/split/基线资产锁定；
-   Stage 1：ProteinMPNN 与 RNA prior wrapper parity；
-   Stage 2：只用结构 hidden + 安全几何的静态 adapter；
-   Stage 3：加入可见对侧序列的动态 cross-message；
-   Stage 4：统一多任务训练和四类解码；
-   Stage 5：可选 prior-preservation 与 pair-ranking 辅助目标；
-   Stage 6：锁定模型后进行最终测试和消融。

先用 CE/NLL，不默认 Focal Loss，不一开始叠加多个辅助损失。

## 9. 双侧 loss 与任务均衡

每个复合物内部先平均设计位点，再按复合物平均；Protein 与 RNA 分开计算。

对一侧的设计位点，按 `I_eval` 标签将界面与非界面分开。若两类均存在：

`L_side_complex = 0.5 * mean_CE(interface) + 0.5 * mean_CE(non-interface)`

若只有一类，则只用该类。该 loss
用于平衡界面与非界面训练贡献；同时单独记录按自然 token 分布计算的
NLL，避免把训练目标误当成自然分布 NLL。

联合任务：

`L_joint = 0.5 * L_P + 0.5 * L_R`

单侧任务只计算对应侧。任务采样初始采用 Protein-only / RNA-only / Joint
各 1/3，使两个侧向任务的总训练机会大致平衡；batch 内同一 task
type，减少不同 mask 语义混杂。

## 10. 评估总原则

必须分开报告：

-   Protein overall/interface/non-interface；
-   RNA overall/interface/non-interface；
-   Protein-only、RNA-only、Joint；
-   known-partner、geometry-only、partial-partner；
-   local contiguous、local scattered、global masked；
-   Protein-first、RNA-first、joint-random、alternating；
-   NLL/PPL、recovery、calibration、pair-ranking、结构合理性、多样性、效率。

**Recovery、结构合理性、结合/配对选择性是不同结论。**
没有实验结合标签时，人工 decoy 只能支持计算配对区分能力，不能支持真实
non-binder 结论。

## 11. 关键验收门

-   Gate 0：split hash 与基线 split 记录可追溯；
-   Gate 1：prior wrapper 对原模型输出通过 parity test；
-   Gate 2：设计位点 sidechain/base atom 和 native token 泄漏测试通过；
-   Gate 3：adapter 零初始化时输出等于 prior；
-   Gate 4：adapter 在同样本、同任务下优于 direct-prior 和
    MLP，且改善界面概率指标；
-   Gate 5：困难配对测试支持跨分子选择性，而不只是 recovery 增长。

## 12. 尚未核实的项目专属信息

本次未收到实际 split manifest、基线
checkpoint、配置、日志或预测结果，因此不填入实际样本数、split
hash、checkpoint
SHA、训练轮数和性能。用户已确认的"已划分、已重训"作为方案前提；项目文件接入后再完成资产登记，不据此虚构审计结论。
