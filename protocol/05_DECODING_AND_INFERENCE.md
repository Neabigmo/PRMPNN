# D5. 自回归解码、双侧条件传递与推理协议

## 1. 必须区分三类推理接口

1.  `forward_teacher_forced`：在给定 target sequence 和指定
    visibility/order 下计算条件 logits/NLL；
2.  `sample`：从当前条件分布逐步采样序列；
3.  `score_sequence`：按明确 decode order 计算某条序列的条件 log
    probability。

不能用一次全 native sequence 的 logits 代替所有解码策略，也不能把
alternating 迭代采样称为一个严格归一化的 joint autoregressive
likelihood。

## 2. 解码 rank 约定

每个位置有： - fixed visible：`rank=-1`，从第 0 步起可见； - design
position：rank 为 `0,1,...`； - hidden/unavailable：visibility=0。

在预测目标位点 i 时： - 本侧只有 rank 更小或 fixed 的 token 可进入本侧
decoder； - 对侧只有 rank 更小或 fixed 的 token 可进入 cross-message； -
当前目标 token 和未来 token不可见。

训练时可以从 native sequence 构造 teacher-forcing targets，但必须由
rank/visibility mask 屏蔽未生成 token。

## 3. Protein 内部顺序

支持： - `protein_forward`：按链内 N→C 顺序； -
`protein_reverse`：按链内 C→N 顺序； -
`protein_random`：对设计位点随机排列。

多链时先固定 chain
order，再在链内排序，或把多链设计位点放入全局随机序列；选定一种配置并记录。

## 4. RNA 内部顺序

支持： - `rna_5to3`； - `rna_3to5`； - `rna_random`。

3'→5' 仅是计算解码顺序；最终 FASTA/序列输出必须恢复标准 5'→3'
方向，并保持原始 residue mapping。

## 5. 四种跨分子策略

### A. Protein-first

1.  结构 encoder 同时编码两侧；
2.  Protein 生成阶段：RNA design tokens 全部 hidden；RNA fixed tokens
    可见；
3.  Protein 完成后，RNA 生成阶段可见已生成的 Protein sequence；
4.  输出两侧序列。

在 joint design 中，第一阶段 Protein 不能读取 RNA native sequence。

### B. RNA-first

与 Protein-first 对称。RNA 先生成时不能读取 Protein native
sequence；Protein 后生成时可以读取已生成 RNA。

### C. Joint random interleaving

-   将两侧所有待设计位点合并成一个全局 design queue；
-   对 queue 随机排列；
-   每一步预测一个 protein 或 RNA token；
-   当前目标只读取此前已生成的本侧 token；
-   cross-message 只读取 rank 更小的对侧 token；
-   固定位点始终可见。

这需要 prior wrapper 暴露逐位点/指定 order 的 decoder
API，不能只调用一个固定 `sample()` 后再事后拼接。

### D. Alternating block updates

建议定义为：

1.  初始：两侧分别按 prior + geometry-only adapter 生成候选；
2.  固定当前 RNA 候选，重新设计 Protein；
3.  固定更新后的 Protein，重新设计 RNA；
4.  重复预设轮数（首版固定 2--3 轮）；
5.  用预先定义的 compatibility score 或两侧 log-prob 组合进行候选排序。

Alternating 是 block-coordinate iterative sampling，不等同于单一自回归
factorization。主报告其生成质量、兼容性和稳定性，不把其 NLL 与
autoregressive order 直接混作同一种概率指标。

## 6. 对侧信息传递规则

-   `geometry_only`：只传结构 hidden 和安全几何，不传对侧 token
    embedding；
-   `known_partner`：对侧 fixed sequence 全部可见；
-   `partial_partner`：只传 fixed 或已经 decode 的对侧 token；
-   hidden partner token 不可从 native sequence 读取；
-   若未来加入 prior soft distribution embedding，必须单独命名为
    `soft_prior_partner_context` 并做消融，不能与真实已生成 token 混淆。

## 7. 温度与候选采样

每个模型/任务至少记录： - sampling temperature； - candidate count； -
seed list； - decode policy； - within-chain order； - fixed/design
mask； - partner condition； - 是否使用 full fixed-partner atom
context。

温度可以在 validation 上为每个模型选择，但必须： - 在 test 前锁定； -
同时报告统一温度的对照结果； -
不为某个模型使用更多候选数或额外筛选预算。

建议每个 complex 固定候选数（例如 8 或
16，按算力确定）；所有模型候选数一致。随机数流可能因实现不同无法逐 token
对齐，但使用相同 seed 列表和相同候选预算。

## 8. NLL 的公平计算

自回归模型的 NLL 依赖 decode order。必须在结果表注明 order。

建议： - 主要报告模型原生/预先指定 order 的 teacher-forced NLL； - 对
Protein/RNA 分别报告； - 对 order sensitivity，使用固定多个 random order
seed，报告均值和标准差； - 比较模型时尽可能使用共同 order；不支持共同
order 的模型单独标记； - alternating 结果不报告为同一 autoregressive
factorization 的 NLL。

Perplexity 分别计算 `exp(NLL_P)`、`exp(NLL_R)`，不可把 20 类和 4 类
token 混在一起计算一个 PPL。

## 9. 输出文件

每次设计保存： - complex ID； - chain ID； - residue mapping； - native
label（仅用于评估文件，部署输出不需要）； -
design/fixed/visible/interface masks； - decode rank/order； - prior
logits/log_probs； - adapted logits/log_probs； - sampled sequence； -
temperature/seed/candidate index； - atom policy； - model checkpoint
hashes； - run ID。

## 10. 推理验收

-   Protein-first 不读未生成 RNA native tokens；
-   RNA-first 不读未生成 Protein native tokens；
-   joint random 的每一步只读取 rank 更小的 token；
-   fixed sequence 始终可见；
-   alternating 轮次和初始化固定；
-   RNA 输出方向恢复正确；
-   所有采样都能回溯 seed、mask、order 和 checkpoint。
