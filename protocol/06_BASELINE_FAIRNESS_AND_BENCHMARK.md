# D6. 已完成基线接入、公平比较与 Benchmark 协议

## 1. 当前基线状态

用户已确认： - LigandMPNN：基于同一数据集划分的重训练版本已完成； -
NA-MPNN：基于同一数据集划分的重训练版本已完成。

**本版不安排重新训练这两个模型。** 当前工作是登记既有
checkpoint/config/log/predictions，核对 split 和输入条件，并使用统一
evaluator 重新计算可比指标。若缺少 test predictions，可只运行
inference；不得因此默认重训。

## 2. 基线清单与比较角色

  ------------------------------------------------------------------------------
  ID                模型              状态/角色          可比较任务
  ----------------- ----------------- ------------------ -----------------------
  B0                ProteinMPNN       已有成熟单侧 prior Protein-only
                    official                             

  B1                RNA-only MPNN     本项目单侧 prior   RNA-only
                    prior                                

  B2                Direct dual prior 无跨分子 adapter   P-only/RNA-only/joint

  B3                Dual prior + MLP  简单适配器强基线   P-only/RNA-only/joint

  B4                NA-MPNN           用户已完成         其支持的
                    same-split                           P-only/RNA-only/joint
                    retrained                            

  B5                LigandMPNN        用户已完成         Protein-only，RNA
                    same-split                           为固定上下文
                    retrained                            

  B6                PRMPNN          待训练核心模型     全部任务
  ------------------------------------------------------------------------------

可选补充： - NA-MPNN official zero-shot； - LigandMPNN official
zero-shot； - gRNAde RNA-only baseline。

## 3. LigandMPNN 的比较边界

LigandMPNN 是 protein sequence design 模型，可以将 RNA
原子作为非蛋白质上下文；它不是双侧 RNA sequence generator。

因此： - 用于 Protein-only、RNA fixed 的界面条件设计； - 不把它列为
RNA-only 或 joint sequence generation baseline； - 对 Protein design
位点不提供 native sidechain coordinates； - RNA 作为 fixed partner
时，若序列已知，完整 RNA ligand atom context 可以使用； - 与 PRMPNN
比较时标注 `known_partner_full_context`，不要与 `geometry_only`
结果混在一起。

如果已完成 LigandMPNN checkpoint 的训练配置使用了不同 RNA atom
list，记录实际配置，不通过文字把它改写成 backbone-only。

## 4. NA-MPNN 的比较边界

NA-MPNN 是最直接的多聚合物/双侧设计基线。用户已完成 same-split retrained
版本，应优先纳入主比较。

必须核对： - `DECODE_PROTEIN_FIRST`； - `ATOMS_TO_LOAD`； -
protein/RNA/DNA parsing flags； - 训练是否只用 train split； -
validation 是否用于 checkpoint selection； - 设计位点的原子是否包含
native sidechain/base atoms； - RNA 修饰和未知 token 处理； - test
sample coverage。

若 joint-design checkpoint 在设计 RNA 位点仍使用 native base atom
coordinates，或在设计 Protein 位点使用 native sidechain
coordinates，则该结果属于 identity-informed/native-atom input
condition，不能与严格 design-safe PRMPNN
直接作公平主排名。保留该结果，单独标记为 richer/oracle-atom
condition；无需先否定已完成工作。

若其配置使用 backbone-only 输入，则可以作为严格 joint
baseline。最终以实际配置与数据预处理代码为准，不凭模型名称推断。

## 5. 公平性分层

### Tier A：同任务、同样本、同信息条件

用于主排名： - 相同 complex IDs； - 相同 chain mapping； - 相同设计位点
mask； - 相同固定序列可见性； - 相同允许原子信息； -
相同候选数和温度协议； - 同一 test subset。

### Tier B：同样本但输入信息不同

例如 LigandMPNN 使用 full RNA atom context，而 PRMPNN 使用 safe
backbone-only context。保留比较，但明确标记信息条件，不与 Tier A 混排。

### Tier C：官方 zero-shot 或不同预训练数据来源

作为外部参考，记录预训练数据日期、checkpoint、可能的数据重叠；不能称为
same-training-budget。

## 6. 基线资产登记（不重训）

每个已完成模型登记： - `baseline_id`； - repository/commit； - model
type； - checkpoint path + SHA256； - training config； - train/val/test
manifest hash； - seed； - optimizer/LR/epoch/batch； - best checkpoint
选择指标； - 训练时间/GPU； - preprocessing version； - atom list/atom
policy； - output vocab； - prediction files； - test coverage 和
failure reasons。

若缺少某字段，填 `unknown`，不能猜。

## 7. Baseline 预测文件是否足够

Recovery 与 diversity 可以从 sampled sequences 计算；NLL、PPL、Brier 和
ECE 需要每个位点概率或 logits，以及对应 decode order/visibility。

因此： - 若 LigandMPNN/NA-MPNN 已保存
logits/log_probs/probabilities，统一 evaluator 直接读取； - 若只保存
FASTA/sample sequences，不能从 FASTA 反推出 NLL 或 calibration； -
若只有 checkpoint，使用现有 checkpoint 在固定 test/mask/order 上补
inference 并导出 per-position probabilities；这是评估补齐，不是重训； -
每个预测文件必须保存 residue mapping，避免 chain/residue index 错位； -
概率文件必须记录温度是在模型输出前还是采样时应用，不能混淆原始 logits 与
temperature-scaled sampling probabilities。

LigandMPNN 的官方实现可保存
`sampling_probs`、`log_probs`、`decoding_order` 等统计；NA-MPNN
的输出格式按其实际 inference/evaluation 实现核对，不假定一定保存
logits。

## 8. 同一测试集上的任务矩阵

  ----------------------------------------------------------------------------------------------
  Task                         ProteinMPNN     LigandMPNN      NA-MPNN  Direct dual     PRMPNN
  ---------------------- ----------------- -------------- ------------ ------------ ------------
  Protein-only, RNA                      ✓              ✓            ✓            ✓            ✓
  fixed                                                                             

  Protein-only,            ✓（无跨侧序列）   需看输入支持     ✓/按配置            ✓            ✓
  geometry-only                                                                     

  RNA-only, Protein                    ---            ---            ✓            ✓            ✓
  fixed                                                                             

  Joint                                ---            ---            ✓            ✓            ✓

  Local                       按 mask 支持   按 mask 支持 按 mask 支持            ✓            ✓
  contiguous/scattered                                                              

  Decode order               Protein order  Protein order     按其实现      wrapper       全策略
  sensitivity                                                                 order 
  ----------------------------------------------------------------------------------------------

`✓` 代表可运行且任务语义成立；最终以实际 checkpoint wrapper
验收为准。`—` 表示模型本身不提供该序列生成能力。

## 9. 同样本对齐

建立 `benchmark_sample_manifest.csv`，每行一个
`complex_id × task × mask_id`。

-   同一行任务定义必须被所有可运行模型使用；
-   模型失败要记录原因；
-   主比较在 common intersection subset 上计算；
-   同时报告各模型原始覆盖率；
-   不允许某模型只在容易样本上计算，而其他模型在全 test
    上计算后直接排名。

已完成基线的原始 predictions 若使用了不同 mask，可通过现有 checkpoint
补跑 inference，仍不需要重训。

## 10. 评价指标

### 10.1 Sequence recovery

Protein/RNA 分开： - overall recovery； - interface
recovery（`I_eval`）； - non-interface recovery； - per-complex macro
average（主报告）； - token-weighted micro average（补充）。

### 10.2 Probability quality

-   NLL；
-   PPL=`exp(NLL)`；
-   Brier score；
-   ECE 与 reliability diagram。

按 side、interface/non-interface、task、decode order
分开。Teacher-forced NLL 必须注明 causal visibility 和 decode order。

### 10.3 Pair compatibility

若没有实验结合标签，使用计算 decoy： - sequence shuffle； - sequence
swap（需长度/对齐规则）； - partner sequence mutation； - controlled
partner replacement。

报告 AUROC/AUPRC、pairwise accuracy、ranking margin。明确标签是
`native_pair_vs_constructed_decoy`，不能写成 `binder_vs_nonbinder`。

### 10.4 Structure plausibility

逆折叠的固定骨架 recovery
不是结构预测验证。需要独立结构预测/重建或侧链重建流程： -
预测结构对目标骨架 TM-score/RMSD； - clash； - interface geometry； -
接触保留； - RNA backbone/base-pair consistency。

若没有独立结构预测，不报告该项为已验证结果。

### 10.5 Diversity

-   unique sequence fraction；
-   pairwise sequence identity；
-   per-position entropy；
-   每个 complex 的 distinct candidate count。

候选数固定。

### 10.6 Efficiency

-   trainable parameters；
-   total parameters；
-   GPU 型号/显存；
-   training wall time；
-   preprocessing time；
-   cached/uncached inference time；
-   per-complex latency；
-   throughput；
-   peak memory。

## 11. 困难测试与解释边界

1.  Prior-conflict：单侧 prior 偏好的 token 与 partner
    条件冲突时，adapter 是否修正；
2.  Partner sequence mutation：固定结构，改变已知 partner token；
3.  Interface mutation：界面单点/组合扰动；
4.  Geometry perturbation：小幅扰动跨边几何；
5.  Mask sensitivity：不同设计比例和连续/离散 mask；
6.  Decode
    sensitivity：Protein-first、RNA-first、joint-random、alternating；
7.  Family-stratified analysis：仅作次级分析，不改主 split。

人工 decoy 不是实验 non-binder。结构合理性不是 binding
affinity。序列恢复不是设计成功率。

## 12. 统计检验

-   PRMPNN 核心结果尽量 5 个训练 seed；
-   已完成 baseline 有几个 seed 就如实报告，不为了形式声称 5 seeds；
-   以 complex 为单位 paired bootstrap，报告 95% CI；
-   paired Wilcoxon 或适当配对检验；
-   多重比较 Benjamini--Hochberg；
-   同时报告效应量；
-   若 baseline 只有一个 checkpoint，bootstrap 只反映 test complexes
    的不确定性，不代表训练随机性。

## 13. 小样本效率的公平要求

现有 NA-MPNN/LigandMPNN 全 train 版本可以直接作为 full-data
comparison。若论文要主张"小样本效率优于 NA-MPNN"，必须进一步在同一 train
子集规模上重训/微调对照模型，或严格限定结论为"PRMPNN
在不同数据量下的自身学习曲线"。不能拿 PRMPNN 100/300 个样本结果与
NA-MPNN 全量训练结果直接证明 sample efficiency。

这项 subset baseline
训练是后续可选扩展，不属于当前首轮必须重跑的基线工作。
