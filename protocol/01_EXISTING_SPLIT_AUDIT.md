# D1. 已有数据划分冻结、完整性审计与界面数据准备

## 1. 本文的首要规则：不重新划分

用户已有 2000+ protein--RNA complexes，train/val/test 已经划分完成。

-   不再生成 80/10/10；
-   不重新随机抽样；
-   不移动 complex；
-   不为适配器另建一套主 test；
-   不因看到某个模型结果而改变 split。

现有 split 文件（CSV/JSON/目录列表，以项目实际文件为准）是唯一权威
membership。先复制为只读快照，计算 SHA256，并在所有新实验中引用同一个
hash。

若审计发现跨 split
的重复结构或重复链，不得静默移动样本。先输出审计报告，再决定： 1. 保留原
split 并将该问题作为数据限制披露； 2. 构建一个排除受影响样本的
`common-clean subset` 用于敏感性分析； 3. 只有用户明确批准后，才创建新
split 版本。新版本不能覆盖原 split，已完成的 LigandMPNN/NA-MPNN
结果仍绑定原 split。

## 2. 冻结数据资产

建立 `dataset_lock.json`，至少记录：

-   `dataset_name`、版本和来源；
-   原始结构文件清单及 SHA256；
-   train/val/test manifest 路径；
-   每个 split 的 complex ID 列表 hash；
-   预处理代码 commit；
-   坐标单位、链识别规则、残基映射规则；
-   interface label 规则；
-   过滤样本及原因；
-   创建时间和责任人。

不要只保存一个总数。每个 complex 的 ID、链 ID 和 split 必须可追溯。

## 3. Split 完整性审计（只审计，不重分）

检查项：

1.  train、val、test 的 `complex_id` 是否重复；
2.  同一 PDB biological assembly / 同一链组合是否跨 split；
3.  同一结构文件不同命名副本是否跨 split；
4.  完全相同的 protein/RNA sequence pair 是否跨 split；
5.  protein chain 与 RNA chain 的序列重复是否跨 split；
6.  同一复合物不同 model/conformer 是否跨 split；
7.  已完成 LigandMPNN、NA-MPNN 使用的 complex IDs 是否与当前 manifest
    一致。

输出： - `split_integrity_audit.csv`； - `duplicate_groups.csv`； -
`baseline_split_reconciliation.csv`； - `split_hashes.json`。

序列相似性审计可作为风险提示，不要求把所有同源链强制并成一个巨大
group。主 split 已固定，审计结果用于解释泛化边界，不作为静默重划理由。

## 4. 复合物与链级元数据

每个 complex 至少登记：

-   `complex_id`、`pdb_id`、`assembly_id`；
-   结构文件路径和 hash；
-   protein chain IDs、RNA chain IDs；
-   author chain ID 与 label_asym_id 的映射；
-   各链序列及长度；
-   原始残基编号、插入码、内部连续索引的映射；
-   RNA 修饰核苷酸类型及映射；
-   结构方法、分辨率或可用质量指标；
-   每条链有效骨架原子比例；
-   `I_eval` 界面蛋白位点数、界面 RNA 位点数、跨分子接触数；
-   模型可运行性和过滤原因。

多条 protein/RNA chain 的复合物应保留原有 biological assembly
和链关系，不要为了方便随意只取一条链。若某模型不能处理多链，按其支持范围标记，不改变其他模型输入。

## 5. 坐标与残基清理

统一规则：

-   所有坐标使用 Å；
-   选择 altloc 时采用确定性规则（优先最高
    occupancy；平手时按固定字母规则）；
-   水、离子、缓冲剂不作为 polymer residue；
-   保留 RNA 修饰类型原始记录；
-   标准氨基酸映射到 20 类，未知残基单独 mask；
-   RNA A/C/G/U 映射到 4
    类；修饰核苷酸仅在有预先声明的母体映射时映射，否则 mask/排除该 token
    loss；
-   缺失原子保留 atom mask，不用天然序列身份猜测坐标；
-   缺失骨架严重到无法编码的链，按预先定义 QC
    规则标记，不在不同模型间临时采取不同修补策略。

## 6. 三种不同的"界面"概念

必须分开存储，不能把同一个 `interface_mask`
同时当标签、模型输入和设计任务。

### 6.1 `I_eval`：全原子评估标签

-   基于 native complex 的 protein/RNA 重原子距离；
-   主阈值 `<5.0 Å`；
-   排除 H、水和非聚合物杂质；
-   记录最小距离、接触原子对数量；
-   用于界面 recovery/NLL 分层、结果分析和 train loss 分层；
-   **不得把由设计位点 native sidechain/base coordinates 得到的 `I_eval`
    当成模型几何特征。**

`I_eval` 是监督/评价元数据，不等于部署时模型必然能直接得到的界面信息。

### 6.2 `G_safe`：模型可用的稀疏跨分子图

-   根据当前 TaskSpec 的 atom policy 构建；
-   对待设计位点只使用允许的骨架/糖磷酸原子；
-   仅使用当前任务实际可获得的结构信息；
-   不把 `I_eval` 的全原子接触对直接复制为模型 edge list。

### 6.3 `design_mask`：用户指定的设计任务

-   由 TaskSpec 或任务生成器给出；
-   可以是全链、连续片段、离散位点或界面目标区域；
-   若训练时为了构造 interface-focused task 而从 `I_eval`
    选择位置，必须标记为 `oracle_region_task`，不能把 `I_eval`
    数值作为模型输入特征；
-   推理时应由用户指定目标区域，或由 `G_safe`/外部界面注释确定。

## 7. 训练集可以更难，但 split 不变

只在 train split 内做采样，不改变 train membership。

初始复杂度采样： - 70%：从 train complexes
均匀抽样，保持自然样本覆盖； - 30%：从 train
中界面复杂度较高的样本池抽样（例如按跨边数/界面度数的 train-only
上四分位定义）。

困难池定义只能使用 train 统计量，不能根据 val/test
指标挑选。不要把结构质量差等同于"难样本"；低质量结构应先做
QC，不能靠过采样放大噪声。

位点 mask： - global：对任务允许设计的一侧或两侧全部有效位点 mask； -
contiguous：从链内抽连续片段； - scattered：抽离散位点； - local
interface：按预先定义的任务区域选位点； - mixed：界面与非界面都包含。

Validation/Test 保持自然复合物分布；若评估特定 mask
场景，使用固定、可复现的 mask manifest，不做难例过采样。

## 8. 预训练数据重叠审计（不能只检查当前 split）

当前 test split 不与本项目 train split
重叠，并不自动意味着预训练模型从未见过 test
chain/structure。对所有预训练权重建立
`pretraining_overlap_audit.csv`，至少核查：

-   官方 ProteinMPNN 预训练数据版本/截止日期，以及可获得的 PDB
    ID、链序列；
-   RNA-only prior 使用的 gRNAde 数据 release/tag、PDB ID、RNA chain
    sequence；
-   已完成 NA-MPNN checkpoint 的外部预训练数据来源（若有）；
-   已完成 LigandMPNN checkpoint 的外部预训练数据来源（若有）。

按可获得信息检查： 1. 完全相同 PDB ID / chain； 2. 完全相同序列； 3.
高序列相似链（阈值和工具写入审计文件）； 4. 同一 biological assembly
或同一结构文件的不同副本。

若预训练清单不可获得，写 `overlap_unknown`，不要声称 test structures are
unseen to all pretrained models。该项是预训练暴露审计，不改变用户现有主
split。

## 9. RNA-only prior 数据审计

RNA prior 使用指定版本的 gRNAde 公共 RNA 结构数据，采用 NA-MPNN 风格的
MPNN 主干进行 RNA-only 训练。必须保存：

-   gRNAde release/tag 或下载版本；
-   RNA chain ID、结构 ID、序列；
-   去重与过滤清单；
-   与当前 PRMPNN val/test RNA chains 的 PDB ID、序列完全重复和相似性
    overlap；
-   训练/验证划分及随机种子；
-   训练 checkpoint hash。

如果 prior 预训练数据包含当前 test 的同一 RNA
链/同一结构，应明确标记。必要时构建排除重叠 test chains 的 prior
版本，不能将"complex split 没重叠"误称为"所有预训练数据均无泄漏"。

## 10. 已完成基线与当前 split 对齐

对已完成的 LigandMPNN、NA-MPNN，核对：

-   train/val/test complex ID；
-   chain IDs 与 biological assembly；
-   预处理版本；
-   residue mapping；
-   训练是否只用 train，是否用 val 选 checkpoint；
-   test 是否未参与调参；
-   checkpoint SHA256；
-   预测文件是否覆盖当前 test；
-   每个模型实际成功解析的 test 样本。

若 baseline 训练时过滤了部分结构： - 记录过滤原因； - 报告模型覆盖率； -
主比较另计算所有相关模型共同可运行的 test intersection； -
不允许不同样本集合的均值直接做模型排名。

## 11. 必需输出

-   `dataset_lock.json`
-   `split_integrity_audit.csv`
-   `complex_manifest.csv`
-   `chain_manifest.csv`
-   `interface_manifest.csv`
-   `preprocess_qc.csv`
-   `baseline_split_reconciliation.csv`
-   `rna_prior_overlap_audit.csv`
-   `pretraining_overlap_audit.csv`
-   `split_hashes.json`

## 12. 验收

-   [ ] 现有 split membership 未改变；
-   [ ] train/val/test 文件和 hash 已冻结；
-   [ ] 所有 complex 有处理状态；
-   [ ] 多链与残基映射可追溯；
-   [ ] `I_eval` 与 `G_safe` 分离；
-   [ ] 设计位点 atom policy 无 native sidechain/base 泄漏；
-   [ ] 训练难例采样只在 train 内；
-   [ ] 已完成两项基线与 split 对齐；
-   [ ] 所有 prior 的预训练数据版本与 overlap 状态已登记。
