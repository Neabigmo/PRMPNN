# PRMPNN 归档证据清点

只读 JSON。声明比对仅检查已有元数据，不验证权重字节，不判定实验已经通过。旧文件缺字段时保留历史属性。记录数为顶层 records 长度，不能当作独立样本数。

|归档项目|数据集|记录数|与封存记录比较|
|---|---|---:|---|
|主基准|test|14066|缺声明|
|四组基线|test|—|缺声明|
|消融|test|5226|缺声明|
|交替混合|test|1407|缺声明|
|迭代动态|test|201|缺声明|
|生物物理|test|203|缺声明|
|噪声、温度和诱饵|test|203|缺声明|
|数据效率与盲对照|test|—|缺声明|
|AF3 配对|未标注|20|缺声明|
|案例|test|6|缺声明|

## 分项核查

- AF3 配对 的数据集字段为「未标注」，需独立确认来源。
- 四组基线缺少 paired_records，无法验证逐位置配对。
- 消融中的完整模型 · 共有 402 行，单边独有 0 行，标量不同 0 行（涉及 0 例，其中模型恢复率不同 0 行）。指纹不全 402 行，已知指纹冲突 0 行
- 交替混合中的完整模型 · 共有 402 行，单边独有 0 行，标量不同 125 行（涉及 123 例，其中模型恢复率不同 108 行）。指纹不全 402 行，已知指纹冲突 0 行
- 数据效率 train_10pct · 无可比明细
- 数据效率 train_25pct · 无可比明细
- 数据效率 train_50pct · 无可比明细
- 数据效率 train_100pct · 无可比明细
- 数据效率 盲对照 · 无可比明细
- 生物物理 · 0/203 条有非空 pair_transitions。无合资格样本时允许为空。
- 噪声、温度和诱饵 · 0/203 条有非空 temperature。无合资格样本时允许为空。
- AF3 · 20 例，记录中可识别 20 个不同分量。权重声明不能证明折叠输入来源。
- 未指定时间外评估文件。四组基线的 external.json 不代表时间外队列。

## 主基准描述统计

无逐任务台账，无法分辨跳过与漏报

按复合物等权，先在样本内平均顺序。这里只复算点估计，不重新做显著性检验。

|设计条件及侧别|有效复合物|5 Å 增益（pp）|
|---|---:|---:|
|global / joint / joint_random/protein|202|+5.208|
|global / joint / joint_random/rna|202|+1.550|
|global / protein_only / protein_first/protein|202|+5.753|
|global / rna_only / rna_first/rna|202|+0.959|
|interface_region / joint / alternating/protein|201|+8.055|
|interface_region / joint / alternating/rna|201|+1.239|
|interface_region / joint / joint_random/protein|201|+7.937|
|interface_region / joint / joint_random/rna|201|+1.505|
|interface_region / joint / rna_first/protein|201|+8.074|
|interface_region / joint / rna_first/rna|201|+1.289|
|interface_region / protein_only / protein_first/protein|201|+8.062|
|interface_region / rna_only / rna_first/rna|201|+1.235|
