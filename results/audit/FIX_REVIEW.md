# 审计硬伤修复审查报告

**2026-12-17 · 待用户审查批准后方可启动 GPU 重训**

本报告按 `PRMPNN_AUDIT_2026-12-17.md` 的条目逐条核对修复状态。所有代码修复均在本地工作树完成，**27/27 项测试通过**（`pytest tests/`，967 秒，与审计记录的 21+6 两批合计一致）。未训练任何模型、未触碰正式权重、未推送 GitHub。

---

## 一、最高优先级硬伤 —— 全部已修复并验证

### 1. Ser 模板缺 OG 氧（核心硬伤）✅ 已修复

**根因**：旧逻辑 `if tok not in aa_canon` 让首个观测到的（可能残缺的）残基定义整个类别的可用原子；训练集中第一个 Ser 缺少 OG，导致所有 Ser 试装构象永远没有羟基氧。

**修复**（`prmpnn/conformers.py`）：
- 显式硬编码 20 种氨基酸 + 4 种碱基的完整重原子清单（`SIDECHAIN`/`BASE` 字典），`"S": "CB OG"` 正确包含 OG；
- 逐条核对全部 24 类定义与 PDB 标准命名一致（R: CB CG CD NE CZ NH1 NH2 等）；
- 增加坐标有限性校验（`torch.isfinite`）与类别零观测快速失败（`ValueError`）；
- 物理参数化层本来就正确（`chemistry.py`: `S OG → donor 1.0 + acceptor 1.0`），缺陷只在模板构建——修复链完整闭环。

**验证证据**：
- `tests/test_audit.py::test_incomplete_first_observation`：合成数据模拟"首个 Ser 残缺"场景，验证拒绝 + 正确原子计数（Ser=2）；**通过**；
- `results/audit/canonical_templates.json`：真实训练载荷四档子集（174/410/822/1641 复合物）复核，Ser 有效侧链原子数全部为 **2**；
- `training/check_fit.py`：该证据的可复现生成脚本。

**诚实边界**：旧权重必须与旧模板配对保留，当前全部历史数字属于"Ser 缺陷版模型"；修正版性能必须重训重评，不可推断。

### 2. 缓存跨运行污染 ✅ 已修复

**根因**：旧缓存按复合物 ID 命名，相同 ID 无法保证骨架/先验版本一致，跨运行复用存在静默污染风险。

**修复**（`training/build_cache.py`）：`EncodedContexts` 每个实例在缓存目录内创建独立 `TemporaryDirectory`，磁盘复用严格限于本编码器实例生命周期。

**验证**：`tests/test_protocol.py::test_cache_does_not_trust_preexisting_files`（预置陈旧文件不被信任）**通过**。旧缓存未删除（保留审计现场）。

### 3. 训练子集借用更大集合的模板/校准 ✅ 已修复

**修复**：
- `training/build_cache.py::fit_library` 增加 `ids` 参数并强制校验 `ids ⊆ train`；
- `training/train.py` 每次训练用自己的训练 ID 集合现场拟合模板（不再复制发布模板）；
- `experiments/data_efficiency.py` 四档子集各自独立拟合（`check_fit.py` 已验证）；
- 校准同样限定子集范围，blind 对照的校准也经 `field_transform` 一致屏蔽。

### 4. 权重与外部模板混用 ✅ 已修复

**修复**（`evaluation/evaluate_prmpnn.py::load_model`）：加载时逐 buffer 比对检查点内嵌模板与外部 `conformers.pt`，不一致直接 `ValueError`；`training/train.py::assemble` 拒绝配置或共享状态不同的分支组合；`fit_library` 拒绝覆盖已发布检查点的模板（`FileExistsError`）；训练要求空 staging 目录，保证权重与模板同生共死。

**验证**：`test_release_template_disagreement`（篡改模板后拒绝加载，参数计数 143,432 不变）**通过**。

### 5. 基线编码器泄漏设计位点真值 ✅ 已修复

**修复**：
- `baselines/causal_rollout.py`：NA-MPNN 与 LigandMPNN 的编码器输入在 featurize 前将设计位点序列清零（`masked_fill(design_all, 0)`），不改动原始张量；
- `baselines/safe_rollout.py`：LigandMPNN featurize 输入 `S` 全部置零，featurize 后再为解码路径恢复。

**验证**：`test_protocol.py::test_baseline_encoders_receive_no_design_labels`——编码器实际收到 `[0,8,0,7]`（位点 0/2 已屏蔽）而原始数据 `[9,8,6,7]` 不变；**通过**。

**诚实边界**：这关闭了泄漏路径，但历史基线数字是在屏蔽前跑出的——**严格公平的基线重评必须重跑**（GPU 阶段）。

## 二、高优先级 —— 统计、评估与协议修复

### 6. 置信保护配置未透传 ✅ 已修复

`model.py`：`p_pivot/p_strength/r_pivot/r_strength` 现由配置传入并校验取值范围（`0≤pivot<1`，`0≤strength≤1`），非法值 `ValueError`。

### 7. 评估分片索引/空记录/来源错配 ✅ 已修复

- `selector.py`：分片索引范围校验、空记录拒绝、跨分片一致性；
- `evaluate_prmpnn.py`：分片索引校验、确定性策略单种子 / joint_random 三种子（与统计口径一致）、Test-205 权限收紧、外部集需封存检查点且全队列评估；
- `structures.py`：文件 ID 与内容 ID 一致性、逐链 validate、标签形状匹配；
- `splits.py`：分量清单交叉验证、重复界面标签拒绝。

### 8. 统计口径（McNemar/重复计数）✅ 已修复

- `metrics.py::unique_predictions`：去重 + 确定性重复一致性校验（不一致即报错）；
- `summary` 导出 `prediction_count/seeds/first_seed` 分层；
- `final_report.py`：McNemar 列替换为分量级符号随机化 Holm 校正 p 值；`verify_shared_rows` 强制对照组与主基准逐行配对一致；
- 审计重算结果（8/12 Holm 显著，蛋白 6/6、RNA 2/6）存于 `results/audit/historical.json`。

### 9. RNA 划分规则误述 ✅ 已更正

`split_report.json`：`rna_policy` 更正为真实规则（含至少一条非低复杂度链的精确排序多重集），并附 audit_note 说明 80% 编辑距离是事后敏感性标准而非分组规则。**成员资格不变**。

### 10. 碱基配对逐对转移矩阵 ✅ 代码已实现

`biophysics_localization.py`：同一代理配对下 retained/lost/gained/neither 四类转移（WC 严格 + WC/wobble 宽口径双套）。**需 GPU 重跑产出数字**。

### 11. 数据效率/盲对照协议匹配 ✅ 已重构

`data_efficiency.py` 全面重写：
- 100% 点改为**同协议真实重训**（不再用历史发布检查点顶替）；
- blind 对照与曲线点走同一代码路径（`train_subset_official_recipe(..., partner_blind=True)`），任务分配用确定性种子保证两臂完全一致；
- blind 实现升级为 `PolymerField.partner_blind=True` 一等标志：`features()` 返回全零（仅保留常数门控通道 20）、位姿注意力自动关闭、校准一致屏蔽——替代旧的坐标搬移 hack；
- 合并时严格校验：配方一致、检查点一致、子集成员精确匹配、逐复 complexes/条件/种子的掩码与先验完全一致（`check_matched_predictions`）。

**验证**：`test_blind_has_live_heads_without_partner`（特征全零但双头梯度存活）**通过**。

## 三、外部验证队列 —— 已就绪待跑

`data/external/`：8 复合物 6 分量（13FK、21HP、33XT、33YQ、9ONE、9ONF、9T3B、9XRG），2026-10-17 后发布，MMseqs2 蛋白 30%/80% + RNA 编辑距离 80% 双通道筛查，13FK/9T3B 缺 3 个 RNA 锚点已标记保留缺口。复现流程完整记录于 `data/external/README.md`。评估代码已接入（`evaluate_prmpnn.py` external 分支），**待修正版模型训练完成后做前瞻性评估**。

## 四、无法在代码层修复、只能如实限定的项目

| 项目 | 状态 |
|---|---|
| Test-205 回顾性（多次使用） | 不可恢复盲测属性；论文已改述，外部集分开报告 |
| 上游 gRNAde 训练集重叠 | `das_split.pt`/`processed.pt` 云端未找到，无法证伪；只能加限定语 |
| 逐链同源性（4A36/5E3H 58.4%） | 划分成员不变；敏感性分析（排除后增益反升）已归档 |
| 4Å 标签含氢历史口径 | 不可与重原子口径合并；已在论文标注为独立读出 |
| 旧权重=Ser 缺陷版 | 保留配对模板；不重训无法知晓修正版性能 |

## 五、GPU 阶段工作清单（待批准）

| # | 任务 | 预计规模 |
|---|---|---|
| 1 | 修正模板全量重训（Train-1641，正式配方，Val 选型，Holm 验证门槛） | 主运行 |
| 2 | 匹配协议四档数据效率（10/25/50/100% 各自独立拟合模板+校准）+ blind 对照 | 5 个训练运行 |
| 3 | 屏蔽后基线严格重评（NA-MPNN/LigandMPNN 同输入同掩码） | 评估运行 |
| 4 | 外部 8 复合物前瞻性评估（修正版模型） | 小型评估 |
| 5 | 配对转移矩阵/未舍入温度表/消融重跑等辅助证据 | 评估运行 |
| 6 | Test-205 回顾性基准上的修正版成绩 + 统计重算 | 评估运行 |

## 六、当前工作树状态

- 全部修复已本地提交为 `c0130a0`（**未推送 GitHub**），工作树干净；
- 论文/幻灯片在工作区已有部分诚实化改写（用户指示暂停前的进度），**未最终定稿**，待 GPU 结果出来后统一更新；
- 归档快照已于修复前制作（3.7 GB zip）。
