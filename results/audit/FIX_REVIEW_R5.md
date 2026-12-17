# 本地复审（R5）修复记录

对应审查：`PRMPNN_LOCAL_REVIEW.md`（仓库外，2026-12-17），审查对象 `682b448`+`14c3c85`。
审查结论"暂缓签收，暂不需要开 GPU"**完全正确**——本轮修复前，正式计划第一步就会在
导入阶段失败。所有指控逐条独立复核，**全部属实**，无一条驳回。

## 一、致命启动错误（第二节）

### 1. 入口导入失败 —— 已修复+实证
审查实测：`python training/train.py --help` 在 `from data_pipeline.splits import` 即失败
（脚本直跑时 sys.path 不含仓库根，包内导入全部瓦解），18 步中 14 步同类风险。
- 计划全部 20 步改为 `python -m` 模块形式；
- `evaluation/final_report.py` 补齐 argparse（原先 `--help` 会直接执行报表生成）；
- **实证**：13 个入口逐一执行 `python -m <mod> --help`，全部打印 usage 退出；
- 运行手册第 1 节加入口自检循环，部署后第一件事就是验证。

### 2. 配置/目录/手册三方冲突 —— 已修复
- `train_context_budget_gib` 35→**32**（35+2+10=47>45 GiB 容器会被自己的校验拒绝；
  32+2+10=44 合身。预算只影响缓存命中率不影响正确性）；
- **历史正式文件整体迁移** `archive/historical/`（git mv 保留历史）：16 个文件含
  历史权重/模板/主表/实验/基线。干净检出中正式路径不复存在，空 staging 自然满足；
- `run_audit.py`、三个测试文件、可视化脚本路径同步；`archive/README.md` 立法：
  只读、禁止回迁、禁止补缺；
- 训练 epoch/assembled 候选从正式权重旁**迁入 validation 暂存目录**——正式目录
  最终只含 4 件交付物（权重/模板/摘要/封印）。

### 3. 数据效率产物与终报接口矛盾 —— 已修复
审查查实：`--train-blind` 分支写完即返回（无 curve），正常分支 `blind_sum` 永远为
None——**单步永远无法产生终报需要的完整文件**。计划重构为三步：
`data_efficiency_fractions`（四档曲线）→ `data_efficiency_blind`（盲对照）→
`data_efficiency_merge`（`--merge-parts` 合并校验，产出同时含 curve 与 control 的
终件）。合并写出顺带改为原子写。

### 4. AF3 外部依赖无恢复机制 —— 已实现 resume
编排器新增 `--resume`：重新进入 FAILED 运行目录，**只跳过台账成功且产物哈希与
磁盘字节逐一相符**的步骤；篡改或缺失强制重跑。旧 FAILED 标记改名存档不丢失。
AF3 流程：失败暂停 → 人工折叠 → resume 续跑（手册第 4 节）。

## 二、关键反例（第三节）—— 全部修复并有测试

| 审查反例 | 修复 | 测试 |
|---|---|---|
| `{}` 主表零错误通过 | `load()` 区分缺失/空文件/空 JSON 三层，结构性空壳即违例 | `test_delivery_verification_rejects_hollow_master_table` |
| 最小样例零错误通过 | 基线配对记录非空强制、外部队列**必需**、conformers 必查、报告必备章节 | 一致树过+逐项删除拒绝 |
| 仅权重/终报陈旧仍通过 | 陈旧筛查**统一作用于全部声明文件**（含二进制与报告），不再只查 JSON | `test_...staleness_covers_binary_and_report` |
| 沿用旧文件产出 ALL_DONE | **产物不可变规则**：声明产物预先存在即拒绝执行（步骤不可能是生产者）+ mtime 必须落在步骤窗口内 | `test_preexisting_output_is_refused` |
| 子进程无法启动导致编排器崩溃无 FAILED | spawn 异常捕获为步骤失败（returncode=None），台账完整 | `test_unstartable_subprocess_is_failure` |
| 失败覆盖原文件无保护 | 不可变规则事前阻止覆写场景 + 失败半成品**隔离**出正式树 | `test_failed_step_outputs_are_quarantined` |
| 台账哈希无人复核 | 验证器 `--ledger` 对照生产时哈希与交付字节，事后替换必检出 | `test_...ledger_crosscheck_detects_substitution` |

## 三、统计与表述缺口（第四节）—— 全部修复

1. **merge 接受未声明任务记录**：加反向校验——每条记录必须属于覆盖台账声明为
   已评估的任务，否则拒绝。跳过数更名实义分离：`complexes_skipped`（整体跳过的
   复合物）与 `task_skips`（逐任务跳过合计），不再混报。
2. **passes_validation 条件完备性**：从 task_specs 派生完整 12 条件协议强制核对，
   缺任一即拒（审查删除两条全局蛋白条件仍通过的漏洞关闭）。测试夹具改用真实
   协议派生——原夹具条件名本身即是虚构。
3. **split 纪律**：`verify_provenance` 强制划分匹配（test/external），None 不再放行
   （否则重蹈空值绕过）；AF3 负载补 split 声明。
4. **delta_pp 篡改通过**：新增 `validate_row_internals`——行内恒等式强制
   （`delta_pp≡100×(model−prior)`、`(model−prior)×sites≡repairs−regressions` 整数
   恒等、计数界限），merge 与 verify_shared_rows 双侧执行；verify_shared_rows 比对
   字段补上 delta_pp。审查的 +100→−100 反例现在三重拦截。
5. **append 双参数 bug**：`lines.append(长文, "")` ——scalar_legacy 限定语**从未成功
   渲染，直接崩溃**。改 extend。此 bug 为 R3 引入且测试从未覆盖该分支，审查抓得准。
6. **证据等级交叉核验**：终报比较 verify_comparators 独立判定与文件自报等级，
   不一致即拒。
7. **生物物理轨迹核验名不副实**：审查正确——原逻辑只比对"本次重生成 vs 本次
   重放"，封存基准从未参与。现 `--benchmark` 必需：重放终态逐侧计算位置+token
   指纹，与**封存基准同任务 global 行 model_fp** 比对；内部发散与基准发散分别
   记账排除，认证复合物数入输出元数据，终报 6.3 节如实渲染三类计数。排除只
   作用归因，不误伤不依赖认证的配对转移记录。

## 四、效率记账（第五节）

- 训练摘要持久化 cache 块：train/val hits/misses/resident——预算错配只能事后
  靠这些计数诊断；
- merge 聚合分片 `timing`（`_merge_timing`）入 TEST_SUMMARY；
- 评估计时补 scoring 相位（参考先验 rollout+评分+行装配），与 read/encode/
  inference 并列——173 分钟类事件可归因拆解。

## 五、如实声明的残留边界

1. **位级复现性假设**：归因认证要求重放序列与封存基准指纹一致。GPU 推理的比特级
   不确定性意味着部分复合物可能合法地落入 benchmark_divergence 排除——那是诚实
   的减法不是错误，终报会计数呈现。若排除率高，说明端到端复现性本身需要调查，
   这正是设计意图。
2. **mtime 检查非密码学**（台账哈希对照才是）。
3. resume 跳过的步骤信任"台账+哈希"组合，不重新验证语义正确性——语义由
   verify_delivery 在终点统一把关。
4. `--resume` 要求人工清理被篡改产物（或隔离机制已处理）——不可变规则会拒绝
   覆写，这是特性不是缺陷。
5. 内存校验 cgroup 路径在 Windows 不激活，本地测试覆盖不到真实触发分支。

## 六、验收对照（审查第六节建议）

| 审查验收要求 | 本轮落实 |
|---|---|
| 干净检出中各入口可读帮助 | 13 入口 `-m` 形式实测 + 部署自检流程 |
| 每个输出满足下游读取 | 数据效率三步重构 + split/provenance 全链路强制 |
| 空表/错划分/缺明细/旧文件/中断/写失败均不得成功 | 全部有专项测试（15 项编排器/交付测试） |
| 失败前后已发布目录一致 | 不可变规则+原子写+隔离三重机制 |
| 单一正式版本 | 历史归档整体迁移只读 + 候选隔离 + 交付验证 |
