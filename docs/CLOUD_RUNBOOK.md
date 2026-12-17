# 云端执行手册（正式重跑，R5 修订）

本手册把 `results/audit/CLOUD_ENGINEERING_REVIEW.md` 与本地复审（R5）的结论转化为强制操作程序。
任何偏离本文档的执行方式产出的结果**不得**进入正式报告。

## 0. 核心戒律

1. **失败永远不得写成完成。** `ALL_DONE` 只由编排器在全部步骤退出码为 0、声明产物齐备且独立交付验证通过后写入。任何人工补写 `ALL_DONE` 的行为等同于伪造实验记录。
2. **产物不可变。** 声明产物在步骤开始前已存在 = 步骤不可能是其生产者 = 拒绝执行。产物时间戳必须落在步骤自身窗口内。失败步骤的半成品一律隔离（quarantine），不得留在正式位置。
3. **任务状态、产物状态、电源状态是三件事。** 实例关机不意味着成功；进程退出不意味着产物完整；产物存在不意味着来源正确。
4. **一套正式版本。** `weights/prmpnn/`、`results/benchmark/`、`results/experiments/`、`results/baselines/` 只由本次验证过的流水线产生。历史归档整体在 `archive/historical/`，只读，禁止补缺。
5. **单卡串行。** 编排器默认串行执行。未经书面论证不得并行起多个训练或评估进程。

## 1. 部署

```bash
cd ~
git clone <repo> PRMPNN            # 或 git fetch + 核对
cd PRMPNN
git rev-parse HEAD                 # 必须等于批准的本地提交哈希，逐字符核对
git status --porcelain             # 必须为空输出；任何本地修改先调查原因
ls weights/prmpnn results/benchmark 2>&1   # 必须不存在：正式路径在干净检出中为空
```

- **禁止** 用本地目录直接覆盖云端仓库或反向覆盖；唯一的同步机制是 git 提交。
- 历史归档位于 `archive/historical/` 属正常——它们是只读审计对象，不在正式路径上。
- 数据集按既有方式单独传输，校验文件数量与总字节数。
- 入口自检（全部必须打印 usage 而非 ImportError）：

```bash
for m in training.train evaluation.evaluate_prmpnn training.selector \
         evaluation.evaluate_baselines experiments.ablation_study \
         experiments.alternating_hybrid experiments.iteration_dynamics \
         experiments.biophysics_localization experiments.robustness_pareto_decoys \
         experiments.case_studies experiments.data_efficiency \
         evaluation.evaluate_af3_cofolding evaluation.final_report; do
  python -m $m --help > /dev/null || echo "ENTRY BROKEN: $m"
done
```

  **所有程序只以 `python -m` 模块形式启动**——脚本路径启动会在导入阶段失败（包内相对导入）。

## 2. 资源核算（启动前）

```bash
cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes
```

- `configs/default.json` 当前 `train_context_budget_gib=32`、`val=2`：32+2+10 GiB 余量 = 44 ≤ 45 GiB 容器上限。训练入口硬性拒绝超预算配置。
- 预算只影响缓存命中率（速度），不影响正确性。命中率事后从 `training_summary.json` 的 `cache` 块复核（hits/misses/resident）。
- `df -h` 检查磁盘；评估分片 `timing` 块（read/encode/inference/scoring/total）事后解释验证耗时构成。

## 3. 编排执行

```bash
RUN=results/cloud_runs/run_001
python -m cloud.orchestrator \
  --plan cloud/plan_full_rerun.json \
  --workdir ~/PRMPNN \
  --ledger $RUN/ledger.jsonl \
  --verifier "python -m cloud.verify_delivery --root ~/PRMPNN --ledger ~/PRMPNN/$RUN/ledger.jsonl --not-before $(date +%s)"
```

- 台账 JSONL 逐条记录：步骤、命令、起止、退出码、产物 sha256。进程未启动（spawn error）、非零退出、产物缺失/为空/超前于步骤各自留下可区分记录。
- 失败 → `FAILED` 标记 + 现场保留 + 半成品隔离。**先调查再清理**。
- 运行目录一次性使用；`FAILED` 目录只能以 `--resume` 重新进入（见第 5 节）。

## 4. 断点恢复（AF3 等外部依赖场景）

流水线在 `af3_cofolding` 步骤会因外部折叠输入未就位而失败——这是**设计行为**：

1. 完成折叠提交与下载，把产物布置到 `results/af3/outputs/`；
2. 重新进入同一运行目录：

```bash
python -m cloud.orchestrator --plan cloud/plan_full_rerun.json \
  --workdir ~/PRMPNN --ledger $RUN/ledger.jsonl --resume \
  --verifier "python -m cloud.verify_delivery --root ~/PRMPNN --ledger ~/PRMPNN/$RUN/ledger.jsonl"
```

- `--resume` 只跳过**台账成功记录且产物哈希与磁盘字节逐一相符**的步骤；任何篡改或缺失强制该步骤及其后续重跑。
- 上次的 `FAILED` 标记改名存档为 `FAILED.superseded`，历史不丢失。

## 5. 交付验证（成功标记的最后一道闸）

`cloud/verify_delivery.py` 独立复核：

1. 封印 sha256 与检查点文件字节一致；`conformers.pt` 存在且非平凡；
2. 训练摘要、TEST_SUMMARY、8 个实验文件、外部基线、时间外队列的溯源 sha256 全部等于封印值；
3. **split 纪律**：主表与实验文件必须声明 `test`，时间外队列必须声明 `external`；
4. TEST_SUMMARY 覆盖 205 复合物、明细非空、joint 双侧条件齐备；基线四组配对记录非空；证据级别显式声明；
5. 终报存在、非平凡且含必备章节；
6. `--not-before`：全部声明文件（含二进制权重与终报）mtime 早于运行开始即判陈旧；
7. `--ledger`：交付字节与生产时台账哈希逐一比对，事后替换必被检出。

空表（`{}`）、错划分、缺失明细、沿用旧文件、任务中断、写出失败——**任何一样都不能产出成功标记**。

## 6. AF3 子阶段（外部依赖）

1. 主基准封存后导出折叠 panel（native/prior/nampnn/prmpnn × interface/global 七条件）；
2. 人工提交 AlphaFold 服务器并下载结果到 `results/af3/outputs/`；
3. `--resume` 继续流水线。`ALL_DONE` 必须等 AF3 与终报完成——论文证据链不可分割交付。

## 7. 关机与归档

- 编排器自身**不关机**。`ALL_DONE` 出现、台账复核、产物 sha256 抽查三个动作完成后，操作员手动关机。
- 失败现场（`FAILED` + 台账 + step_logs + quarantine）先完整打包传回本地再决定是否关机。
- 归档清单逐项核对 sha256；**禁止**用 `archive/historical/` 或任何历史同名文件补齐缺失项。
- 平台账单以平台账单为准。

## 8. 已知边界

- 编排器防"失败被写成成功"，不防"命令本身写错"——`smoke_train` 是形式化兜底：它失败时正式训练不会启动。
- mtime 防陈旧依赖文件系统，不是密码学证据；真正的来源证据是 sha256 溯源链加台账哈希对照。
- 串行执行牺牲墙钟时间换可解释性；如确需并行，先论证内存总账再修改计划，并在台账中体现并发结构。
- 本地 Windows 无 cgroup，内存预算校验只在 Linux 容器激活。
