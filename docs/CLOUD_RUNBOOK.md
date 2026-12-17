# 云端执行手册（正式重跑）

本手册把 `results/audit/CLOUD_ENGINEERING_REVIEW.md` 的六项审查结论转化为强制操作程序。
任何偏离本文档的执行方式产出的结果**不得**进入正式报告。

## 0. 核心戒律

1. **失败永远不得写成完成。** `ALL_DONE` 只由编排器在全部步骤退出码为 0 且独立交付验证通过后写入。任何人工补写 `ALL_DONE` 的行为等同于伪造实验记录。
2. **任务状态、产物状态、电源状态是三件事。** 实例关机不意味着成功；进程退出不意味着产物完整；产物存在不意味着来源正确。
3. **一套正式版本。** 云端只保留一套权重（`weights/prmpnn/`）、一套基准结果（`results/benchmark/`）、一份终报。历史归档只许整体移出仓库，禁止逐文件补缺。
4. **单卡串行。** 编排器默认串行执行。未经书面论证不得并行起多个训练或评估进程。

## 1. 部署

```bash
# 云端实例（AutoDL）首次部署
cd ~
git clone <repo> PRMPNN            # 或 git fetch + 核对
cd PRMPNN
git rev-parse HEAD                 # 必须等于批准的本地提交哈希，逐字符核对
git status --porcelain             # 必须为空输出；任何本地修改先调查原因
```

- **禁止** 用本地目录直接覆盖云端仓库或反向覆盖；唯一的同步机制是 git 提交。
- 数据集（`data/` 或根目录结构文件）按既有方式单独传输，校验文件数量与总字节数。
- Python 环境按仓库依赖安装后，先跑 `python -m pytest tests/ -q --ignore=tests/test_reporting.py -k "not slow"` 的适用子集或至少 `tests/test_round3.py` 确认部署完整性。

## 2. 资源核算（启动前）

```bash
cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes
```

- `configs/default.json` 中 `train_context_budget_gib`（默认 35）+ `val_context_budget_gib`（默认 2）+ 10 GiB 余量**必须小于**容器内存上限。训练入口现在硬性拒绝超预算配置（OOM 即历史上退出码 137 的合理嫌疑）。
- 若容器上限 45 GiB：默认 35+2+10=47 超限——**必须在配置中把 `train_context_budget_gib` 降至 ≤33**，或接受更低的缓存命中率换取进程存活。缓存命中率下降只影响速度，不影响正确性（缓存是记忆化，不是近似）。
- 系统盘与数据盘写入前检查 `df -h`：评估分片、编码缓存与归档都需要空间；磁盘写满在中断场景中同样表现为"成功标记下的空产物"。

## 3. 编排执行

```bash
python cloud/orchestrator.py \
  --plan cloud/plan_full_rerun.json \
  --workdir ~/PRMPNN \
  --ledger results/cloud_runs/run_001/ledger.jsonl \
  --verifier "python cloud/verify_delivery.py --root ~/PRMPNN"
```

- 每个步骤的退出码、耗时、产物 sha256 逐条写入 JSONL 台账；进程被杀（137）、写盘失败、产物缺失各自留下可区分记录。
- 任一步失败：写 `FAILED` 标记、保留现场、后续步骤不启动。**先调查再清理**，禁止直接重跑覆盖。
- 每个运行目录只用一次（`run_001`、`run_002`……）；目录里已有终态标记时编排器拒绝复用。
- `smoke_train` 先于一切：小 subset 端到端冒烟失败时不得启动正式训练。

## 4. 计时与性能观测

- 评估分片输出现在携带 `timing` 块：`read_s`（结构读取）、`encode_s`（上下文编码/缓存搬运）、`inference_s`（逐任务推理）、`total_s`。合并后对照分析排队/计算/写盘的瓶颈归属——173 分钟验证那种事必须能解释。
- 训练摘要记录缓存命中率（`cache_count`/`cache_gib`）；命中率过低说明预算配置与内存不匹配，调整预算而不是加并发。

## 5. 交付验证（成功标记的最后一道闸）

`cloud/verify_delivery.py` 独立复核：

1. 封印 sha256 与检查点文件字节一致；
2. 训练摘要、TEST_SUMMARY、8 个实验文件、外部基线的溯源 sha256 全部等于封印值；
3. TEST_SUMMARY 覆盖 205 复合物、携带明细记录与 joint 双侧条件；
4. 基线配对证据级别显式声明（`content_fingerprint` 或 `scalar_legacy` 警告）；
5. 终报存在且非平凡；
6. 可选 `--not-before <ts>`：任何产物时间戳早于运行开始即判为历史残留。

验证不通过 → 无 `ALL_DONE` → 不得下载归档、不得写论文数字。

## 6. AF3 子阶段（外部依赖）

AF3 折叠发生在 AlphaFold 服务器，不在编排器控制内：

1. 主基准封存后导出折叠 panel（native/prior/nampnn/prmpnn × interface/global 七条件）；
2. 人工提交折叠并下载结果到 `results/af3/outputs/`；
3. 编排器的 `af3_cofolding` 步骤只在输入齐备后才能成功。

折叠延迟阻塞核心交付时，可先完成其余步骤的调查分析，但 **`ALL_DONE` 仍须等 AF3 与终报完成**——论文所需的完整证据链不可分割交付。

## 7. 关机与归档

- 编排器自身**不关机**。`ALL_DONE` 出现、台账复核、产物 sha256 抽查三个动作完成后，操作员手动关机。
- 失败现场（`FAILED` + 台账 + step_logs）先完整打包传回本地再决定是否关机。
- 归档清单逐项核对 sha256，与台账中记录的产物哈希比对；**禁止**用历史同名文件补齐缺失项。
- 平台账单以平台账单为准；脚本返回成功不是停止计费的证据。

## 8. 已知边界

- 编排器防止"失败被写成成功"，但不防止"命令本身写错"——步骤命令在部署前已与各工具 argparse 逐字核对（2026-12 本仓库版本），任何代码改动后须重新核对计划文件。
- 时间戳防陈旧依赖文件系统 mtime，不是密码学证据；真正的来源证据仍是 sha256 溯源链。
- 串行执行牺牲墙钟时间换可解释性；如确需并行评估分片，先论证内存总账再修改计划，并在台账中体现并发结构。
