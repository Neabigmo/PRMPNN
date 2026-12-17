"""Read archived JSON only. No torch, network, checkpoint loading or model execution."""
import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    "ablation_study": "消融",
    "alternating_hybrid": "交替混合",
    "iteration_dynamics": "迭代动态",
    "biophysics_localization": "生物物理",
    "robustness_pareto_decoys": "噪声、温度和诱饵",
    "data_efficiency": "数据效率与盲对照",
    "af3_cofolding": "AF3 配对",
    "case_studies": "案例",
}
SEEDS = (20261190, 20261191, 20261192)
RANDOM = "interface_region|joint|joint_random/"
PAIR = ("mask_fp", "prior_fp")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def inventory(root, external=None):
    yield "主基准", root / "archive/historical/results/benchmark/TEST_SUMMARY.json"
    yield "四组基线", root / "archive/historical/results/baselines/external.json"
    for key, label in EXPERIMENTS.items():
        yield label, root / "archive/historical/results/experiments" / (key + ".json")
    if external:
        yield "时间外队列", external


def declared_source(data, label, seal):
    key = "benchmark_checkpoint_sha256" if label == "四组基线" else "checkpoint_sha256"
    if not seal or not data.get(key):
        return "缺声明"
    return "声明相符" if data[key] == seal else "声明冲突"


def key(row):
    return row["complex_id"], row["condition"], row["seed"]


def coverage(data, population):
    """Every non-skipped design has a nonempty full-design score for each designed side."""
    full = [key(r) for r in data["records"] if r["region"] == "global"]
    seen = set(full)
    tasks = data.get("coverage") or {}
    observed = {k[0] for k in seen}
    gaps = population - observed
    problems = []
    if len(full) != len(seen):
        problems.append(f"global 重复行 {len(full)-len(seen)}")
    if gaps:
        problems.append(f"{len(gaps)} 例没有 global 评分")
    if observed - population:
        problems.append(f"{len(observed - population)} 例超出清单")
    if not tasks:
        problems.append("无逐任务台账，无法分辨跳过与漏报")
        return problems
    if set(tasks) != population:
        problems.append("台账样本与清单不符")
    expected = set()
    for cid, task in tasks.items():
        skips = task.get("skipped", [])
        known = set()
        for scope in ("global", "interface_region"):
            policies = [("protein_only", "protein_first"), ("rna_only", "rna_first"),
                        ("joint", "joint_random")]
            if scope == "interface_region":
                policies.extend([("joint", "alternating"), ("joint", "rna_first")])
            for name, policy in policies:
                spec = f"{scope}|{name}|{policy}"
                sides = ("protein", "rna") if name == "joint" else (name.split("_")[0],)
                for seed in SEEDS if spec + "/" == RANDOM else SEEDS[:1]:
                    known.add(f"{spec}|{seed}")
                    if f"{spec}|{seed}" not in skips:
                        expected.update((cid, f"{spec}/{side}", seed) for side in sides)
        if (any(s.startswith("global|") for s in skips) or not set(skips) <= known
                or len(skips) != len(set(skips)) or task.get("evaluated") != len(known)-len(skips)):
            problems.append(f"{cid} 的跳过清单或计数异常")
    if expected != seen:
        problems.append(f"按台账应有的 global 行缺 {len(expected-seen)}，多 {len(seen-expected)}")
    return problems


def paired_gap(reference, records):
    """Check all arms against the benchmark itself, including common omissions."""
    table = {}
    for row in records:
        if row["region"] != "interface_5A":
            continue
        k = key(row)
        if k in table:
            return "有重复键"
        table[k] = tuple(row.get(f) for f in PAIR)
    if not reference:
        return "无主基准参照"
    if table.keys() != reference.keys():
        return f"少 {len(reference.keys()-table.keys())} 行，多 {len(table.keys()-reference.keys())} 行"
    if any(not all(v) for v in table.values()) or any(not all(v) for v in reference.values()):
        return "缺位置或先验指纹"
    diff = sum(v != reference[k] for k, v in table.items())
    return f"{diff} 行与主基准指纹不同" if diff else "键和指纹相符"


def control_notes(bench, item, variant, policy):
    """Compare one historical control without attributing any new provenance."""
    def collect(source, prefix):
        result = {}
        for r in source.get("records", []):
            if (r["region"] != "interface_5A" or r["seed"] != SEEDS[0]
                    or not r["condition"].startswith(prefix + "/")):
                continue
            k = r["complex_id"], r["condition"].rsplit("/", 1)[1]
            if k in result:
                raise ValueError(f"对照键重复 {k}")
            result[k] = r
        return result

    main = collect(bench, "interface_region|joint|" + policy)
    other = collect(item, variant)
    if not main or not other:
        return "缺配对记录"
    common = main.keys() & other.keys()
    fields = ("prior", "model", "sites", "repairs", "regressions", "delta_pp")
    inconsistent = {k for k in common if any(main[k][f] != other[k][f] for f in fields)}
    changed_recovery = sum(main[k]["model"] != other[k]["model"] for k in inconsistent)
    fp = (*PAIR, "model_fp")
    incomplete = sum(any(not main[k].get(f) or not other[k].get(f) for f in fp) for k in common)
    changed = sum(any(main[k].get(f) and other[k].get(f) and main[k][f] != other[k][f]
                      for f in fp) for k in common)
    return (f"共有 {len(common)} 行，单边独有 {len(main.keys() ^ other.keys())} 行，"
            f"标量不同 {len(inconsistent)} 行（涉及 {len({k[0] for k in inconsistent})} 例，"
            f"其中模型恢复率不同 {changed_recovery} 行）。"
            f"指纹不全 {incomplete} 行，已知指纹冲突 {changed} 行")


def describe(data, population):
    rows = data.get("records", [])
    if not rows:
        return ["无主基准逐行数据，无法复算。"], {}
    grouped = defaultdict(lambda: defaultdict(list))
    seen = set()
    reference = {}
    for r in rows:
        if r["region"] != "interface_5A":
            continue
        cid, condition, seed = key(r)
        if (cid, condition, seed) in seen:
            raise ValueError("主基准出现重复评分键")
        seen.add((cid, condition, seed))
        delta = float(r["delta_pp"])
        if (not all(math.isfinite(x) for x in (delta, r["model"], r["prior"]))
                or abs(100 * (r["model"] - r["prior"]) - delta) > 1e-4
                or r["sites"] <= 0
                or abs(100 * (r["repairs"] - r["regressions"]) / r["sites"] - delta) > 1e-4):
            raise ValueError("主基准恢复率与差值不符")
        grouped[condition][cid].append(delta)
        if condition.startswith(RANDOM):
            reference[cid, condition.rsplit("|", 1)[1], seed] = tuple(r.get(f) for f in PAIR)
    notes = coverage(data, population)
    if len(grouped) != 12:
        notes.append(f"仅识别到 {len(grouped)} 个条件，预期 12 个")
    lines = ["；".join(notes) if notes else "任务台账与 global 行对应。区域评分资格未独立复原。",
             "", "按复合物等权，先在样本内平均顺序。这里只复算点估计，不重新做显著性检验。",
             "", "|设计条件及侧别|有效复合物|5 Å 增益（pp）|", "|---|---:|---:|"]
    for label, by_id in sorted(grouped.items()):
        value = mean(mean(v) for v in by_id.values())
        lines.append(f"|{label.replace('|', ' / ')}|{len(by_id)}|{value:+.3f}|")
    return lines, reference


def audit(root, external=None):
    seal = read(root / "archive/historical/weights/prmpnn/validation_seal.json").get("sha256")
    train = read(root / "archive/historical/weights/prmpnn/training_summary.json")
    population = set(read(root / "data/splits/splits.json")["test"])
    data = {}
    table = []
    notes = []
    for label, path in inventory(root, external):
        try:
            item = read(path)
            if not isinstance(item, dict):
                raise ValueError("顶层不是对象")
        except (OSError, ValueError) as exc:
            table.append(f"|{label}|无法读取|—|{type(exc).__name__}|")
            continue
        data[label] = item
        split = item.get("split", "未标注")
        if split != ("external" if label == "时间外队列" else "test"):
            notes.append(f"{label} 的数据集字段为「{split}」，需独立确认来源。")
        rows = item.get("records")
        count = len(rows) if isinstance(rows, list) else "—"
        table.append(f"|{label}|{split}|{count}|{declared_source(item, label, seal)}|")
    if not seal or train.get("checkpoint_sha256") != seal:
        notes.append("训练摘要与封存记录缺少一致的来源声明。")
    bench = data.get("主基准", {})
    if bench.get("split") == "test":
        summary, ref = describe(bench, population)
    else:
        summary, ref = ["缺少标记为 test 的主基准。"], {}
    if not data.get("四组基线", {}).get("paired_records"):
        notes.append("四组基线缺少 paired_records，无法验证逐位置配对。")
    for label, variant, policy in (("消融", "full_prmpnn", "joint_random"),
                                   ("交替混合", "prmpnn", "alternating")):
        item = data.get(label, {})
        if item.get("split") == bench.get("split") == "test":
            notes.append(f"{label}中的完整模型 · " + control_notes(bench, item, variant, policy))
    curve = data.get("数据效率与盲对照", {})
    studies = dict(curve.get("data_efficiency_curve", {}))
    studies["盲对照"] = curve.get("blind_control_meta", {})
    expected = ["train_10pct", "train_25pct", "train_50pct", "train_100pct", "盲对照"]
    for name in expected + sorted(studies.keys() - set(expected)):
        rows = studies.get(name, {}).get("records", [])
        detail = paired_gap(ref, rows) if rows else "无可比明细"
        notes.append(f"数据效率 {name} · {detail}")
    for label, field in (("生物物理", "pair_transitions"), ("噪声、温度和诱饵", "temperature")):
        rows = data.get(label, {}).get("records", [])
        count = sum(bool(r.get(field)) for r in rows)
        notes.append(f"{label} · {count}/{len(rows)} 条有非空 {field}。无合资格样本时允许为空。")
    af = data.get("AF3 配对", {}).get("records", [])
    components = {r["component_id"] for r in af if r.get("component_id") is not None}
    notes.append(f"AF3 · {len(af)} 例，记录中可识别 {len(components)} 个不同分量。权重声明不能证明折叠输入来源。")
    if external is None:
        notes.append("未指定时间外评估文件。四组基线的 external.json 不代表时间外队列。")
    else:
        cohort = data.get("时间外队列", {})
        ids = {json.loads(s)["complex_id"] for s in
               (root / "data/external/manifest.jsonl").read_text().splitlines() if s.strip()}
        notes.extend(coverage(cohort, ids) if cohort.get("records") else ["时间外队列缺少预测记录。"])
        notes.append("时间外队列单列，未并入 Test-205。")
    return "\n".join([
        "# PRMPNN 归档证据清点", "",
        "只读 JSON。声明比对仅检查已有元数据，不验证权重字节，不判定实验已经通过。"
        "旧文件缺字段时保留历史属性。记录数为顶层 records 长度，不能当作独立样本数。", "",
        "|归档项目|数据集|记录数|与封存记录比较|", "|---|---|---:|---|", *table, "",
        "## 分项核查", "", *(f"- {line}" for line in notes), "",
        "## 主基准描述统计", "", *summary, "",
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="Do not print the output path")
    parser.add_argument("--external", type=Path, help="Optional separate temporal cohort JSON")
    args = parser.parse_args()
    start = time.perf_counter()
    report = audit(ROOT, args.external)
    out = ROOT / "results/audit/R2_EVIDENCE.md"
    out.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=out.parent, suffix=".partial", delete=False) as tmp:
        tmp.write(report)
    Path(tmp.name).replace(out)
    if not args.quiet:
        print(f"{out}  ({time.perf_counter()-start:.2f}s)")


if __name__ == "__main__":
    main()
