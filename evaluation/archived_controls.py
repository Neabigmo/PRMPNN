"""Audit existing comparator records only. No inference, model selection or promotion."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

from evaluation.metrics import summary, cluster_ci, unique_predictions


def read(name):
    return Path(name).read_text(encoding="utf8")


def audit(folder):
    groups = {r["complex_id"]:r["component_id"] for r in csv.DictReader(
        read("data/splits/component_manifest.csv").splitlines()) if r["split"]=="test"}
    primary = json.loads(read("results/benchmark/TEST_SUMMARY.json"))["records"]
    region = "interface_5A"
    expected = {(r["complex_id"],r["condition"],r["seed"]):r for r in primary if r["region"]==region}
    hybrid = json.loads(read("results/experiments/alternating_hybrid.json"))["records"]
    archived = {(r["complex_id"],r["condition"],r["seed"]):r for r in hybrid}
    names = {"na_mpnn_retrained_same_data":"na_mpnn_retrained",
             "ligandmpnn_retrained_same_data_tierA_safe":"ligandmpnn_retrained",
             "alternating_ligandmpnn_nampnn_same_data":"alternating_same_data"}
    raw, problems, matches = defaultdict(list),Counter(), Counter()
    sources, differences = [], []
    for i in range(6):
        part = json.loads(read(folder / f"ext_base_shard{i}.json"))
        sh = part["shard"]
        if part["split"]!="test" or sh["index"]!=i or sh["count"]!=6:
            raise ValueError("Incorrect source")
        ids = set(sh["source_ids"][i::6])
        if len(ids) != part["n_complexes"] or set(sources)&ids:
            raise ValueError("Overlapping shards")
        sources.extend(ids)
        for method, values in part["raw_records"].items():
            for row in values:
                cid = row["complex_id"]
                if cid not in ids:
                    raise ValueError("Misplaced source")
                condition = "|".join(row[k] for k in ("mask_mode","task","decode_policy"))+"/"+row["side"]
                key = (cid,condition,row["seed"])
                if not row["n_iface5A"]:
                    continue
                ref = expected.get(key)
                if (ref is None or row["n_iface5A"]!=ref["sites"] or
                        abs(row["iface5A_before_acc"]-ref["prior"])>1e-6):
                    differences.append(dict(method=method,key=key, archived=[row["n_iface5A"],row["iface5A_before_acc"]],
                                            main=[ref["sites"],ref["prior"]] if ref else None))
                    problems[method]+=1
                    continue
                new = dict(ref, model=row["iface5A_after_acc"], repairs=row["iface5A_repairs"],
                           regressions=row["iface5A_regressions"],delta_pp=row["iface5A_delta_pp"])
                raw[method].append(new)
                if condition.startswith("interface_region|joint|alternating/") and row["seed"]==20261190:
                    old = archived[cid,names[method]+"/"+row["side"],row["seed"]]
                    same = all(new[k]==old[k] for k in ("prior","model","sites","repairs","regressions"))
                    if not same:
                        differences.append(dict(method=method,key=key, archived=[new["model"],new["repairs"],new["regressions"]],
                                                hybrid=[old["model"],old["repairs"],old["regressions"]]))
                    matches[method+("_equal" if same else "_different")]+=1
    if set(sources)!=set(groups):
        raise ValueError("Incomplete test population")
    controls = {}
    for method, rows in raw.items():
        actual = {(r["complex_id"],r["condition"],r["seed"]) for r in unique_predictions(rows)}
        required = {(r["complex_id"],r["condition"],r["seed"]) for r in unique_predictions(primary)
                    if r["region"]==region and (not method.startswith("ligand") or r["condition"].endswith("/protein"))
                    and (not method.startswith("alternating") or "|joint|" in r["condition"])}
        controls[method] = dict(unique=len(actual),missing=len(required-actual),extra=len(actual-required),
                                aligned_summary=summary(rows,groups))
    af3 = json.loads(read("results/experiments/af3_cofolding.json"))["records"]
    if len(af3)!=20 or len({groups[r["complex_id"]] for r in af3})!=20:
        raise ValueError("Unexpected AF3 cohort")
    structural = {}
    for scope in ("global","interface_region"):
        for metric in ("iptm","interface_irmsd"):
            values = {r["complex_id"]:r["conditions"]["prmpnn_"+scope][metric]-
                      r["conditions"]["prior_"+scope][metric] for r in af3}
            structural[scope+"_"+metric] = dict(model_minus_prior=cluster_ci(values,groups),
                improved=sum(v>0 if metric=="iptm" else v<0 for v in values.values()))
    points = json.loads(read("results/experiments/robustness_pareto_decoys.json"))["temperature_pareto_summary"]
    pareto = {}
    for side in ("protein","rna"):
        for metric in ("mean_acc","top8_acc"):
            coords = {model+"_"+temp:[v[side][metric],v[side]["diversity"]]
                      for temp,methods in points.items() for model,v in methods.items()}
            pareto[side+"_"+metric] = {k:v for k,v in coords.items() if not any(
                w[0]>=v[0] and w[1]>=v[1] and w!=v for w in coords.values())}
    return dict(status="Historical only. Unmatched rows are not pooled.",source_count=len(sources),
                differences=differences,unaligned=problems,hybrid=matches,controls=controls,af3=structural,
                pareto_from_rounded_summary=pareto)


if __name__=="__main__":
    result = audit(Path(sys.argv[1]))
    print(result["unaligned"],result["hybrid"],result["af3"])
    for k,v in result["controls"].items():
        print(k,v["unique"],v["missing"],v["extra"])
    Path("results/audit/controls.json").write_text(json.dumps(result,indent=2))

