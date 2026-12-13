"""Compare completed validation candidates to the historical restricted protocol."""
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from data_pipeline.splits import SplitManifests


def write(path, result):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(path)


RNA_ANCHORS = (
    "global|joint|joint_random/rna",
    "interface_region|joint|joint_random/rna",
    "interface_region|joint|alternating/rna",
    "interface_region|joint|rna_first/rna",
)


def rna_mean_interval(records, components, conditions):
    positions = {name: i for i,name in enumerate(conditions)}
    by_complex = defaultdict(list)
    for row in records:
        if row["region"] == "interface_5A" and row["condition"] in positions:
            by_complex[row["complex_id"],row["condition"]].append(row["delta_pp"])
    by_cluster = defaultdict(lambda: np.zeros((2,len(conditions))))
    for (cid,condition),values in by_complex.items():
        i = positions[condition]
        pair = by_cluster[components[cid]]
        pair[0,i] += np.mean(values)
        pair[1,i] += 1
    values = np.stack(list(by_cluster.values()))
    totals = values.sum(0)
    if not (totals[1] > 0).all():
        raise ValueError("missing RNA validation conditions")
    sample = np.random.default_rng(20261111).integers(0,len(values),(10000,len(values)))
    totals_draw = values[sample].sum(axis=1)
    valid = (totals_draw[:,1] > 0).all(-1)
    draws = (totals_draw[valid,0] / totals_draw[valid,1]).mean(-1)
    return {"mean_pp": float((totals[0] / totals[1]).mean()),
            "ci95_pp": np.quantile(draws,[.025,.975]).tolist()}


def passes_validation(rows, mean):
    """Stop only for statistically clear, material Val degradation."""
    rna=[v for k,v in rows.items() if k.endswith('/rna')]
    protein=[v for k,v in rows.items() if k.startswith('interface_region|') and k.endswith('/protein')]
    if len(rna)!=6 or len(protein)!=4 or len(rows)!=12:
        raise ValueError('incomplete 12-condition validation')
    severe=(mean['ci95_pp'][1]<0 or sum(v['delta_pp'] for v in protein)/4<=0
            or any(v['delta_pp'] < -3 and v['ci95_pp'][1]<0 for v in rows.values()))
    return not severe


def paired_difference(left,right,components):
    def values(data):
        groups=defaultdict(list)
        for r in data['records']:
            if r['region']=='interface_5A':
                groups[r['complex_id'],r['condition']].append(r['delta_pp'])
        return {k:float(np.mean(v)) for k,v in groups.items()}
    a,b=values(left),values(right)
    if a.keys()!=b.keys(): raise ValueError('candidate evaluation support differs')
    records=[{'complex_id':cid,'condition':condition,'region':'interface_5A','delta_pp':a[cid,condition]-b[cid,condition]}
             for cid,condition in a]
    return rna_mean_interval(records,components,sorted({k[1] for k in a}))


def main(root, references, seal_checkpoint=False):
    val = root/"results/benchmark/validation"
    ranking = json.loads((val/"final_ranking.json").read_text())["ranked"]
    if len(ranking)!=3:
        raise RuntimeError("All three completed validation runs are required")
    legacy={}
    for f in references:
        d=json.loads(f.read_text())
        if d["split"]!="val" or d["atom_policy"]!="safe_only":
            raise ValueError("reference must use the same Val-205 protocol")
        legacy.update(d["summary"])
    components=SplitManifests(root).components()
    candidates=[]
    evaluations={}
    for item in ranking:
        d=json.loads(Path(item["evaluation"]).read_text())
        if d["split"]!="val" or d["source_count"]!=205:
            raise ValueError("candidate validation is incomplete")
        evaluations[item["checkpoint"]]=d
        rows={}
        for condition, old in legacy.items():
            stats=d["summary"][condition]["interface_5A"]
            rows[condition]=dict(stats, legacy_pp=old["iface5A_macro_pp"],
                                 legacy_prior=old["iface5A_before_acc_macro"]/100,
                                 prior_drift_pp=100*stats["prior_recovery"]-old["iface5A_before_acc_macro"],
                                 absolute_model_difference_pp=100*stats["model_recovery"]-old["iface5A_before_acc_macro"]-old["iface5A_macro_pp"])
        conditions = sorted(k for k in rows if k.endswith("/rna"))
        mean = rna_mean_interval(d["records"],components,conditions)
        candidates.append({"checkpoint":item["checkpoint"],"score":item["score"],
                           "comparisons":rows,"rna_mean":mean,"passed":passes_validation(rows,mean),
                           "mode":item.get("mode"),"mean_12_pp":sum(v["delta_pp"] for v in rows.values())/len(rows),
                           "target_met":mean["mean_pp"]>.934 and all(v["delta_pp"]>0 for k,v in rows.items() if k.endswith("/rna"))})
    eligible=[c for c in candidates if c["passed"]]
    if eligible:
        highest=max(eligible,key=lambda c:c["mean_12_pp"])
        equivalents=[]
        for candidate in eligible:
            interval=paired_difference(evaluations[candidate["checkpoint"]],evaluations[highest["checkpoint"]],components)
            candidate["difference_to_best_12"]=interval
            if interval["ci95_pp"][0]<=0<=interval["ci95_pp"][1] or interval["mean_pp"]>=0:
                equivalents.append(candidate)
        selected=max(equivalents,key=lambda c:{"M1":1,"M2":2,"M3":3}.get(c["mode"],0))
        candidates=[selected]+[c for c in candidates if c is not selected]
    write(val/"comparisons.json", {"split":"val","source_count":205,"candidates":candidates,
        "selection_rule":"Mean of 12 interface condition gains; prefer M3/M2 when paired cluster CI includes equality. Stop for significant negative RNA mean, nonpositive protein interface mean, or significant condition loss below -3 pp."})
    if not seal_checkpoint:
        print(json.dumps({"report":str(val/"comparisons.json"),
                          "qualified_candidates":sum(c["passed"] for c in candidates)}))
        return
    for candidate in candidates:
        if candidate["passed"]:
            source=Path(candidate["checkpoint"])
            target=root/"weights/prmpnn/prmpnn_final.pt"
            seal=target.with_suffix(".selection.json")
            digest=hashlib.sha256(source.read_bytes()).hexdigest()
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
                    raise RuntimeError("a different Test-205 checkpoint is already locked")
            else:
                target.hardlink_to(source)
            write(seal,{"split":"val","source_count":205,"sha256":digest,"score":candidate["score"],
                        "validation":candidate["comparisons"],"rna_mean":candidate["rna_mean"],"mode":candidate["mode"],"target_met":candidate["target_met"]})
            print(f"Locked {source.name}, {digest}")
            return
    print(json.dumps({"status":"validation criteria unmet","comparison":str(val/"comparisons.json")}))
    sys.exit(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("references",type=Path,nargs="+")
    parser.add_argument("--seal",action="store_true",help="Freeze only after reviewing the Val report")
    args=parser.parse_args()
    main(args.root,args.references,args.seal)
