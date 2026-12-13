"""Align archived free-running predictions to the current benchmark rows."""
from dataclasses import replace
import argparse
import json
from pathlib import Path

from .metrics import paired_metrics, summary
from .evaluate_prmpnn import task_specs
from .readout_labels import load_labels
from data_pipeline.structures import read_complex
from data_pipeline.tasks import benchmark_seed, seed_for, task_for
from prmpnn import PriorsBundle
from training.build_cache import move_static
from prmpnn.inference import direct_prior

import torch
from data_pipeline.splits import SplitManifests


def align(paths, benchmark, components):
    expected = {(row["complex_id"],row["condition"],row["region"],row["seed"]): row
                for row in benchmark["records"]}
    by_model = {}
    for path in paths:
        payload = json.loads(path.read_text())
        models = payload["raw_records"]
        for model, source_rows in models.items():
            recorded = by_model.setdefault(model, {})
            for src in source_rows:
                condition = "|".join(src[k] for k in ("mask_mode","task","decode_policy")) + "/" + src["side"]
                for prefix, region, count_key in (("global","global","n_design"),("iface5A","interface_5A","n_iface5A"),("base_readout4A","base_readout_4A","n_base_readout4A")):
                    key = src["complex_id"], condition, region, src["seed"]
                    if key not in expected:
                        continue
                    reference = expected[key]
                    before, after = src.get(f"{prefix}_before_acc"), src.get(f"{prefix}_after_acc")
                    sites = src.get(count_key)
                    if (before is None or after is None or sites != reference["sites"] or
                            abs(before - reference["prior"]) > 1e-6):
                        raise ValueError(f"baseline protocol mismatch for {model} {key}")
                    if key in recorded:
                        raise ValueError(f"duplicate baseline row for {model} {key}")
                    recorded[key] = dict(reference, model=after, delta_pp=100*(after-before),
                                         repairs=src[f"{prefix}_repairs"], regressions=src[f"{prefix}_regressions"])
    result = {}
    for model, rows in by_model.items():
        conditions = {row["condition"] for row in rows.values()}
        coverage = {key for key in expected if key[1] in conditions}
        if not rows or coverage != set(rows):
            raise ValueError(f"incomplete reference coverage for {model}")
        result[model] = summary(rows.values(),components)
    return result



@torch.no_grad()
def recompute(root, manifests, split, device):
    from baselines.safe_rollout import ExternalBaselines

    priors=PriorsBundle.load(device)
    baseline=ExternalBaselines(root,device)
    labels=manifests.interface_labels(split)
    readout=load_labels(manifests,split)
    by_model={}
    ids=manifests.rows(split)
    for n,cid in enumerate(ids,1):
        s=read_complex(manifests.path(split,cid))
        audited, _=labels[cid]
        s=replace(s,interface=audited).to(device)
        base_mask=readout[cid].to(device)
        features=baseline.features(s)
        ctx=tuple(w.encode(polymer,s.id) for w,polymer in zip(
            (priors.protein,priors.rna),(s.protein,s.rna)))
        ctx=move_static(move_static(ctx,"cpu",compact=True),device,restore=True)
        for scope,name,policy,seed in task_specs():
            task=task_for(s,scope,name,policy,benchmark_seed(seed,cid,name,scope,policy))
            if task is None:
                continue
            reference=direct_prior(priors,s,task,ctx)
            for weights in ("retrained","official"):
                na, lig=baseline.predict(s,task,features,weights)
                for model, seq in ((f"NA-MPNN_{weights}",na),(f"LigandMPNN_{weights}",(lig,None))):
                    for i,side in enumerate(("protein","rna")):
                        if seq[i] is None:
                            continue
                        regions={"global":task.design[i],"interface_5A":task.design[i]&s.interface[i]}
                        if i==1:
                            regions["base_readout_4A"]=task.design[i]&base_mask
                        for region,mask in regions.items():
                            m=paired_metrics(s.targets[i],reference[i],seq[i],mask)
                            if m:
                                by_model.setdefault(model,[]).append(dict(m,complex_id=cid,
                                    condition=f"{scope}|{name}|{policy}/{side}",region=region,seed=seed))
        if n % 10 == 0 or n==len(ids):
            print(json.dumps({"split":split,"external_done":n,"total":len(ids)}),flush=True)
    components=manifests.components()
    return {name:summary(rows,components) for name,rows in by_model.items()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--references", type=Path, nargs="+")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text())
    checkpoint = Path(benchmark["checkpoint"])
    test = benchmark["split"] == "test"
    manifests=SplitManifests(args.root,checkpoint if test else None)
    if args.references:
        result=align(args.references,benchmark,manifests.components())
    else:
        result=recompute(args.root,manifests,benchmark["split"],
                         "cuda" if torch.cuda.is_available() else "cpu")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    partial=args.output.with_suffix(".partial")
    partial.write_text(json.dumps({"split":benchmark["split"],"input_mode":"backbone_only","models":result},indent=2))
    partial.replace(args.output)


if __name__ == "__main__":
    main()
