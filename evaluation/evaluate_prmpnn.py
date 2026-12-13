"""Evaluate a validation candidate or the selected final model."""
import argparse
from dataclasses import asdict, replace
import json
import random
import time
from pathlib import Path

import torch

from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from data_pipeline.tasks import seed_for, task_for
from prmpnn import PRMPNN, PriorsBundle, design_complex
from prmpnn.inference import direct_prior
from prmpnn.model import ModelOptions
from training.build_cache import EncodedContexts, load_library
from .metrics import paired_metrics, summary
from .readout_labels import load_labels


PRIMARY = (("protein_only","protein_first"), ("rna_only","rna_first"), ("joint","joint_random"))
EXTENDED = PRIMARY + (("joint","alternating"), ("joint","rna_first"))


def task_specs():
    for scope, settings, seeds in (
        ("global", PRIMARY, (20261190,)),
        ("interface_region", EXTENDED, (20261190,20261191,20261192)),
    ):
        for task, policy in settings:
            for seed in seeds:
                yield scope,task,policy,seed


def load_model(checkpoint, device):
    path = Path(checkpoint)
    data = torch.load(path,map_location=device,weights_only=True)
    library = load_library(path.parent/"conformers.pt",device)
    model = PRMPNN(library, ModelOptions(**data["options"])).to(device)
    model.load_state_dict(data["state"])
    return model.eval()


def save_model(model, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"options":asdict(model.options),"state":model.state_dict()},path)


def evaluate(root, split, checkpoint, source, out, device, count=0, allow_test=False, static=None):
    if split == "test" and (not allow_test or Path(checkpoint).name != "prmpnn_final.pt"):
        raise PermissionError("Test-205 requires the sealed final model and explicit unlock")
    manifests=SplitManifests(root, checkpoint if allow_test else None)
    cids=manifests.rows(split)
    if count:
        if split == "test":
            raise ValueError("partial Test-205 previews are disabled")
        cids=sorted(random.Random(20261211).sample(cids,min(count,len(cids))))
    shard_id,num_shards=source
    if not 0 <= shard_id < num_shards:
        raise ValueError("invalid shard index")
    assigned=cids[shard_id::num_shards]
    comp=manifests.components()
    audited = manifests.interface_labels(split)
    readout = load_labels(manifests, split)
    model=load_model(checkpoint,device)
    capture_initial=split=="val" and model.options.refine_sweeps>0
    initial_records=[]
    initial_checkpoint=Path(checkpoint).with_stem(Path(checkpoint).stem+"_no_refine")
    if capture_initial:
        saved_options=model.options
        model.options=replace(saved_options,refine_sweeps=0)
        save_model(model,initial_checkpoint)
        model.options=saved_options
    priors=PriorsBundle.load(device)
    cache=EncodedContexts(root/"cache/encoded",priors,device)
    started=time.monotonic()
    if static is not None and not hasattr(static,"references"):
        static.references={}
    records=[]
    diagnostics=[]
    skipped=0
    for i,cid in enumerate(assigned,1):
        if static is not None and cid in static.structures:
            structure=static.structures[cid]
        else:
            structure=read_complex(manifests.path(split,cid))
            if static is not None and split!="test":
                static.structures[cid]=structure
        labels, _ = audited[cid]
        structure=replace(structure, interface=labels).to(device)
        base_readout = readout[cid].to(device)
        if base_readout.shape != structure.targets[1].shape:
            raise ValueError(f"RNA scoring mask length mismatch: {cid}")
        if static is not None and split!="test":
            contexts,fields=static.get(structure,model)
        else:
            contexts=cache.get(structure,cached=(split!="test"))
            fields=model.fields(structure)
        for scope,task_name,policy,seed in task_specs():
            task=task_for(structure,scope,task_name,policy,seed_for("deep-phys-eval",seed,cid,task_name,scope,policy))
            if task is None:
                skipped+=1
                continue
            details={}
            initial=[] if capture_initial else None
            pred=design_complex(model,priors,structure,task,contexts=contexts,fields=fields,
                                diagnostics=details,initial_out=initial)
            diagnostics.append(dict(details,complex_id=cid,scope=scope,task=task_name,policy=policy,seed=seed))
            reference_key=(cid,scope,task_name,policy,seed)
            baseline=static.references.get(reference_key) if static is not None else None
            if baseline is None:
                baseline=direct_prior(priors,structure,task,contexts)
                if static is not None:
                    static.references[reference_key]=tuple(t.cpu() for t in baseline)
            else:
                baseline=tuple(t.to(device) for t in baseline)
            for side,name in enumerate(("protein","rna")):
                regions=[("global",task.design[side]),("interface_5A",task.design[side]&structure.interface[side])]
                if side==1:
                    regions.append(("base_readout_4A",task.design[side]&base_readout))
                for region,mask in regions:
                    row=paired_metrics(structure.targets[side],baseline[side],pred[side],mask)
                    if row:
                        records.append(dict(row,condition=f"{scope}|{task_name}|{policy}/{name}",
                                            complex_id=cid,seed=seed,region=region))
                    if capture_initial:
                        before_refinement=paired_metrics(structure.targets[side],baseline[side],initial[side],mask)
                        if before_refinement:
                            initial_records.append(dict(before_refinement,condition=f"{scope}|{task_name}|{policy}/{name}",
                                                        complex_id=cid,seed=seed,region=region))
        if i % 10 == 0 or i == len(assigned):
            print(json.dumps({"split":split,"shard":shard_id,"done":i,"total":len(assigned),"seconds":time.monotonic()-started}),flush=True)
    result={"split":split,"checkpoint":str(checkpoint),"atom_policy":"safe_only","source":list(source),
            "cids":assigned,"skip":skipped,"records":records,"summary":summary(records,comp),"diagnostics":diagnostics,
            "base_readout_labels_available":any(r["region"]=="base_readout_4A" for r in records)}
    out.parent.mkdir(parents=True,exist_ok=True)
    partial=out.with_suffix(".partial")
    partial.write_text(json.dumps(result,indent=2))
    partial.replace(out)
    if capture_initial:
        initial_diagnostics=[dict(row,accepted_blocks=0,pair_changes=0,pair_attempts=0) for row in diagnostics]
        companion=dict(result,checkpoint=str(initial_checkpoint),records=initial_records,
                       summary=summary(initial_records,comp),diagnostics=initial_diagnostics,
                       execution="Shared causal decode; recorded before pair refinement")
        companion_path=out.with_stem(out.stem+"_no_refine")
        temporary=companion_path.with_suffix(".partial")
        temporary.write_text(json.dumps(companion,indent=2))
        temporary.replace(companion_path)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path.cwd())
    p.add_argument("--split",choices=("val","test"),default="val")
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--count",type=int,default=0)
    p.add_argument("--shard-id",type=int,default=0)
    p.add_argument("--num-shards",type=int,default=1)
    p.add_argument("--unlock-test-final",action="store_true")
    args=p.parse_args()
    with torch.no_grad():
        evaluate(args.root,args.split,args.checkpoint,(args.shard_id,args.num_shards),args.output,
                 "cuda" if torch.cuda.is_available() else "cpu",args.count,args.unlock_test_final)


if __name__=="__main__":
    main()
