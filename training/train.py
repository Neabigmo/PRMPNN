"""Train one candidate on Train-1641. Candidate selection is separate."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import torch

from data_pipeline.splits import SplitManifests
from data_pipeline.structures import read_complex
from evaluation.evaluate_prmpnn import evaluate, save_model
from prmpnn import PRMPNN, PriorsBundle
from prmpnn.inference import decode, pin, prepare
from prmpnn.model import ModelOptions
from prmpnn.physics import ACTIVE_GATE, FEATURE_COUNT, GEOMETRY_COUNT, features
from .build_cache import EncodedContexts, StaticInputs, load_library
from .trainer import draw_task, optimization_step
from .selector import branch_scores, validation_score


def digest(priors):
    sha = hashlib.sha256()
    for wrapper in (priors.protein, priors.rna):
        for param in wrapper.prior.model.parameters():
            sha.update(param.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


@torch.no_grad()
def calibrate(model, priors, contexts, root, ids, device, static):
    squares = [torch.zeros(1,FEATURE_COUNT,device=device) for _ in range(2)]
    counts = [0,0]
    geom_sq = torch.zeros(2,1,GEOMETRY_COUNT,device=device)
    geom_count = [0,0]
    for cid in random.Random(3367).sample(ids,min(32,len(ids))):
        if cid not in static.structures:
            static.structures[cid]=read_complex(root/"data/complexes/train"/f"{cid}.pt")
        s=static.structures[cid].to(device)
        task=draw_task(s,random.Random(cid))
        ctx,fields=static.get(s,model)
        p=prepare(model,priors,s,task,ctx,fields)
        q=tuple(pin(p.tokens[i],p.visible[i],decode(p,i,p.tokens[i],p.visible[i]).softmax(-1)) for i in (0,1))
        for i,field in enumerate(p.fields):
            geom = field.geometry[field.gate>ACTIVE_GATE]
            geom_sq[i] += geom.square().sum(0)
            geom_count[i] += len(geom)
            for ix in torch.where(field.gate>ACTIVE_GATE)[0].split(12):
                if not len(ix):
                    continue
                raw=features(field,p.fields[1-i],q[i],q[1-i],ix)
                valid=field.conformer_ok[ix]
                squares[i] += (raw.square()*valid[...,None]).sum((0,1,2))
                counts[i] += int(valid.sum())
    for i,adapter in enumerate(model.adapters):
        adapter.geom_scale.copy_((geom_sq[i]/max(geom_count[i],1)).sqrt().clamp_min(.05))
    for adapter, sum_sq, count in zip(model.adapters,squares,counts):
        if count==0:
            raise RuntimeError("no valid training conformer features")
        adapter.fit_scale((sum_sq/count).sqrt())



def assemble(best, output):
    protein=torch.load(best["protein"]["path"],map_location="cpu",weights_only=True)
    rna=torch.load(best["rna"]["path"],map_location="cpu",weights_only=True)
    for key,value in rna["state"].items():
        if key.startswith("adapters.1."):
            protein["state"][key]=value
    temporary=output.with_suffix(".partial")
    torch.save(protein,temporary)
    temporary.replace(output)


STATIC_TRAIN = None
STATIC_VAL = None

def main():
    global STATIC_TRAIN, STATIC_VAL
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--mode",choices=("M1","M2","M3"),required=True)
    parser.add_argument("--separate",action="store_true",help="Use the selected separate trunk for M3")
    parser.add_argument("--epochs",type=int,default=6)
    parser.add_argument("--stop-after-epoch",type=int)
    parser.add_argument("--validation-count",type=int,default=0)
    parser.add_argument("--validation-dir",type=Path)
    parser.add_argument("--limit-train",type=int,help="Train-only smoke run; disables candidate ranking")
    parser.add_argument("--seed",type=int,default=20261211)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.limit_train is None and (args.epochs not in (6,8) or args.validation_dir is None):
        parser.error("formal training requires 6 or 8 epochs and a validation directory")
    start=time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device=torch.device("cuda")
    torch.manual_seed(args.seed)
    ids=SplitManifests(args.root).rows("train")
    if args.limit_train is not None:
        if args.limit_train < 1:
            parser.error("--limit-train must be positive")
        ids=ids[:args.limit_train]
    opts=ModelOptions(shared=args.mode!="M1" and not args.separate,
                      site_steps=2 if args.mode=="M3" else 0,
                      rounds=2 if args.mode=="M3" else 0,
                      refine_sweeps=1 if args.mode=="M3" else 0)
    conformers=load_library(args.root/"weights/prmpnn/conformers.pt",device)
    model=PRMPNN(conformers,opts).to(device)
    priors=PriorsBundle.load(device)
    before=digest(priors)
    contexts=EncodedContexts(args.root/"cache/encoded",priors,device)
    rng=random.Random(args.seed)
    optimizer=torch.optim.AdamW([
        {"params":model.adapters[0].parameters(),"lr":.0009,"weight_decay":.02},
        {"params":model.adapters[1].parameters(),"lr":.00065,"weight_decay":.03},
    ])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=.00009)
    best = {}
    if STATIC_TRAIN is None:
        STATIC_TRAIN = StaticInputs(contexts,device)
        STATIC_VAL = StaticInputs(contexts,device,budget_gib=2)
    static,val_static=STATIC_TRAIN,STATIC_VAL
    static.contexts=val_static.contexts=contexts
    progress = args.output.with_suffix(".progress.pt")
    first_epoch, position, order = 1, 0, None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["mode"] != args.mode or saved["options"] != vars(opts) or saved["seed"] != args.seed or saved["epochs"] != args.epochs:
            raise ValueError("saved training state does not match this candidate")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        best = saved["best"]
        rng.setstate(saved["rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        first_epoch, position, order = saved["epoch"], saved["position"], saved["order"]
    else:
        calibrate(model,priors,contexts,args.root,ids,device,static)
    print(json.dumps({"stage":"train","mode":args.mode,"complexes":len(ids),"parameters":model.parameter_count(),
                      "resume_epoch":first_epoch,"resume_position":position,
                      "seconds":time.monotonic()-start}),flush=True)
    def save_progress(epoch,position,order):
        partial=progress.with_suffix(".partial")
        torch.save({"mode":args.mode,"options":vars(opts),"seed":args.seed,"epochs":args.epochs,
                    "epoch":epoch,"position":position,"order":order,"model":model.state_dict(),
                    "optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"best":best,
                    "rng":rng.getstate(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state()},partial)
        partial.replace(progress)

    for epoch in range(first_epoch,args.epochs+1):
        epoch_start=time.monotonic()
        if order is None:
            order=ids[:]
            rng.shuffle(order)
        for n,cid in enumerate(order[position:],position+1):
            if cid not in static.structures:
                static.structures[cid]=read_complex(args.root/"data/complexes/train"/f"{cid}.pt")
            struct=static.structures[cid].to(device)
            ctx,fields=static.get(struct,model)
            task=draw_task(struct,rng)
            try:
                loss, grad, shifts=optimization_step(model,priors,struct,task,ctx,optimizer,rng,fields=fields)
            except Exception:
                print(json.dumps({"failed":cid,"epoch":epoch,"done":n-1}),flush=True)
                raise
            if n == 1 or n % 20 == 0 or n==len(order):
                print(json.dumps({"epoch":epoch,"done":n,"loss":loss,"gradient":grad,"shift_by_round":shifts,
                                  "peak_mib":torch.cuda.max_memory_allocated()/2**20,"seconds":time.monotonic()-start}),flush=True)
            if n % 100 == 0:
                save_progress(epoch,n,order)
        position, order = 0, None
        print(json.dumps({"epoch":epoch,"train_seconds":time.monotonic()-epoch_start,"cache_count":len(static.encoded),"cache_gib":sum(static.bytes)/2**30,"cache_hits":static.hits,"cache_misses":static.misses,"container_gib":int(Path("/sys/fs/cgroup/memory.current").read_text())/2**30}),flush=True)
        scheduler.step()
        if args.limit_train is None and epoch % 2 == 0:
            path=args.output.with_stem(args.output.stem+f"_epoch{epoch}")
            save_model(model,path)
            del struct, ctx, task
            torch.cuda.empty_cache()
            out=args.validation_dir/f"epoch_{epoch}.json"
            data=evaluate(args.root,"val",path,(0,1),out,device,count=args.validation_count,static=val_static)
            rank=validation_score(data["summary"])
            print(json.dumps({"epoch":epoch,"validation_score":rank,"val_complexes":len(data["cids"]),
                              "lr":scheduler.get_last_lr()}),flush=True)
            for side,score in branch_scores(data["summary"]).items():
                if side not in best or tuple(score)>tuple(best[side]["score"]):
                    best[side]={"path":str(path),"score":score,"epoch":epoch}
            if args.stop_after_epoch==epoch:
                assembled=args.output.with_stem(args.output.stem+"_assembled_pilot")
                assemble(best,assembled)
                evaluate(args.root,"val",assembled,(0,1),args.validation_dir/"assembled_pilot.json",
                         device,count=args.validation_count,static=val_static)
        save_progress(epoch+1,0,None)
        if args.stop_after_epoch == epoch:
            if digest(priors)!=before:
                raise RuntimeError("frozen prior changed")
            print(json.dumps({"pilot_completed_epoch":epoch}),flush=True)
            return
    if args.limit_train is not None:
        save_model(model,args.output)
    elif best:
        assembled=args.output.with_stem(args.output.stem+"_assembled")
        assemble(best,assembled)
        trials=[]
        for epoch in (2,4,6):
            checkpoint=args.output.with_stem(args.output.stem+f"_epoch{epoch}")
            report=args.validation_dir/f"epoch_{epoch}.json"
            data=json.loads(report.read_text())
            trials.append((validation_score(data["summary"]),checkpoint,report,data))
        report=args.validation_dir/"assembled_final.json"
        if best["protein"]["path"]==best["rna"]["path"]:
            source_report=args.validation_dir/f"epoch_{best['protein']['epoch']}.json"
            data=json.loads(source_report.read_text())
            data["checkpoint"]=str(assembled)
            data["execution"]="Reused full validation of the identical whole-epoch checkpoint"
            report.write_text(json.dumps(data,indent=2))
            source_plain=source_report.with_stem(source_report.stem+"_no_refine")
            if args.mode=="M3" and source_plain.exists():
                plain_data=json.loads(source_plain.read_text())
                plain_data["checkpoint"]=str(assembled.with_stem(assembled.stem+"_no_refine"))
                plain_data["execution"]="Reused full validation of the identical refinement-disabled checkpoint"
                report.with_stem(report.stem+"_no_refine").write_text(json.dumps(plain_data,indent=2))
            print(json.dumps({"assembled_reuses_epoch":best["protein"]["epoch"]}),flush=True)
        else:
            data=evaluate(args.root,"val",assembled,(0,1),report,device,static=val_static)
        trials.append((validation_score(data["summary"]),assembled,report,data))
        if args.mode=="M3":
            for _,checkpoint,report,_ in list(trials):
                payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
                payload["options"]["refine_sweeps"]=0
                plain=checkpoint.with_stem(checkpoint.stem+"_no_refine")
                torch.save(payload,plain)
                report=report.with_stem(report.stem+"_no_refine")
                if report.exists():
                    data=json.loads(report.read_text())
                    if data["split"]!="val" or len(data["cids"])!=205 or data["checkpoint"]!=str(plain):
                        raise ValueError("invalid paired refinement evaluation")
                else:
                    data=evaluate(args.root,"val",plain,(0,1),report,device,static=val_static)
                trials.append((validation_score(data["summary"]),plain,report,data))
        winner=max(trials,key=lambda x:x[0])
        shutil.copyfile(winner[1],args.output)
        data=winner[3]
        data["checkpoint"]=str(args.output)
        data["source_count"]=len(data["cids"])
        (args.validation_dir.parent/"validation.json").write_text(json.dumps(data,indent=2))
        (args.validation_dir/"best_epoch.json").write_text(json.dumps({"branches":best,"selected":str(winner[1]),
            "trials":[{"checkpoint":str(x[1]),"evaluation":str(x[2]),"score":x[0]} for x in trials]},indent=2))
    else:
        raise ValueError("no validated epoch was selected")
    if digest(priors)!=before:
        raise RuntimeError("frozen prior changed")
    progress.unlink(missing_ok=True)
    print(json.dumps({"done":str(args.output),"seconds":time.monotonic()-start}),flush=True)


if __name__=="__main__":
    main()
