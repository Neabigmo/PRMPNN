"""Compare the trained trunks, separate output heads, and iteration depth."""
from dataclasses import replace
from pathlib import Path

import torch

from evaluation.evaluate_prmpnn import load_model
from prmpnn import design_complex
from prmpnn.inference import direct_prior
from evaluation.metrics import paired_metrics, summary
from data_pipeline.splits import SplitManifests
from . import contexts, setup, write


@torch.no_grad()
def main():
    args, final, priors, examples = setup(__doc__, (
        ("--separate", {"type":Path,"required":True}),
        ("--shared", {"type":Path,"required":True}),
        ("--iterative", {"type":Path,"required":True}),
    ))
    device=next(final.parameters()).device
    separate=load_model(args.separate,device)
    shared=load_model(args.shared,device)
    iterative=load_model(args.iterative,device)
    options=iterative.options
    parameters=[head.weight for a in iterative.adapters for head in (a.node_head,a.logit_head)]
    node_bias=[a.node_head.bias for a in iterative.adapters]
    baseline_parameters=[v.clone() for v in parameters+node_bias]
    settings={"separate":(separate,separate.options), "shared":(shared,shared.options),
              "iterative":(iterative,iterative.options), "final":(final,final.options)}
    settings.update({f"rounds_{r}": (iterative,replace(options,rounds=r,refine_sweeps=0))
                     for r in range(4)})
    settings.update({name:(iterative,options) for name in ("head_hidden_only","head_logit_only")})
    settings["with_pair_refinement"]=(iterative,replace(options,refine_sweeps=1))
    settings["without_pair_refinement"]=(iterative,replace(options,refine_sweeps=0))
    rows=[]
    for s,task in examples():
        ctx=contexts(priors,s)
        prior=direct_prior(priors,s,task,ctx)
        fields=final.fields(s)
        for name,(model, opts) in settings.items():
            iterative.options=options
            for dest,src in zip(parameters+node_bias,baseline_parameters):
                dest.copy_(src)
            if name=="head_hidden_only":
                for head in parameters[1::2]:
                    head.zero_()
            elif name=="head_logit_only":
                for head in parameters[::2]+node_bias:
                    head.zero_()
            model.options=opts
            details={}
            prediction=design_complex(model,priors,s,task,contexts=ctx,fields=fields,diagnostics=details)
            for side,polymer in enumerate(("protein","rna")):
                metrics=paired_metrics(s.targets[side],prior[side],prediction[side],task.design[side]&s.interface[side])
                if metrics:
                    rows.append(dict(metrics,complex_id=s.id,condition=f"{name}/{polymer}",seed=20261190,
                                     region="interface_5A",accepted_blocks=details["accepted_blocks"]))
    splits=SplitManifests(args.root,args.checkpoint if args.split=="test" else None)
    write(args,rows,summary=summary(rows,splits.components()))


if __name__=="__main__":
    main()
