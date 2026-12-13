"""Evaluate neutral-backbone coordinate noise and temperature diversity."""
from dataclasses import replace
from itertools import combinations

import torch

from prmpnn import design_complex
from prmpnn.inference import direct_prior
from data_pipeline.tasks import seed_for
from evaluation.metrics import paired_metrics
from . import contexts, setup, write


def jitter(polymer, sigma, generator):
    noise = torch.randn(polymer.coords.shape,device=polymer.coords.device,generator=generator)
    return replace(polymer,coords=torch.where(polymer.atom_mask[...,None],polymer.coords+sigma*noise,0))


@torch.no_grad()
def main():
    args,model,priors,examples=setup(__doc__)
    rows=[]
    for s,t in examples():
        ctx=contexts(priors,s)
        fields=model.fields(s)
        prior=direct_prior(priors,s,t,ctx)
        generator=torch.Generator(device=s.protein.coords.device).manual_seed(seed_for(s.id,"noise"))
        values=[]
        for sigma in (0.,.15,.35,.6):
            target=s if sigma==0 else replace(s,protein=jitter(s.protein,sigma,generator),
                                              rna=jitter(s.rna,sigma,generator))
            c=ctx if sigma==0 else contexts(priors,target)
            f=fields if sigma==0 else model.fields(target)
            out=design_complex(model,priors,target,t,contexts=c,fields=f)
            b=prior if sigma==0 else direct_prior(priors,target,t,c)
            values.append(dict(sigma=sigma,metrics=[paired_metrics(s.targets[i],b[i],out[i],t.design[i]&s.interface[i])
                                                    for i in (0,1)]))
        temperature=[]
        for temp in (.15,.45,.8,1.2):
            draws=[design_complex(model,priors,s,t,temperature=temp,seed=seed_for(s.id,trial),contexts=ctx,fields=fields)
                   for trial in range(4)]
            sides=[]
            for i in (0,1):
                mask=t.design[i]&s.interface[i]
                if not mask.any():
                    sides.append(None)
                    continue
                recovery=[float((seq[i][mask]==s.targets[i][mask]).float().mean()) for seq in draws]
                diversity=[float((a[i][mask]!=b[i][mask]).float().mean()) for a,b in combinations(draws,2)]
                sides.append(dict(recovery=sum(recovery)/len(recovery),diversity=sum(diversity)/len(diversity)))
            temperature.append(dict(temperature=temp,protein=sides[0],rna=sides[1]))
        rows.append(dict(complex_id=s.id,coordinate_noise=values,temperature=temperature))
    frontiers={}
    for side in ("protein","rna"):
        points=[]
        for i in range(4):
            pool=[r["temperature"][i][side] for r in rows if r["temperature"][i][side] is not None]
            if pool:
                points.append(dict(temperature=rows[0]["temperature"][i]["temperature"],complexes=len(pool),
                                   **{k:sum(p[k] for p in pool)/len(pool) for k in ("recovery","diversity")}))
        frontiers[side]=[p for p in points if not any(
            q["recovery"]>=p["recovery"] and q["diversity"]>=p["diversity"] and
            (q["recovery"]>p["recovery"] or q["diversity"]>p["diversity"]) for q in points)]
    write(args,rows,temperature_pareto=frontiers)


if __name__=="__main__":
    main()
