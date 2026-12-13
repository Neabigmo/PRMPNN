"""Score native versus altered fixed-partner context at the same neutral backbone."""
from dataclasses import replace

import torch

from data_pipeline.tasks import seed_for
from prmpnn.chemistry import PROTEIN_ALPHABET
from prmpnn.inference import initialize, prepare
from . import contexts, setup, write


@torch.no_grad()
def main():
    args,model,priors,examples=setup(__doc__)
    rows=[]
    swap=torch.tensor([PROTEIN_ALPHABET.index(dict(D="K",E="R",K="D",R="E").get(x,x))
                       for x in PROTEIN_ALPHABET],device=next(model.parameters()).device)
    for s,t in examples(policy="rna_first",name="rna_only"):
        p,r=s.targets
        ctx=contexts(priors,s)
        fields=model.fields(s)
        inds=torch.where(s.interface[0])[0]
        if len(inds)<2 or not (t.design[1]&s.interface[1]).any():
            continue
        rng=torch.Generator(device=p.device).manual_seed(seed_for(s.id,"composition-preserving"))
        perm=inds[torch.randperm(len(inds),device=p.device,generator=rng)]
        shuffle=p.index_copy(0,inds,p[perm])
        reverse=p.index_copy(0,inds,swap[p[inds]])
        scores={}
        for name, partner in (("native",p),("charge_reverse",reverse),("composition_shuffle",shuffle),("partner_blind",p)):
            trial=replace(s,targets=(partner,r))
            prepared=prepare(model,priors,trial,t,ctx,fields)
            visible=prepared.visible if name!="partner_blind" else (torch.zeros_like(p,dtype=torch.bool),prepared.visible[1])
            logits=initialize(model,prepared,visible=visible).logits[1]
            mask=t.design[1]&s.interface[1]
            ll=logits[mask].log_softmax(-1).gather(1,r[mask,None])[...,0]
            scores[name]=float(ll.mean())
        rows.append(dict(complex_id=s.id,scores=scores,charge_changed=int((reverse!=p).sum()),
                         shuffle_changed=int((shuffle!=p).sum())))
    wins={key:sum(x["scores"]["native"]>x["scores"][key] for x in rows)
          for key in ("charge_reverse","composition_shuffle","partner_blind")}
    write(args,rows,native_wins=wins)


if __name__=="__main__":
    main()
