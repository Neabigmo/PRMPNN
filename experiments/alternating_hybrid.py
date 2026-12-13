"""Compare same-data, from-scratch LigandMPNN plus NA-MPNN alternating decoding."""
import torch

from baselines.safe_rollout import ExternalBaselines
from data_pipeline.splits import SplitManifests
from evaluation.metrics import paired_metrics, summary
from prmpnn import design_complex
from prmpnn.inference import direct_prior
from . import contexts, setup, write


@torch.no_grad()
def main():
    args,model,priors,examples=setup(__doc__)
    external=ExternalBaselines(args.root,next(model.parameters()).device,official=False)
    rows=[]
    for s,t in examples(policy="alternating"):
        ctx=contexts(priors,s)
        reference=direct_prior(priors,s,t,ctx)
        before=external.features(s)
        na,lig=external.predict(s,t,before)
        hybrid,_=external.predict(s,t,before,hybrid=True)
        prmpnn=design_complex(model,priors,s,t,contexts=ctx)
        for name,seq in (("na_mpnn_retrained",na),("ligandmpnn_retrained",(lig,None)),
                         ("alternating_same_data",hybrid),("prmpnn",prmpnn)):
            for side,polymer in enumerate(("protein","rna")):
                if seq[side] is None:
                    continue
                m=paired_metrics(s.targets[side],reference[side],seq[side],t.design[side]&s.interface[side])
                if m:
                    rows.append(dict(m,condition=f"{name}/{polymer}",complex_id=s.id,region="interface_5A",seed=20261190))
    splits=SplitManifests(args.root,args.checkpoint if args.split=="test" else None)
    write(args,rows,summary=summary(rows,splits.components()))


if __name__=="__main__":
    main()
