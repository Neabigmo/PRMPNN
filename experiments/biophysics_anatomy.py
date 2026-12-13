"""Measure interface composition, RNA region recovery, and pairing integrity."""
import torch

from data_pipeline.splits import SplitManifests
from evaluation.metrics import paired_metrics
from evaluation.readout_labels import load_labels
from prmpnn import design_complex
from prmpnn.chemistry import PROTEIN_ALPHABET
from prmpnn.inference import direct_prior
from . import contexts, setup, write


@torch.no_grad()
def main():
    args, model, priors, examples = setup(__doc__)
    manifests = SplitManifests(args.root,args.checkpoint if args.split=="test" else None)
    scoring = load_labels(manifests,args.split)
    rows = []
    for s,t in examples():
        ctx=contexts(priors,s)
        fields=model.fields(s)
        pred=design_complex(model,priors,s,t,contexts=ctx,fields=fields)
        before=direct_prior(priors,s,t,ctx)
        m=t.design[0]&s.interface[0]
        p_composition=[]
        for seq in (s.targets[0],before[0],pred[0]):
            counts=torch.bincount(seq[m],minlength=len(PROTEIN_ALPHABET)).tolist()
            p_composition.append(dict(zip(PROTEIN_ALPHABET,counts)))
        r=fields[1]
        positions=torch.arange(s.rna.n,device=r.pair.device)
        paired=(r.pair[r.pair]==positions)&(r.pair_weight>.4)
        contact=t.design[1]&s.interface[1]
        zones={"stem":paired&contact,"unpaired":~paired&contact}
        base_mask = scoring[s.id].to(contact.device)
        zones={"base_readout_4A":base_mask&contact,**{k:v&~base_mask for k,v in zones.items()}}
        region={k:paired_metrics(s.targets[1],before[1],pred[1],m) for k,m in zones.items()}
        left=torch.where(paired & t.design[1] & t.design[1][r.pair] & (positions<r.pair))[0]
        right=r.pair[left]
        wc=torch.tensor([[0,0,0,1],[0,0,1,0],[0,1,0,1],[1,0,1,0]],device=left.device)
        pairs=[int(wc[seq[left],seq[right]].sum()) for seq in (s.targets[1],before[1],pred[1])]
        rows.append(dict(complex_id=s.id,protein_composition=p_composition,rna_regions=region,
                         compatible_rna_pairs=pairs,rna_pair_count=len(left)))
    write(args,rows,composition_order=["native","frozen_prior","prmpnn"])


if __name__=="__main__":
    main()
