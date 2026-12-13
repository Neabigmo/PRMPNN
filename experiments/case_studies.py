"""Export several representative interface repair examples and their site diagnostics."""
import torch

from prmpnn import design_complex
from prmpnn.chemistry import PROTEIN_ALPHABET, RNA_ALPHABET
from prmpnn.inference import direct_prior
from . import contexts, setup, write


def changes(native, before, after, design, alphabet):
    return [dict(index=i,native=alphabet[int(native[i])],prior=alphabet[int(before[i])],
                 prmpnn=alphabet[int(after[i])],kind=("repair" if after[i]==native[i] else
                 "regression" if before[i]==native[i] else "other"))
            for i in torch.where(design&(before!=after))[0].tolist()]


@torch.no_grad()
def main():
    args,model,priors,examples=setup(__doc__)
    rows=[]
    for s,t in examples():
        ctx=contexts(priors,s)
        before=direct_prior(priors,s,t,ctx)
        after=design_complex(model,priors,s,t,contexts=ctx)
        updates={name:changes(s.targets[i],before[i],after[i],t.design[i]&s.interface[i],alphabet)
                 for i,(name,alphabet) in enumerate((("protein",PROTEIN_ALPHABET),("rna",RNA_ALPHABET)))}
        gains={name:sum(int(site["kind"]=="repair")-int(site["kind"]=="regression") for site in sites)
               for name,sites in updates.items()}
        if any(updates.values()):
            rows.append(dict(complex_id=s.id,site_changes=updates,net_repairs=gains))
    joint=lambda row:sum(row["net_repairs"].values())
    rows.sort(key=lambda row:(-joint(row),row["complex_id"]))
    write(args,rows[:4]+[row for row in reversed(rows[-4:]) if row not in rows[:4]],
          count_with_changes=len(rows),selection="Four highest and four lowest net repair counts")


if __name__=="__main__":
    main()
