"""Compare same-data, from-scratch LigandMPNN plus NA-MPNN alternating decoding.

The full-model PRMPNN control rows are the archived benchmark predictions for
the exact same tasks, copied rather than re-predicted. Historical reruns showed
that re-prediction does not reproduce benchmark rows bit-exactly (125 of 402
archived rows differed), so copying the sealed predictions is the only honest
construction of the control arm."""
import json

import torch

from baselines.safe_rollout import ExternalBaselines
from data_pipeline.splits import SplitManifests
from evaluation.metrics import paired_metrics, summary
from prmpnn.inference import direct_prior
from . import contexts, setup, write


@torch.no_grad()
def main():
    args,model,priors,examples=setup(__doc__, extra=(
        ("--benchmark", dict(type=__import__("pathlib").Path, required=True,
                             help="merged benchmark evaluation supplying the PRMPNN control rows")),
    ))
    benchmark = json.loads(args.benchmark.read_text())
    if benchmark.get("checkpoint_sha256") != args.checkpoint_sha256:
        raise ValueError(
            "Control benchmark does not originate from this checkpoint; regenerate "
            "the merged benchmark evaluation first"
        )
    control = {}
    for r in benchmark["records"]:
        if (r["condition"].startswith("interface_region|joint|alternating/")
                and r["region"] == "interface_5A" and r["seed"] == 20261190):
            key = (r["complex_id"], r["condition"].rsplit("/", 1)[-1])
            if key in control:
                raise ValueError(f"Duplicate benchmark control row {key}")
            control[key] = r
    if not control:
        raise ValueError("Benchmark carries no alternating interface control rows")

    external=ExternalBaselines(args.root,next(model.parameters()).device,official=False)
    rows=[]
    for s,t in examples(policy="alternating"):
        ctx=contexts(priors,s)
        reference=direct_prior(priors,s,t,ctx)
        before=external.features(s)
        na,lig=external.predict(s,t,before)
        hybrid,_=external.predict(s,t,before,hybrid=True)
        for name,seq in (("na_mpnn_retrained",na),("ligandmpnn_retrained",(lig,None)),
                         ("alternating_same_data",hybrid)):
            for side,polymer in enumerate(("protein","rna")):
                if seq[side] is None:
                    continue
                m=paired_metrics(s.targets[side],reference[side],seq[side],t.design[side]&s.interface[side])
                if m:
                    rows.append(dict(m,condition=f"{name}/{polymer}",complex_id=s.id,region="interface_5A",seed=20261190))
        for polymer in ("protein", "rna"):
            key = (s.id, polymer)
            if key not in control:
                raise ValueError(f"Missing archived PRMPNN control for {key}")
            rows.append(dict(control[key], condition=f"prmpnn/{polymer}"))
    splits=SplitManifests(args.root,args.checkpoint if args.split=="test" else None)
    write(args,rows,summary=summary(rows,splits.components()))


if __name__=="__main__":
    main()
