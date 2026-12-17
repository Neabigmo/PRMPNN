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


def align(paths, benchmark, components, *, return_rows=False):
    expected = {(row["complex_id"],row["condition"],row["region"],row["seed"]): row
                for row in benchmark["records"]}
    if len(expected) != len(benchmark["records"]):
        raise ValueError("Duplicate main benchmark rows")
    by_model = {}
    for path in paths:
        payload = json.loads(path.read_text())
        if payload.get("split") != benchmark["split"]:
            raise ValueError("Reference split differs from benchmark")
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
                    # Legacy archives carry only scalar summaries, never per-position
                    # predictions. Copying the benchmark row wholesale would inherit
                    # the main model's content fingerprints and fabricate positional
                    # evidence this row does not have: scalar equality of counts and
                    # recoveries cannot prove identical scored positions. Strip every
                    # fingerprint and mark the row as scalar-only evidence.
                    row = {k: v for k, v in reference.items()
                           if k not in ("mask_fp", "prior_fp", "model_fp", "model",
                                        "delta_pp", "repairs", "regressions")}
                    recorded[key] = dict(row, model=after, delta_pp=100*(after-before),
                                         repairs=src[f"{prefix}_repairs"], regressions=src[f"{prefix}_regressions"],
                                         evidence="scalar_legacy")
    result = {}
    for model, rows in by_model.items():
        coverage = {key for key in expected
                    if not model.lower().startswith("ligandmpnn") or key[1].endswith("/protein")}
        if not rows or coverage != set(rows):
            raise ValueError(f"incomplete reference coverage for {model}")
        result[model] = summary(rows.values(),components)
    if set(result) != {"NA-MPNN_official","NA-MPNN_retrained","LigandMPNN_official","LigandMPNN_retrained"}:
        raise ValueError("Expected four distinct baseline models")
    if return_rows:
        return result, {name:list(rows.values()) for name,rows in by_model.items()}
    return result



@torch.no_grad()
def recompute(root, manifests, split, device):
    from baselines.safe_rollout import ExternalBaselines

    priors=PriorsBundle.load(device)
    baseline=ExternalBaselines(root,device)
    if split == "external":
        from data_pipeline.external_inputs import external_inputs
        if manifests.checkpoint is None:
            raise PermissionError("Use the selected model for external comparisons")
        ids, components, inputs = external_inputs(root)
        labels = {cid:(s.interface, None) for cid,(s,_) in inputs.items()}
        readout = {cid:pair[1] for cid,pair in inputs.items()}
    else:
        labels=manifests.interface_labels(split)
        readout=load_labels(manifests,split)
        ids=manifests.rows(split)
        components=manifests.components()
    by_model={}
    for n,cid in enumerate(ids,1):
        s=inputs[cid][0] if split=="external" else read_complex(manifests.path(split,cid))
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
    return {name:summary(rows,components) for name,rows in by_model.items()}, by_model

def verify_comparators(benchmark, records):
    """Pairing verification for external baselines, at two honesty levels.

    Recomputed predictions carry genuine content fingerprints of their own scored
    positions and prior references; those are compared exactly against the
    benchmark. Legacy archives contain only scalar summaries: their rows can only
    be verified on population keys and import-time scalar consistency, and the
    returned mode records that positional pairing is unverifiable for them.
    Inherited fingerprints are never accepted as evidence."""
    from evaluation.metrics import unique_predictions
    def key(r):
        return r["complex_id"], r["condition"], r["region"], r["seed"]
    reference = {key(r):r for r in unique_predictions(benchmark["records"])}
    if set(records) != {"NA-MPNN_official","NA-MPNN_retrained","LigandMPNN_official","LigandMPNN_retrained"}:
        raise ValueError("Expected four external comparisons")
    modes = set()
    for method, predictions in records.items():
        actual = {key(r):r for r in unique_predictions(predictions)}
        required = {k for k in reference if not method.startswith("LigandMPNN") or k[1].endswith("/protein")}
        if not required or required != actual.keys():
            raise ValueError(f"Unmatched population for {method}")
        legacy = any(r.get("evidence") == "scalar_legacy" for r in actual.values())
        fingerprinted = any("mask_fp" in r for r in actual.values())
        if legacy and fingerprinted:
            raise ValueError(f"Mixed evidence levels within {method}")
        for k,r in actual.items():
            if r.get("evidence") == "scalar_legacy":
                # Scalar-only rows: population keys were matched above and protocol
                # scalars were enforced at import time. Nothing further can be
                # proven about positional identity for these rows.
                continue
            if "mask_fp" not in r or "mask_fp" not in reference[k]:
                raise ValueError("Comparator rows lack scoring fingerprints; regenerate evaluation")
            if (r["mask_fp"],r["prior_fp"]) != (reference[k]["mask_fp"],reference[k]["prior_fp"]):
                raise ValueError(f"Unmatched baseline for {method} {k}")
        modes.add("scalar_legacy" if legacy else "content_fingerprint")
    if len(modes) != 1:
        raise ValueError("Baselines use inconsistent evidence levels across methods")
    return modes.pop()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--references", type=Path, nargs="+")
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-scalar-legacy", action="store_true",
                        help="accept archived scalar-only references whose positional pairing cannot be verified")
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text())
    checkpoint = Path(benchmark["checkpoint"])
    test = benchmark["split"] in ("test","external")
    manifests=SplitManifests(args.root,checkpoint if test else None)
    records = {}
    if args.references:
        if benchmark["split"] == "external":
            from data_pipeline.external_inputs import external_inputs
            _, components, _ = external_inputs(args.root)
        else:
            components = manifests.components()
        result,records=align(args.references,benchmark,components,return_rows=True)
    else:
        result,records=recompute(args.root,manifests,benchmark["split"],
                         "cuda" if torch.cuda.is_available() else "cpu")
    mode = verify_comparators(benchmark,records)
    if mode == "scalar_legacy" and not args.allow_scalar_legacy:
        raise ValueError(
            "References provide only scalar-level evidence (no per-position predictions). "
            "Positional pairing cannot be verified for them; pass --allow-scalar-legacy to "
            "accept this explicitly, or omit --references to recompute baselines with full "
            "content verification."
        )
    args.output.parent.mkdir(parents=True,exist_ok=True)
    partial=args.output.with_suffix(".partial")
    provenance = {"benchmark_checkpoint_sha256": benchmark.get("checkpoint_sha256")}
    if provenance["benchmark_checkpoint_sha256"] is None:
        raise ValueError("Reference benchmark lacks checkpoint provenance; regenerate it first")
    partial.write_text(json.dumps({"split":benchmark["split"],"input_mode":"backbone_only",
                                   "pairing_verification": mode,
                                   "models":result,"paired_records":records,**provenance},indent=2))
    partial.replace(args.output)


if __name__ == "__main__":
    main()
