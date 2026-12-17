"""Architectural and iterative mechanism ablations on the single final PRMPNN checkpoint."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from data_pipeline.splits import SplitManifests
from evaluation.metrics import paired_metrics, summary
from prmpnn import design_complex
from prmpnn.inference import direct_prior
from . import contexts, setup, write


@torch.no_grad()
def main():
    args, base_model, priors, examples = setup(__doc__, extra=(
        ("--benchmark", dict(type=Path, required=True,
                             help="merged benchmark evaluation supplying the full-model control rows")),
    ))
    manifests = SplitManifests(args.root, args.checkpoint if args.split == "test" else None)
    import json as _json
    benchmark = _json.loads(args.benchmark.read_text())
    if benchmark.get("checkpoint_sha256") != args.checkpoint_sha256:
        raise ValueError(
            "Control benchmark does not originate from this checkpoint; regenerate "
            "the merged benchmark evaluation first"
        )
    control = {}
    for r in benchmark["records"]:
        if (r["condition"].startswith("interface_region|joint|joint_random/")
                and r["region"] == "interface_5A" and r["seed"] == 20261190):
            key = (r["complex_id"], r["condition"].rsplit("/", 1)[-1])
            if key in control:
                raise ValueError(f"Duplicate benchmark control row {key}")
            control[key] = r
    if not control:
        raise ValueError("Benchmark carries no joint-random interface control rows")
    opts = base_model.options

    variants = {}
    # The full-model reference is not re-predicted here: its rows are copied from
    # the archived benchmark evaluation below, because re-prediction is not
    # bit-exact across runs and the control is defined as the benchmark prediction
    # for the identical task.
    variants["single_pass_no_iter"] = deepcopy(base_model)
    variants["single_pass_no_iter"].options = replace(opts, rounds=0, site_steps=0)
    variants["no_global_iteration"] = deepcopy(base_model)
    variants["no_global_iteration"].options = replace(opts, rounds=0, site_steps=2)
    variants["no_local_self_consistency"] = deepcopy(base_model)
    variants["no_local_self_consistency"].options = replace(opts, rounds=2, site_steps=0)
    variants["rounds_1"] = deepcopy(base_model)
    variants["rounds_1"].options = replace(opts, rounds=1, site_steps=2)
    variants["rounds_3"] = deepcopy(base_model)
    variants["rounds_3"].options = replace(opts, rounds=3, site_steps=2)

    m_node = deepcopy(base_model)
    for a in m_node.adapters:
        a.logit_head.weight.zero_()
    variants["dueling_node_only"] = m_node

    m_logit = deepcopy(base_model)
    for a in m_logit.adapters:
        a.node_head.weight.zero_()
        if a.node_head.bias is not None:
            a.node_head.bias.zero_()
    variants["dueling_logit_only"] = m_logit

    m_nopeak = deepcopy(base_model)
    m_nopeak.adapters[0].pool.peak = False
    variants["no_conformer_peak_pool"] = m_nopeak

    # Asymmetric-architecture mechanism ablations (forward hooks preserve tensor shapes exactly)
    if getattr(base_model.adapters[0], "cross_pose", None) is not None:
        m_nopose = deepcopy(base_model)
        m_nopose.adapters[0].cross_pose.register_forward_hook(
            lambda mod, inp, out: torch.zeros_like(out))
        variants["protein_no_cross_pose_attention"] = m_nopose

        # Attention-only knockout isolates candidate competition; bypassing the
        # whole block also removes the residual feed-forward sublayer, so the two
        # variants are reported separately and only the former licenses claims
        # about competition specifically.
        m_nocomp = deepcopy(base_model)
        m_nocomp.adapters[0].competition.attention_enabled = False
        variants["protein_no_candidate_competition"] = m_nocomp

        m_noblock = deepcopy(base_model)
        m_noblock.adapters[0].competition.register_forward_hook(
            lambda mod, inp, out: inp[0])
        variants["protein_no_competition_block"] = m_noblock

        m_hardsterics = deepcopy(base_model)
        m_hardsterics.options = replace(opts, p_soft_sterics=False, r_soft_sterics=False)
        variants["hard_sterics_no_soft_gate"] = m_hardsterics


    def sterics_key(mod):
        o = mod.options
        p_soft = o.soft_sterics if o.p_soft_sterics is None else o.p_soft_sterics
        r_soft = o.soft_sterics if o.r_soft_sterics is None else o.r_soft_sterics
        return (bool(p_soft), bool(r_soft))

    rows = []
    for s, task in examples():
        ctx = contexts(priors, s)
        prior_seq = direct_prior(priors, s, task, ctx)
        # the steric clash cutoff is baked into the conformer fields, so variants that
        # toggle soft sterics must be evaluated with their own recomputed fields
        fields = base_model.fields(s)
        variant_fields = {sterics_key(base_model): fields}
        for name, mod in variants.items():
            key = sterics_key(mod)
            if key not in variant_fields:
                variant_fields[key] = mod.fields(s)
            pred = design_complex(mod, priors, s, task, contexts=ctx, fields=variant_fields[key])
            for side, polymer in enumerate(("protein", "rna")):
                m = paired_metrics(s.targets[side], prior_seq[side], pred[side], task.design[side] & s.interface[side])
                if m:
                    rows.append(dict(
                        m, complex_id=s.id, condition=f"{name}/{polymer}",
                        seed=20261190, region="interface_5A",
                    ))
        # Also test without RNA stem exposure shield
        fields_noshield = (fields[0], replace(fields[1], exposed=torch.ones_like(fields[1].exposed)))
        pred_ns = design_complex(base_model, priors, s, task, contexts=ctx, fields=fields_noshield)
        for side, polymer in enumerate(("protein", "rna")):
            m = paired_metrics(s.targets[side], prior_seq[side], pred_ns[side], task.design[side] & s.interface[side])
            if m:
                rows.append(dict(
                    m, complex_id=s.id, condition=f"no_rna_stem_shield/{polymer}",
                    seed=20261190, region="interface_5A",
                ))
        # Full-model control rows are copied verbatim from the archived benchmark.
        for polymer in ("protein", "rna"):
            key = (s.id, polymer)
            if key not in control:
                raise ValueError(f"Missing archived full-model control for {key}")
            rows.append(dict(control[key], condition=f"full_prmpnn/{polymer}"))

    write(args, rows, summary=summary(rows, manifests.components()))


if __name__ == "__main__":
    main()
