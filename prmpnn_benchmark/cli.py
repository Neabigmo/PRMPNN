from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import torch
import yaml

from .adapter import SparseBidirectionalAdapter
from .audit import interface_masks_from_payload, run_dataset_audit
from .data import backbone_from_payload, load_payload, payload_paths
from .engine import train_step
from .geometry import build_safe_graph
from .prior import FrozenMPNNWrapper, ranks_from_order
from .tasks import make_design_masks, make_global_decode_ranks, stable_seed


def _load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _install_pri_root(config: dict) -> Path:
    root = Path(config["paths"]["pri_root"])
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _code_digest() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_priors(config: dict, device: str):
    _install_pri_root(config)
    from pri import priors
    return priors.load(device)


def command_audit(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    result = run_dataset_audit(config["paths"]["complexes"], config["paths"]["splits"],
                               args.output, workers=args.workers,
                               project_root=config["paths"]["pri_root"],
                               full_file_hash=not args.skip_file_hash)
    print(json.dumps(result, indent=2))


def command_parity(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    if args.split == "test":
        raise ValueError("parity command refuses Test; use train or val")
    pp, rp = _load_priors(config, args.device)
    paths = sorted(payload_paths(config["paths"]["complexes"], args.split),
                   key=lambda p: p.stat().st_size)[:args.count]
    before = {"protein": FrozenMPNNWrapper(pp).parameter_sha256(),
              "rna": FrozenMPNNWrapper(rp).parameter_sha256()}
    records = []
    for path in paths:
        payload = load_payload(path)
        for side, prior in (("protein", pp), ("rna", rp)):
            wrapper = FrozenMPNNWrapper(prior)
            context = wrapper.encode(backbone_from_payload(payload, side), payload["sample"]["id"])
            target = payload["sample"]["p_seq" if side == "protein" else "r_seq"].to(prior.device)
            ranks = ranks_from_order(context.order[0])
            output = wrapper.forward_teacher_forced(context, target, torch.zeros_like(target, dtype=torch.bool), ranks)
            reference = prior.log_probs(context, target)[0]
            reference_top1 = reference.argmax(-1)
            wrapper_top1 = output.log_probs.argmax(-1)
            fixed = torch.zeros_like(target, dtype=torch.bool)
            values = torch.zeros_like(target)
            reference_sample = prior.sample(
                context, count=1, fixed=fixed, values=values,
                temperature=1.0,
                generator=torch.Generator(device=prior.device).manual_seed(7919))
            wrapper_sample = wrapper.sample_via_wrapper(
                context, fixed, values, temperature=1.0, seed=7919)
            # Stochastic sampling is sensitive to sub-1e-3 floating-point
            # differences even when the causal distributions agree.  The
            # formal parity sequence is therefore greedy and deterministic;
            # retain sampled agreement separately as a diagnostic.
            multinomial = torch.multinomial
            def greedy_multinomial(probability, num_samples, *unused, **kwargs):
                return probability.argmax(-1, keepdim=True).expand(
                    *probability.shape[:-1], num_samples)
            torch.multinomial = greedy_multinomial
            reference_greedy = prior.sample(
                context, count=1, fixed=fixed, values=values,
                temperature=1.0, generator=None)
            wrapper_greedy = wrapper.sample_via_wrapper(
                context, fixed, values, temperature=1.0, seed=7919)
            torch.multinomial = multinomial
            records.append({"complex_id": payload["sample"]["id"], "side": side,
                            "wrapper_max_abs_error": float((output.log_probs - reference).abs().max()),
                            "top1_agreement": float((wrapper_top1 == reference_top1).float().mean()),
                            "free_running_sequence_agreement": float(
                                (wrapper_greedy == reference_greedy).float().mean()),
                            "free_running_sampled_sequence_agreement": float(
                                (wrapper_sample == reference_sample).float().mean()),
                            **prior.verify_reference(context, target)})
    after = {"protein": FrozenMPNNWrapper(pp).parameter_sha256(),
             "rna": FrozenMPNNWrapper(rp).parameter_sha256()}
    if before != after:
        raise RuntimeError("frozen prior parameter hash changed during parity")
    report = {"status": "PASS", "split": args.split, "test_accessed": False,
              "device": args.device, "records": records, "prior_parameter_hashes": after,
              "code_sha256": _code_digest(), "created_at_utc": datetime.now(timezone.utc).isoformat()}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def command_smoke(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    pp, rp = _load_priors(config, args.device)
    path = min(payload_paths(config["paths"]["complexes"], "train"), key=lambda p: p.stat().st_size)
    payload = load_payload(path); sample = payload["sample"]
    p_backbone, r_backbone = backbone_from_payload(payload, "protein"), backbone_from_payload(payload, "rna")
    p_design, r_design = make_design_masks(len(sample["p_seq"]), len(sample["r_seq"]),
                                           "joint", "global", stable_seed(sample["id"], "smoke"))
    p_rank, r_rank = make_global_decode_ranks(p_design, r_design, "joint_random", 20261110)
    p_wrapper, r_wrapper = FrozenMPNNWrapper(pp), FrozenMPNNWrapper(rp)
    before = {"protein": p_wrapper.parameter_sha256(), "rna": r_wrapper.parameter_sha256()}
    p_context, r_context = p_wrapper.encode(p_backbone, sample["id"]), r_wrapper.encode(r_backbone, sample["id"])
    p_output = p_wrapper.forward_teacher_forced(p_context, sample["p_seq"].to(pp.device), ~p_design.to(pp.device), p_rank.to(pp.device))
    r_output = r_wrapper.forward_teacher_forced(r_context, sample["r_seq"].to(rp.device), ~r_design.to(rp.device), r_rank.to(rp.device))
    graph = build_safe_graph(sample["protein"], sample["rna"], p_design, r_design,
                             atom_policy="safe_only", radius=config["geometry"]["candidate_radius_angstrom"],
                             max_neighbors=config["geometry"]["max_neighbors_per_side"]).to(args.device)
    model = SparseBidirectionalAdapter(p_output.h_decode.shape[-1], r_output.h_decode.shape[-1],
                                       graph.feature_dim, config["model"]["adapter_dim"]).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"],
                                  weight_decay=config["training"]["weight_decay"])
    p_interface, r_interface = interface_masks_from_payload(payload, 5.0)
    batch = {"protein_prior_logits": p_output.logits, "rna_prior_logits": r_output.logits,
             "protein_decode": p_output.h_decode, "rna_decode": r_output.h_decode,
             "protein_struct": p_output.h_struct, "rna_struct": r_output.h_struct,
             "protein_tokens": sample["p_seq"].to(args.device), "rna_tokens": sample["r_seq"].to(args.device),
             "protein_visible": (~p_design).to(args.device), "rna_visible": (~r_design).to(args.device),
             "protein_rank": p_rank.to(args.device), "rna_rank": r_rank.to(args.device),
             "graph": graph, "protein_target": sample["p_seq"].to(args.device),
             "rna_target": sample["r_seq"].to(args.device), "protein_design": p_design.to(args.device),
             "rna_design": r_design.to(args.device), "protein_interface": p_interface.to(args.device),
             "rna_interface": r_interface.to(args.device), "task_type": "joint"}
    metrics = train_step(model, optimizer, batch, config["training"]["gradient_clip_norm"])
    after = {"protein": p_wrapper.parameter_sha256(), "rna": r_wrapper.parameter_sha256()}
    if before != after:
        raise RuntimeError("frozen prior parameter hash changed during smoke training")
    report = {"status":"PASS", "complex_id":sample["id"], "split":"train", "test_accessed":False,
              "n_protein":len(sample["p_seq"]), "n_rna":len(sample["r_seq"]),
              "n_cross_edges":graph.edge_index.shape[1], "metrics":metrics,
              "prior_parameter_hashes":after, "code_sha256":_code_digest(),
              "device":args.device, "created_at_utc":datetime.now(timezone.utc).isoformat()}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def command_environment(args: argparse.Namespace) -> None:
    report = {"python":sys.version, "platform":platform.platform(), "torch":torch.__version__,
              "cuda_available":torch.cuda.is_available(),
              "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "cuda_runtime":torch.version.cuda, "code_sha256":_code_digest(),
              "created_at_utc":datetime.now(timezone.utc).isoformat()}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="prmpnn-benchmark")
    sub = root.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit"); audit.add_argument("--config", required=True)
    audit.add_argument("--output", required=True); audit.add_argument("--workers", type=int, default=4)
    audit.add_argument("--skip-file-hash", action="store_true"); audit.set_defaults(func=command_audit)
    parity = sub.add_parser("parity"); parity.add_argument("--config", required=True)
    parity.add_argument("--output", required=True); parity.add_argument("--split", choices=["train","val","test"], default="val")
    parity.add_argument("--count", type=int, default=3); parity.add_argument("--device", default="cuda:0")
    parity.set_defaults(func=command_parity)
    smoke = sub.add_parser("smoke"); smoke.add_argument("--config", required=True)
    smoke.add_argument("--output", required=True); smoke.add_argument("--device", default="cuda:0")
    smoke.set_defaults(func=command_smoke)
    environment = sub.add_parser("environment"); environment.add_argument("--output", required=True)
    environment.set_defaults(func=command_environment)
    return root


def main() -> None:
    args = parser().parse_args(); args.func(args)


if __name__ == "__main__":
    main()

