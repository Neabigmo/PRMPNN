from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .common import PROJECT_ROOT, choose_device, make_official_dataset_metadata, seed_everything
from .data import RNADataStore, load_store
from .model import build_inference_model, build_training_model, load_checkpoint
from .train import _feature_batch, _target_mask


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _mean_std(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None}
    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
    }


@torch.no_grad()
def native_score(config: dict[str, Any], checkpoint_path: Path, split: str, output_dir: Path) -> dict[str, Any]:
    store = load_store(config)
    metadata = store.metadata
    device = choose_device(config)
    model = build_training_model(metadata, config, device)
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    model.eval()
    na_model_utils = __import__("rna_prior.common", fromlist=["official_modules"]).official_modules()[1]
    seed_everything(int(config["evaluation"]["native_scoring_seed"]))
    structure_rows: list[dict[str, Any]] = []
    batch_tokens = int(config.get("evaluation_batch_tokens", config["batch_tokens"]))

    from .train import iter_batches
    import random

    for batch in iter_batches(store, split, batch_tokens, shuffle=False, rng=random.Random(0)):
        features = _feature_batch(batch, metadata, device, na_model_utils)
        log_probs, _ = model(features)
        mask = _target_mask(features, metadata)
        nll = -torch.gather(log_probs, -1, features["S"].unsqueeze(-1)).squeeze(-1)
        predicted = torch.argmax(log_probs, dim=-1)
        correct = (predicted == features["S"]).float()
        lengths = [int(item[1].item()) for item in batch]
        for row_index, length in enumerate(lengths):
            item_meta = batch[row_index][0]
            row_mask = mask[row_index, :length]
            row_nll = nll[row_index, :length]
            row_correct = correct[row_index, :length]
            valid = row_mask > 0
            count = int(valid.sum().item())
            if count == 0:
                continue
            nll_value = float(row_nll[valid].mean().cpu())
            recovery = float(row_correct[valid].mean().cpu())
            side_metrics = {}
            for side in ("protein", "rna"):
                side_valid = valid & (features[f"{side}_mask"][row_index, :length] > 0)
                side_count = int(side_valid.sum().item())
                side_metrics[f"{side}_residues"] = side_count
                side_metrics[f"{side}_nll"] = float(row_nll[side_valid].mean().cpu()) if side_count else None
                side_metrics[f"{side}_recovery"] = float(row_correct[side_valid].mean().cpu()) if side_count else None
            structure_rows.append({
                "split": split,
                "sample_id": item_meta["_sample_id"],
                "rna_id": item_meta["_rna_id"],
                "entry_index": item_meta["_entry_index"],
                "conformer_index": item_meta["_conformer_index"],
                "structure_id": item_meta["structure_path"],
                "length": length,
                "valid_residues": count,
                "nll": nll_value,
                "perplexity": math.exp(nll_value),
                "recovery": recovery,
                **side_metrics,
            })

    per_rna_acc: dict[str, dict[str, float]] = defaultdict(lambda: {
        "nll_sum": 0.0, "correct_sum": 0.0, "residue_count": 0.0, "structure_count": 0.0,
    })
    for row in structure_rows:
        acc = per_rna_acc[row["rna_id"]]
        acc["nll_sum"] += row["nll"] * row["valid_residues"]
        acc["correct_sum"] += row["recovery"] * row["valid_residues"]
        acc["residue_count"] += row["valid_residues"]
        acc["structure_count"] += 1

    rna_rows: list[dict[str, Any]] = []
    for rna_id, acc in per_rna_acc.items():
        nll_value = acc["nll_sum"] / acc["residue_count"]
        recovery = acc["correct_sum"] / acc["residue_count"]
        rna_rows.append({
            "split": split,
            "rna_id": rna_id,
            "structure_count": int(acc["structure_count"]),
            "valid_residues": int(acc["residue_count"]),
            "nll": nll_value,
            "perplexity": math.exp(nll_value),
            "recovery": recovery,
        })

    total_residues = sum(row["valid_residues"] for row in rna_rows)
    weighted_nll = sum(row["nll"] * row["valid_residues"] for row in rna_rows) / max(total_residues, 1)
    weighted_recovery = sum(row["recovery"] * row["valid_residues"] for row in rna_rows) / max(total_residues, 1)
    by_polymer = {}
    for side in ("protein", "rna"):
        side_count = sum(row[f"{side}_residues"] for row in structure_rows)
        side_nll = sum(row[f"{side}_nll"] * row[f"{side}_residues"] for row in structure_rows if row[f"{side}_nll"] is not None) / max(side_count, 1)
        side_recovery = sum(row[f"{side}_recovery"] * row[f"{side}_residues"] for row in structure_rows if row[f"{side}_recovery"] is not None) / max(side_count, 1)
        by_polymer[side] = {"residues": side_count, "nll": side_nll, "perplexity": math.exp(side_nll), "recovery": side_recovery}
    summary = {
        "split": split,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_global_step": checkpoint.get("global_step"),
        "structures_scored": len(structure_rows),
        "rnas_scored": len(rna_rows),
        "residues_scored": total_residues,
        "residue_weighted": {
            "nll": weighted_nll,
            "perplexity": math.exp(weighted_nll),
            "recovery": weighted_recovery,
        },
        "by_polymer": by_polymer,
        "rna_level": {
            "nll": _mean_std([row["nll"] for row in rna_rows]),
            "perplexity": _mean_std([row["perplexity"] for row in rna_rows]),
            "recovery": _mean_std([row["recovery"] for row in rna_rows]),
        },
    }
    _write_csv(output_dir / f"native_{split}_per_structure.csv", structure_rows)
    _write_csv(output_dir / f"native_{split}_per_rna.csv", rna_rows)
    with (output_dir / f"native_{split}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def _token_to_base(metadata, token: int) -> str:
    name = metadata.int_to_restype[int(token)]
    return {"DA": "A", "DC": "C", "DG": "G", "DT": "U"}.get(name, "N")


@torch.no_grad()
def sampling_score(config: dict[str, Any], checkpoint_path: Path, split: str, output_dir: Path) -> dict[str, Any]:
    store = load_store(config)
    metadata = store.metadata
    device = choose_device(config)
    model = build_inference_model(metadata, config, device)
    checkpoint = load_checkpoint(model, checkpoint_path, device)
    model.eval()
    na_model_utils = __import__("rna_prior.common", fromlist=["official_modules"]).official_modules()[1]
    from .train import iter_batches
    import random

    temperatures = [float(value) for value in config["evaluation"]["sampling_temperatures"]]
    seeds = [int(value) for value in config["evaluation"]["sampling_seeds"]]
    replicates = int(config["evaluation"]["sampling_replicates"])
    results: list[dict[str, Any]] = []
    refs = list(store.iter_refs(split))
    for ref in refs:
        features = _feature_batch([store.get(ref)], metadata, device, na_model_utils)
        length = ref.length
        native = features["S"][0, :length]
        base = {
            key: value for key, value in features.items()
            if isinstance(value, torch.Tensor)
        }
        for temperature in temperatures:
            for seed in seeds:
                seed_everything(seed)
                sample_features = dict(base)
                sample_features.update({
                    "batch_size": replicates,
                    "chain_mask": torch.ones_like(base["mask"]),
                    "bias": torch.zeros((1, length, config["model"]["num_letters"]), device=device),
                    "randn": torch.randn((replicates, length), device=device),
                    "temperature": temperature,
                    "symmetry_residues": [[]],
                    "symmetry_weights": [[]],
                })
                output = model.sample(sample_features)
                sampled = output["S"][:, :length]
                log_probs = output["log_probs"][:, :length, :]
                selected_log_probs = torch.gather(log_probs, -1, sampled.unsqueeze(-1)).squeeze(-1)
                model_log_probability = selected_log_probs.sum(dim=-1)
                perplexity = torch.exp(-selected_log_probs.mean(dim=-1))
                recovery = (sampled == native.unsqueeze(0)).float().mean(dim=-1)
                sequences = [
                    "".join(_token_to_base(metadata, token) for token in row.tolist())
                    for row in sampled.cpu()
                ]
                unique_fraction = len(set(sequences)) / max(len(sequences), 1)
                for replicate, (sequence, logp, ppl, rec) in enumerate(zip(
                    sequences,
                    model_log_probability.cpu().tolist(),
                    perplexity.cpu().tolist(),
                    recovery.cpu().tolist(),
                )):
                    results.append({
                        "split": split,
                        "sample_id": ref.sample_id,
                        "rna_id": ref.rna_id,
                        "entry_index": ref.entry_index,
                        "conformer_index": ref.conformer_index,
                        "structure_id": ref.structure_id,
                        "length": length,
                        "temperature": temperature,
                        "seed": seed,
                        "replicate": replicate,
                        "sampled_sequence": sequence,
                        "model_log_probability": float(logp),
                        "perplexity": float(ppl),
                        "native_sequence_recovery": float(rec),
                        "unique_fraction": unique_fraction,
                    })
    _write_csv(output_dir / f"sampling_{split}.csv", results)
    summary = {
        "split": split,
        "checkpoint": str(checkpoint_path),
        "structures_scored": len(refs),
        "temperatures": temperatures,
        "seeds": seeds,
        "replicates_per_temperature_seed": replicates,
        "rows": len(results),
        "protocol": "all supplied test conformers are scored; no conformer is discarded",
    }
    with (output_dir / f"sampling_{split}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary
