from __future__ import annotations

import json
import logging
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Iterable

import torch

from .common import PROJECT_ROOT, choose_device, jsonable_config, make_official_dataset_metadata, seed_everything
from .data import RNADataStore, StructureRef, load_store
from .model import build_training_model


LOGGER = logging.getLogger("rna_prior.train")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def iter_batches(
    store: RNADataStore,
    split: str,
    batch_tokens: int,
    shuffle: bool,
    rng: random.Random,
) -> Iterable[list[tuple[dict[str, Any], torch.Tensor]]]:
    # Match the upstream StructureLoader's padding-aware batching: examples
    # are length sorted, and max_length * batch_size is bounded. This is
    # important for the official pairwise RBF features, whose tensors are
    # padded to the longest structure in a batch. Long structures are kept as
    # singleton batches instead of being cropped or discarded.
    refs = sorted(store.iter_refs(split), key=lambda ref: ref.length)
    ref_batches: list[list[StructureRef]] = []
    current: list[StructureRef] = []
    for ref in refs:
        if current and ref.length * (len(current) + 1) > batch_tokens:
            ref_batches.append(current)
            current = []
        current.append(ref)
    if current:
        ref_batches.append(current)
    if shuffle:
        rng.shuffle(ref_batches)
    for ref_batch in ref_batches:
        yield [store.get(ref) for ref in ref_batch]


def _feature_batch(batch, metadata, device, na_model_utils):
    return na_model_utils.featurize(
        batch,
        metadata.polytype_to_int,
        metadata.restype_to_int,
        metadata.atom_dict,
        device,
    )


def _target_mask(features: dict[str, torch.Tensor], metadata) -> torch.Tensor:
    canonical_names = list(getattr(metadata, "protein_restypes", [])) + ["A", "C", "G", "U"]
    canonical = torch.tensor(
        [metadata.restype_to_int[x] for x in canonical_names],
        dtype=torch.long,
        device=features["S"].device,
    )
    return (
        features["mask"].float()
        * (features["protein_mask"].float() + features["rna_mask"].float()).clamp(max=1)
        * torch.isin(features["S"], canonical).float()
    )


def _metric_sums(log_probs: torch.Tensor, features: dict[str, torch.Tensor], metadata) -> dict[str, float]:
    mask = _target_mask(features, metadata)
    nll = -torch.gather(log_probs, -1, features["S"].unsqueeze(-1)).squeeze(-1)
    pred = torch.argmax(log_probs, dim=-1)
    correct = (pred == features["S"]).float()
    result = {
        "nll_sum": float((nll * mask).sum().detach().cpu()),
        "correct_sum": float((correct * mask).sum().detach().cpu()),
        "residue_count": float(mask.sum().detach().cpu()),
    }
    for name in ("protein", "rna"):
        side_mask = mask * features[f"{name}_mask"].float()
        result[f"{name}_nll_sum"] = float((nll * side_mask).sum().detach().cpu())
        result[f"{name}_correct_sum"] = float((correct * side_mask).sum().detach().cpu())
        result[f"{name}_residue_count"] = float(side_mask.sum().detach().cpu())
    return result


def _merge_sums(total: dict[str, float], part: dict[str, float]) -> None:
    for key, value in part.items():
        total[key] = total.get(key, 0.0) + value


@torch.no_grad()
def score_split(
    model,
    store: RNADataStore,
    split: str,
    metadata,
    device: torch.device,
    batch_tokens: int,
    na_model_utils,
    seed: int,
) -> dict[str, float]:
    seed_everything(seed)
    model.eval()
    sums: dict[str, float] = {}
    rng = random.Random(seed)
    for batch in iter_batches(store, split, batch_tokens, shuffle=False, rng=rng):
        features = _feature_batch(batch, metadata, device, na_model_utils)
        log_probs, _ = model(features)
        _merge_sums(sums, _metric_sums(log_probs, features, metadata))
    count = max(sums["residue_count"], 1.0)
    sums["nll"] = sums["nll_sum"] / count
    sums["perplexity"] = float(torch.exp(torch.tensor(sums["nll"])))
    sums["recovery"] = sums["correct_sum"] / count
    for name in ("protein", "rna"):
        side_count = max(sums[f"{name}_residue_count"], 1.0)
        sums[f"{name}_nll"] = sums[f"{name}_nll_sum"] / side_count
        sums[f"{name}_perplexity"] = float(torch.exp(torch.tensor(sums[f"{name}_nll"])))
        sums[f"{name}_recovery"] = sums[f"{name}_correct_sum"] / side_count
    sums["split"] = split
    return sums


def _checkpoint_payload(
    model,
    optimizer,
    scaler,
    config: dict[str, Any],
    epoch: int,
    global_step: int,
    best_val_nll: float,
    data_counts: dict[str, Any],
    val_metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.optimizer.state_dict(),
        "optimizer_step": optimizer._step,
        "optimizer_rate": optimizer._rate,
        "scaler_state_dict": scaler.state_dict(),
        "config": jsonable_config(config),
        "epoch": epoch,
        "global_step": global_step,
        "best_val_nll": best_val_nll,
        "validation_metrics": val_metrics,
        "data_counts": data_counts,
        "git_commit": _git_commit(),
        "upstream_commit": config["source_upstream_commit"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def train(config: dict[str, Any]) -> Path:
    output_dir = PROJECT_ROOT / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "training.log", encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )
    seed = int(config["seed"])
    seed_everything(seed)
    device = choose_device(config)
    torch.set_float32_matmul_precision("high")
    LOGGER.info("device=%s seed=%d", device, seed)

    store = load_store(config)
    metadata = store.metadata
    data_counts = {
        "rna_entries": store.expected_rna_counts(),
        "structures": store.counts(),
        "initial_failures": len(store.failures),
    }
    LOGGER.info("data_counts=%s", data_counts)
    with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(jsonable_config(config), handle, indent=2)

    _, na_model_utils = __import__("rna_prior.common", fromlist=["official_modules"]).official_modules()
    model = build_training_model(metadata, config, device)
    optimizer = na_model_utils.get_std_opt(model.parameters(), config["model"]["hidden_dim"], 0)
    use_amp = bool(config.get("mixed_precision", True) and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    total_steps = int(config["total_steps"])
    batch_tokens = int(config["batch_tokens"])
    best_val_nll = float("inf")
    global_step = 0
    epoch = 0
    rng = random.Random(seed)
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    history_path = output_dir / "training_history.jsonl"

    while global_step < total_steps:
        epoch += 1
        model.train()
        train_loss_sum = 0.0
        train_tokens = 0.0
        train_batches = 0
        for batch in iter_batches(store, "train", batch_tokens, shuffle=True, rng=rng):
            if global_step >= total_steps:
                break
            features = _feature_batch(batch, metadata, device, na_model_utils)
            target_mask = _target_mask(features, metadata)
            tokens = float(target_mask.sum().detach().cpu())
            if tokens <= 0:
                continue
            optimizer.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                log_probs, _ = model(features)
                _, loss = na_model_utils.loss_smoothed(
                    features["S"],
                    log_probs,
                    target_mask,
                    {
                        "protein": features["protein_mask"].float(),
                        "dna": features["dna_mask"].float(),
                        "rna": features["rna_mask"].float(),
                    },
                    {
                        "protein": torch.tensor([1 if i in metadata.protein_restype_ints else 0 for i in range(33)], device=device, dtype=torch.float64),
                        "dna": torch.tensor([1 if i in metadata.dna_restype_ints else 0 for i in range(33)], device=device, dtype=torch.float64),
                        "rna": torch.tensor([1 if i in metadata.rna_restype_ints else 0 for i in range(33)], device=device, dtype=torch.float64),
                    },
                    {
                        "protein": metadata.num_protein_restypes,
                        "dna": metadata.num_dna_restypes,
                        "rna": metadata.num_rna_restypes,
                    },
                    weight=float(config["label_smoothing"]),
                    tokens=tokens,
                    num_letters=config["model"]["num_letters"],
                    ppm_mask=features["ppm_mask"],
                    aligned_ppm=features["aligned_ppm"],
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer.optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_norm"]))
            optimizer._step += 1
            optimizer._rate = optimizer.rate()
            for group in optimizer.param_groups:
                group["lr"] = optimizer._rate
            scaler.step(optimizer.optimizer)
            scaler.update()
            global_step += 1
            train_loss_sum += float(loss.detach().cpu()) * tokens
            train_tokens += tokens
            train_batches += 1
            if global_step % 100 == 0 or global_step == 1:
                LOGGER.info(
                    "epoch=%d step=%d train_smoothed_nll=%.5f lr=%.8g",
                    epoch, global_step, train_loss_sum / max(train_tokens, 1.0), optimizer._rate,
                )

        del features, target_mask, log_probs, loss
        if device.type == "cuda":
            torch.cuda.empty_cache()
        val_metrics = score_split(
            model, store, "val", metadata, device, batch_tokens, na_model_utils,
            seed + 100000 + epoch,
        )
        train_metrics = {
            "smoothed_nll": train_loss_sum / max(train_tokens, 1.0),
            "tokens": train_tokens,
            "batches": train_batches,
        }
        LOGGER.info(
            "epoch=%d step=%d train=%s val_nll=%.6f val_ppl=%.6f val_recovery=%.6f",
            epoch, global_step, train_metrics, val_metrics["nll"],
            val_metrics["perplexity"], val_metrics["recovery"],
        )
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "epoch": epoch,
                "global_step": global_step,
                "train": train_metrics,
                "validation": val_metrics,
            }) + "\n")

        payload = _checkpoint_payload(
            model, optimizer, scaler, config, epoch, global_step, best_val_nll,
            data_counts, val_metrics,
        )
        torch.save(payload, last_path)
        if val_metrics["nll"] < best_val_nll:
            best_val_nll = val_metrics["nll"]
            payload["best_val_nll"] = best_val_nll
            torch.save(payload, best_path)
            LOGGER.info("new_best_checkpoint=%s val_nll=%.6f", best_path, best_val_nll)

    LOGGER.info("training_complete best_checkpoint=%s", best_path)
    return best_path
