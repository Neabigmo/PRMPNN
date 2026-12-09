from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class GenerationResult:
    protein_sequence: torch.Tensor
    rna_sequence: torch.Tensor
    protein_step_logits: torch.Tensor
    rna_step_logits: torch.Tensor
    trace: list[dict[str, Any]]
    protein_prior_step_logits: torch.Tensor | None = None
    rna_prior_step_logits: torch.Tensor | None = None


def _model_inputs(batch: dict[str, Any], p_output, r_output,
                  protein_tokens: torch.Tensor, rna_tokens: torch.Tensor) -> dict[str, Any]:
    inputs = {
        "protein_prior_logits": p_output.logits,
        "rna_prior_logits": r_output.logits,
        "protein_decode": p_output.h_decode,
        "rna_decode": r_output.h_decode,
        "protein_struct": p_output.h_struct,
        "rna_struct": r_output.h_struct,
        "protein_tokens": protein_tokens,
        "rna_tokens": rna_tokens,
        "protein_visible": batch["protein_visible"],
        "rna_visible": batch["rna_visible"],
        "protein_rank": batch["protein_rank"],
        "rna_rank": batch["rna_rank"],
        "graph": batch["graph"],
    }
    # Some adapters use the immutable design mask to distinguish designable
    # positions from fixed context.  The regular interface-first evaluator
    # passes these explicitly; the generic autoregressive path must do the
    # same or its model-visible candidate set can drift with decode history.
    if getattr(batch.get("model"), "requires_design_masks", False):
        inputs["protein_design"] = batch["protein_design"]
        inputs["rna_design"] = batch["rna_design"]
    if getattr(batch.get("model"), "requires_structure_only_proposals", False):
        inputs["protein_structure_only_logits"] = batch[
            "protein_structure_only_logits"]
        inputs["rna_structure_only_logits"] = batch[
            "rna_structure_only_logits"]
        inputs["protein_structure_only_decode"] = batch[
            "protein_structure_only_decode"]
        inputs["rna_structure_only_decode"] = batch[
            "rna_structure_only_decode"]
    if getattr(batch.get("model"), "requires_fixed_partner_masks", False):
        inputs["protein_fixed"] = batch.get(
            "protein_fixed", batch["protein_visible"])
        inputs["rna_fixed"] = batch.get(
            "rna_fixed", batch["rna_visible"])
    return inputs


@torch.no_grad()
def generate_autoregressive(model, batch: dict[str, Any], *, temperature: float = 0.0,
                            seed: int = 0) -> GenerationResult:
    """Generate both polymers in the declared global decode order.

    Fixed residues retain their supplied values.  At every design step both
    frozen priors and the cross-polymer adapter are recomputed from only fixed
    or previously generated tokens.  Native future design tokens are never
    consumed by the logits used for sampling.
    """
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    required = {
        "protein_wrapper", "rna_wrapper", "protein_context", "rna_context",
        "protein_target", "rna_target", "protein_design", "rna_design",
        "protein_rank", "rna_rank", "protein_visible", "rna_visible", "graph",
    }
    missing = required - set(batch)
    if missing:
        raise KeyError(f"generation batch missing {sorted(missing)}")

    p_tokens = batch["protein_target"].clone()
    r_tokens = batch["rna_target"].clone()
    p_design = batch["protein_design"].bool()
    r_design = batch["rna_design"].bool()
    p_tokens[p_design] = 0
    r_tokens[r_design] = 0
    p_logits = torch.full((len(p_tokens), 20), torch.nan, device=p_tokens.device)
    r_logits = torch.full((len(r_tokens), 4), torch.nan, device=r_tokens.device)
    p_prior_logits = torch.full_like(p_logits, torch.nan)
    r_prior_logits = torch.full_like(r_logits, torch.nan)
    p_done = ~p_design
    r_done = ~r_design
    # The prior wrapper must see fixed residues *and* design residues that
    # have already been generated.  Keeping only the initial mask turns this
    # into repeated masked decoding: every newly generated same-side token is
    # hidden from the next prior pass.  The partner-condition masks are the
    # immutable base visibility; causal self-visibility is added below.
    p_prior_base = batch.get("protein_prior_visible", p_done).bool()
    r_prior_base = batch.get("rna_prior_visible", r_done).bool()
    generator = torch.Generator(device=p_tokens.device).manual_seed(seed)
    trace: list[dict[str, Any]] = []
    total = int(p_design.sum() + r_design.sum())
    # Reuse the exact causal prefix cache used by training.  Committing one
    # token changes the decoder state of the whole processed prefix in the
    # archived MPNN, so ``advance_rollout`` recomputes that prefix layer by
    # layer and is parity-audited against the full forward path.
    p_rollout = batch["protein_wrapper"].start_rollout(
        batch["protein_context"], p_tokens, p_prior_base,
        batch["protein_rank"], design_mask=p_design)
    r_rollout = batch["rna_wrapper"].start_rollout(
        batch["rna_context"], r_tokens, r_prior_base,
        batch["rna_rank"], design_mask=r_design)

    for rank in range(total):
        p_pos = torch.where(batch["protein_rank"] == rank)[0]
        r_pos = torch.where(batch["rna_rank"] == rank)[0]
        p_out = (batch["protein_wrapper"].advance_rollout(p_rollout, rank)
                 if len(p_pos) else p_rollout.output())
        r_out = (batch["rna_wrapper"].advance_rollout(r_rollout, rank)
                 if len(r_pos) else r_rollout.output())
        visible_batch = dict(batch)
        # Preserve the immutable conditioning mask separately from causal
        # visibility.  Generated residues are visible history, not fixed
        # partner identities; conflating the two silently hardens uncertain
        # generated partners to one-hot at evaluation time.
        visible_batch["protein_fixed"] = batch["protein_visible"]
        visible_batch["rna_fixed"] = batch["rna_visible"]
        visible_batch["protein_visible"] = batch["protein_visible"] | (p_done & p_design)
        visible_batch["rna_visible"] = batch["rna_visible"] | (r_done & r_design)
        visible_batch["model"] = model
        adapted = model(**_model_inputs(visible_batch, p_out, r_out, p_tokens, r_tokens))
        if len(p_pos) + len(r_pos) != 1:
            raise ValueError(f"global rank {rank} must identify exactly one design residue")
        side = "protein" if len(p_pos) else "rna"
        pos = int((p_pos if len(p_pos) else r_pos)[0])
        logits = adapted[f"{side}_logits"][pos]
        if temperature == 0:
            token = int(logits.argmax())
        else:
            token = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1,
                                          generator=generator))
        if side == "protein":
            p_tokens[pos] = token
            p_done[pos] = True
            p_logits[pos] = logits
            p_prior_logits[pos] = p_out.logits[pos]
            commit = torch.zeros_like(p_design)
            commit[pos] = True
            batch["protein_wrapper"].commit_rollout(p_rollout, commit, p_tokens)
        else:
            r_tokens[pos] = token
            r_done[pos] = True
            r_logits[pos] = logits
            r_prior_logits[pos] = r_out.logits[pos]
            commit = torch.zeros_like(r_design)
            commit[pos] = True
            batch["rna_wrapper"].commit_rollout(r_rollout, commit, r_tokens)
        trace.append({"rank": rank, "side": side, "position": pos, "token": token,
                      "log_probs": torch.log_softmax(logits, -1).cpu().tolist()})

    return GenerationResult(p_tokens, r_tokens, p_logits, r_logits, trace,
                            p_prior_logits, r_prior_logits)
