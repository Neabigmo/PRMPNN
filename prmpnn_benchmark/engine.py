from __future__ import annotations

import random
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .losses import (bilateral_decision_loss, conditioned_pairwise_contact_loss, contact_classification_loss,
                     interface_balanced_side_loss, multitask_loss, pairwise_contact_loss,
                     prior_anchored_side_loss, repair_gate_binary_loss,
                     target_scoped_acceptance_loss)


def _deranged_visible_tokens(tokens: torch.Tensor, visible: torch.Tensor,
                             vocab: int,
                             chain_labels: torch.Tensor | None = None) -> torch.Tensor:
    """Derange visible identities without moving tokens across chains."""
    changed = tokens.clone()
    labels = (torch.zeros_like(tokens, dtype=torch.long) if chain_labels is None
              else chain_labels.to(device=tokens.device, dtype=torch.long))
    if labels.shape != tokens.shape:
        raise ValueError("chain labels must match partner token shape")
    for chain in torch.unique(labels[visible.bool()]):
        indices = torch.where(visible.bool() & (labels == chain))[0]
        if not len(indices):
            continue
        proposal = (tokens[indices.roll(1)] if len(indices) > 1
                    else tokens[indices])
        collision = proposal == tokens[indices]
        proposal = torch.where(collision, (proposal + 1) % vocab, proposal)
        changed[indices] = proposal
    return changed


def _interface_priority_weight(loss_config: dict[str, Any]) -> float:
    """Read one unambiguous interface-priority weight.

    The old configuration had both a top-level value and a nested value; the
    nested zero silently disabled the declared top-level objective.  Keeping
    both keys for backwards-compatible config files is fine, but disagreeing
    values must be explicit rather than resolved by dictionary precedence.
    """
    configured = loss_config.get("losses", {})
    nested = configured.get("interface_priority")
    top = loss_config.get("interface_priority_weight")
    if nested is not None and top is not None and abs(float(nested) - float(top)) > 1e-12:
        raise ValueError(
            "interface priority weight is ambiguous: training.losses.interface_priority "
            f"({nested}) != training.interface_priority_weight ({top})")
    return float(nested if nested is not None else (top if top is not None else 0.0))


def _grad_norm(module: torch.nn.Module) -> float:
    values = [parameter.grad.detach().norm(2) ** 2 for parameter in module.parameters()
              if parameter.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def _named_grad_norm(model: torch.nn.Module, fragments: tuple[str, ...]) -> float:
    values = [parameter.grad.detach().norm(2) ** 2
              for name, parameter in model.named_parameters()
              if parameter.grad is not None and any(fragment in name for fragment in fragments)]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


def _hybrid_pair_auxiliary_loss(output: dict[str, torch.Tensor],
                                batch: dict[str, Any],
                                loss_config: dict[str, Any],
                                protein_prior_logits: torch.Tensor | None = None,
                                rna_prior_logits: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Add deployment-aligned pair supervision to the final AR state.

    The per-rank CE in the free-running loop trains exposure to generated
    history.  This small final-rank auxiliary keeps the interaction/contact
    objectives alive without retaining every rank's autograd graph.
    """
    loss = output["protein_logits"].sum() * 0.0
    details: dict[str, torch.Tensor] = {}
    edge = output.get("pair_edge_index")
    pair_mask_all = batch.get("pair_contact_mask")
    if edge is None or pair_mask_all is None:
        return loss, details
    configured = loss_config.get("losses", {})
    details["pair_contact_edges"] = pair_mask_all.bool().sum().to(
        output["protein_logits"].dtype)
    # In exact AR training, the frozen prior is refreshed after every
    # committed token.  The batch-level logits are only the initial state and
    # become stale by the final rank.  Falling back to them silently trained
    # pair compatibility against a different state distribution than the one
    # consumed by deployment.
    protein_prior_logits = (batch["protein_prior_logits"]
                            if protein_prior_logits is None
                            else protein_prior_logits)
    rna_prior_logits = (batch["rna_prior_logits"]
                        if rna_prior_logits is None
                        else rna_prior_logits)
    pair_weight = float(configured.get("raw_conditioned_pair",
                                      loss_config.get("pair_loss_weight", 0.0)))
    if pair_weight:
        from .v3_losses import raw_conditioned_pair_compatibility_loss
        pi, ri = edge
        edge_mask = pair_mask_all.bool()
        # A native categorical pair label is valid only when the opposite
        # residue is actually visible in this causal history.  Supervising a
        # hidden partner with its native identity turns the structure-only
        # proposal into label leakage/mislabelling and teaches the pair table
        # the wrong conditional distribution.
        p_mask = (edge_mask & batch["protein_design"][pi].bool()
                  & batch["rna_visible"][ri].bool())
        r_mask = (edge_mask & batch["rna_design"][ri].bool()
                  & batch["protein_visible"][pi].bool())
        if "protein_pair_active_edge" in output:
            p_mask = p_mask & output["protein_pair_active_edge"].bool()
        if "rna_pair_active_edge" in output:
            r_mask = r_mask & output["rna_pair_active_edge"].bool()
        # The loss names distributions by the *partner polymer*: its
        # ``protein_partner_distribution`` is the 20-way distribution used
        # while correcting RNA, and its ``rna_partner_distribution`` is the
        # 4-way distribution used while correcting Protein.  The adapter
        # exposes the same information from the target-side perspective, so
        # positional passing silently swapped 20 and 4 and only surfaced when
        # this previously-disabled auxiliary was enabled.  Use keywords to
        # make the directional contract unambiguous.
        pair_ce = raw_conditioned_pair_compatibility_loss(
            output["j_protein_raw"], output["j_rna_raw"], edge,
            protein_prior_logits, rna_prior_logits,
            batch["protein_target"], batch["rna_target"], p_mask, r_mask,
            protein_partner_distribution=output.get("rna_partner_distribution"),
            rna_partner_distribution=output.get("protein_partner_distribution"),
            protein_j_deployed=output.get("j_protein_deployed"),
            rna_j_deployed=output.get("j_rna_deployed"),
            repair_only=bool(configured.get("pair_repair_only", False)),
            standalone_compatibility=bool(configured.get(
                "pair_standalone_ce", False))).raw
        loss = loss + pair_weight * pair_ce
        details["loss_pair_ce"] = pair_ce
        repair_only = bool(configured.get("pair_repair_only", False))
        if repair_only:
            p_sites = p_mask & (
                protein_prior_logits[pi].argmax(-1)
                != batch["protein_target"][pi].long())
            r_sites = r_mask & (
                rna_prior_logits[ri].argmax(-1)
                != batch["rna_target"][ri].long())
        else:
            p_sites, r_sites = p_mask, r_mask
        details["pair_sites"] = pair_ce.new_tensor(int(p_sites.sum() + r_sites.sum()))
        details["pair_protein_causal_edges"] = p_mask.sum().to(
            output["protein_logits"].dtype)
        details["pair_rna_causal_edges"] = r_mask.sum().to(
            output["protein_logits"].dtype)
    # CE on a raw pair message can improve probability calibration without
    # crossing a frozen-prior decision boundary.  This branch supervises the
    # exact causal pair message only at prior-wrong designed sites, using the
    # refreshed prior from the current generated history.
    margin_weight = float(configured.get("raw_conditioned_pair_margin", 0.0))
    if margin_weight:
        edge = output.get("pair_edge_index")
        pair_mask_all = batch.get("pair_contact_mask")
        if edge is None or pair_mask_all is None:
            raise ValueError("raw_conditioned_pair_margin requires pair contact data")
        pi_all, ri_all = edge
        terms: list[torch.Tensor] = []

        def target_margin(values: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
            chosen = values.gather(1, labels[:, None]).squeeze(1)
            other = values.clone()
            other.scatter_(1, labels[:, None], float("-inf"))
            return chosen - other.max(-1).values

        p_mask = (pair_mask_all.bool()
                  & batch["protein_design"][pi_all].bool()
                  & batch["rna_visible"][ri_all].bool())
        if "protein_pair_active_edge" in output:
            p_mask = p_mask & output["protein_pair_active_edge"].bool()
        if bool(configured.get("pair_repair_only", False)):
            p_mask = p_mask & (
                protein_prior_logits[pi_all].argmax(-1)
                != batch["protein_target"][pi_all].long())
        if p_mask.any():
            pi, ri = pi_all[p_mask], ri_all[p_mask]
            partner = output["protein_partner_distribution"][p_mask].to(
                output["j_protein_raw"].dtype)
            message = torch.einsum("eab,eb->ea",
                                   output["j_protein_raw"][p_mask], partner)
            adapted = protein_prior_logits[pi].detach() + message
            labels = batch["protein_target"][pi].long()
            terms.append(F.relu(
                float(configured.get("protein_repair_margin", 0.30))
                - target_margin(adapted, labels)).mean())
        r_mask = (pair_mask_all.bool()
                  & batch["rna_design"][ri_all].bool()
                  & batch["protein_visible"][pi_all].bool())
        if "rna_pair_active_edge" in output:
            r_mask = r_mask & output["rna_pair_active_edge"].bool()
        if bool(configured.get("pair_repair_only", False)):
            r_mask = r_mask & (
                rna_prior_logits[ri_all].argmax(-1)
                != batch["rna_target"][ri_all].long())
        if r_mask.any():
            pi, ri = pi_all[r_mask], ri_all[r_mask]
            partner = output["rna_partner_distribution"][r_mask].to(
                output["j_rna_raw"].dtype)
            message = torch.einsum("eab,ea->eb",
                                   output["j_rna_raw"][r_mask], partner)
            adapted = rna_prior_logits[ri].detach() + message
            labels = batch["rna_target"][ri].long()
            terms.append(F.relu(
                float(configured.get("rna_repair_margin", 0.30))
                - target_margin(adapted, labels)).mean())
        if terms:
            margin_loss = torch.stack(terms).mean()
            loss = loss + margin_weight * margin_loss
            details["loss_pair_margin_repair"] = margin_loss
    # The raw edge message is not the deployed decision.  It is normalized,
    # scattered to target nodes, combined with the unary branch, and then
    # gated.  Supervise this exact aggregated pair residual as a separate
    # decision term; otherwise raw-pair training can improve an edge CE while
    # the quantity used by sequence decoding remains below the prior margin.
    deployed_margin_weight = float(
        configured.get("deployed_pair_margin_weight", 0.0))
    if deployed_margin_weight:
        terms: list[torch.Tensor] = []

        def deployed_margin(side: str, prior: torch.Tensor,
                            score: torch.Tensor, target: torch.Tensor,
                            design: torch.Tensor,
                            evidence: torch.Tensor) -> None:
            active = design.bool() & evidence.bool()
            active = active & (prior.argmax(-1) != target.long())
            if not active.any():
                return
            adapted = prior.detach()[active] + score[active]
            labels = target[active].long()
            chosen = adapted.gather(1, labels[:, None]).squeeze(1)
            other = adapted.clone()
            other.scatter_(1, labels[:, None], float("-inf"))
            terms.append(F.relu(
                float(configured.get(f"{side}_repair_margin", 0.30))
                - (chosen - other.max(-1).values)).mean())

        deployed_margin(
            "protein", protein_prior_logits,
            output["protein_logits"] - protein_prior_logits,
            batch["protein_target"], batch["protein_design"],
            _scope_evidence_mask(output["protein_evidence_mask"], batch,
                                 "protein", configured))
        deployed_margin(
            "rna", rna_prior_logits,
            output["rna_logits"] - rna_prior_logits,
            batch["rna_target"], batch["rna_design"],
            _scope_evidence_mask(output["rna_evidence_mask"], batch,
                                 "rna", configured))
        if terms:
            deployed_loss = torch.stack(terms).mean()
            loss = loss + deployed_margin_weight * deployed_loss
            details["loss_deployed_pair_margin"] = deployed_loss
    contrastive_weight = float(configured.get(
        "complex_contrastive", loss_config.get("complex_contrastive_weight", 0.0)))
    if contrastive_weight:
        from .v3_losses import complex_pair_contrastive_loss
        contrastive = torch.stack([complex_pair_contrastive_loss(
            output.get(key, output["j_raw"]), edge, batch["protein_target"],
            batch["rna_target"], batch.get("protein_chain_labels"),
            batch.get("rna_chain_labels"), pair_mask_all,
            margin=float(configured.get("complex_contrastive_margin", 0.5)),
            protein_prior_logits=batch.get("protein_prior_logits"),
            rna_prior_logits=batch.get("rna_prior_logits"),
            prior_mix=float(configured.get("complex_contrastive_prior_mix", 0.5))).raw
            for key in ("j_protein_raw", "j_rna_raw")]).mean()
        loss = loss + contrastive_weight * contrastive
        details["loss_complex_contrastive"] = contrastive
    contact_weight = float(configured.get(
        "contact_auxiliary", loss_config.get("contact_loss_weight", 0.0)))
    if contact_weight and "contact_logits" in output:
        contact = contact_classification_loss(output["contact_logits"], pair_mask_all)
        loss = loss + contact_weight * contact
        details["loss_contact_ce"] = contact
    priority_weight = _interface_priority_weight(loss_config)
    if priority_weight and "protein_priority_logits" in output:
        terms = []
        for side in ("protein", "rna"):
            design = batch[f"{side}_design"].bool()
            if not design.any():
                continue
            logits = output[f"{side}_priority_logits"][design]
            target = batch[f"{side}_interface"][design].to(logits.dtype)
            positives = target.sum()
            negatives = target.numel() - positives
            terms.append(torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target, pos_weight=(negatives / positives.clamp_min(1.0)).clamp(1.0, 20.0)))
        if terms:
            priority = torch.stack(terms).mean()
            loss = loss + priority_weight * priority
            details["loss_interface_priority"] = priority
    return loss, details


def _prior_refinement_pair_auxiliary_loss(
        output: dict[str, torch.Tensor], batch: dict[str, Any],
        loss_config: dict[str, Any], protein_prior_logits: torch.Tensor,
        rna_prior_logits: torch.Tensor, protein_fixed: torch.Tensor,
        rna_fixed: torch.Tensor, active: torch.Tensor,
        target_side: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Supervise the exact pair state for one hidden refinement site.

    The ordinary autoregressive path had pair auxiliaries, but the prior-first
    refinement path bypassed them entirely.  This helper uses the current
    generated/fixed partner masks, restricts edges to the one hidden target
    site, and keeps the Protein/RNA pair objectives independent.
    """
    if target_side not in {"protein", "rna"}:
        raise ValueError("target_side must be protein or rna")
    zero = output["protein_logits"].sum() * 0.0
    edge = output.get("pair_edge_index")
    contact = batch.get("pair_contact_mask")
    if edge is None or contact is None:
        return zero, {}
    configured = loss_config.get("losses", {})
    pi, ri = edge
    target_sites = active.bool() & _scope_evidence_mask(
        output[f"{target_side}_evidence_mask"], batch, target_side,
        configured)
    if target_side == "protein":
        p_mask = (contact.bool() & target_sites[pi]
                  & rna_fixed[ri].bool()
                  & output.get("protein_pair_active_edge",
                               torch.ones_like(contact, dtype=torch.bool)))
        r_mask = torch.zeros_like(p_mask)
    else:
        p_mask = torch.zeros_like(contact, dtype=torch.bool)
        r_mask = (contact.bool() & target_sites[ri]
                  & protein_fixed[pi].bool()
                  & output.get("rna_pair_active_edge",
                               torch.ones_like(contact, dtype=torch.bool)))
    loss = zero
    details: dict[str, torch.Tensor] = {
        "pair_sites": p_mask.sum().to(zero.dtype)
        + r_mask.sum().to(zero.dtype)}
    pair_weight = float(configured.get("raw_conditioned_pair",
                                      loss_config.get("pair_loss_weight", 0.0)))
    if pair_weight and (p_mask.any() or r_mask.any()):
        from .v3_losses import raw_conditioned_pair_compatibility_loss
        pair_term = raw_conditioned_pair_compatibility_loss(
            output["j_protein_raw"], output["j_rna_raw"], edge,
            protein_prior_logits, rna_prior_logits,
            batch["protein_target"], batch["rna_target"], p_mask, r_mask,
            protein_partner_distribution=output.get("rna_partner_distribution"),
            rna_partner_distribution=output.get("protein_partner_distribution"),
            protein_j_deployed=output.get("j_protein_deployed"),
            rna_j_deployed=output.get("j_rna_deployed"),
            repair_only=bool(configured.get("pair_repair_only", False)),
            standalone_compatibility=bool(configured.get(
                "pair_standalone_ce", False)))
        loss = loss + pair_weight * pair_term.raw
        details["loss_pair_ce"] = pair_term.raw
    margin_weight = float(configured.get("raw_conditioned_pair_margin", 0.0))
    if margin_weight and (p_mask.any() or r_mask.any()):
        if target_side == "protein":
            selected = p_mask
            prior = protein_prior_logits[pi[selected]]
            labels = batch["protein_target"][pi[selected]].long()
            if bool(configured.get("pair_repair_only", False)):
                selected = selected & (prior.argmax(-1) != labels)
            if selected.any():
                partner = output["rna_partner_distribution"][selected]
                message = torch.einsum("eab,eb->ea",
                                       output["j_protein_raw"][selected], partner)
                prior = protein_prior_logits[pi[selected]]
                labels = batch["protein_target"][pi[selected]].long()
                margin = (message.gather(1, labels[:, None]).squeeze(1)
                          - (message + prior.detach()).masked_fill(
                              F.one_hot(labels, message.shape[-1]).bool(),
                              float("-inf")).max(-1).values)
            else:
                margin = None
        else:
            selected = r_mask
            prior = rna_prior_logits[ri[selected]]
            labels = batch["rna_target"][ri[selected]].long()
            if bool(configured.get("pair_repair_only", False)):
                selected = selected & (prior.argmax(-1) != labels)
            if selected.any():
                partner = output["protein_partner_distribution"][selected]
                message = torch.einsum("eab,ea->eb",
                                       output["j_rna_raw"][selected], partner)
                prior = rna_prior_logits[ri[selected]]
                labels = batch["rna_target"][ri[selected]].long()
                margin = (message.gather(1, labels[:, None]).squeeze(1)
                          - (message + prior.detach()).masked_fill(
                              F.one_hot(labels, message.shape[-1]).bool(),
                              float("-inf")).max(-1).values)
            else:
                margin = None
        if margin is not None:
            pair_margin = F.relu(float(configured.get(
                f"{target_side}_repair_margin", 0.30)) - margin).mean()
            loss = loss + margin_weight * pair_margin
            details["loss_pair_margin_repair"] = pair_margin
    deployed_weight = float(configured.get("deployed_pair_margin_weight", 0.0))
    if deployed_weight:
        side_prior = (protein_prior_logits if target_side == "protein"
                      else rna_prior_logits)
        side_target = batch[f"{target_side}_target"].long()
        side_delta = output[f"{target_side}_logits"] - side_prior
        evidence = _scope_evidence_mask(
            output[f"{target_side}_evidence_mask"], batch, target_side,
            configured)
        selected = active.bool() & evidence & (
            side_prior.argmax(-1) != side_target)
        if selected.any():
            chosen = (side_prior.detach() + side_delta).gather(
                1, side_target[:, None]).squeeze(1)
            competitors = side_prior.detach() + side_delta
            competitors.scatter_(1, side_target[:, None], float("-inf"))
            deployed_margin = F.relu(
                float(configured.get(f"{target_side}_repair_margin", 0.30))
                - (chosen - competitors.max(-1).values)[selected]).mean()
            loss = loss + deployed_weight * deployed_margin
            details["loss_deployed_pair_margin"] = deployed_margin
    return loss, details


def _scope_evidence_mask(evidence: torch.Tensor, batch: dict[str, Any],
                         side: str,
                         configured: dict[str, Any]) -> torch.Tensor:
    """Apply supervision scope without forwarding native labels to the model."""
    scoped = evidence.bool()
    scope = str(configured.get("evidence_scope", "safe_cross"))
    if scope == "native_interface":
        return scoped & batch[f"{side}_interface"].bool()
    if scope == "interface_and_shell1":
        return scoped & (batch[f"{side}_shell"].long() <= 1)
    if scope != "safe_cross":
        raise ValueError(f"unsupported bilateral evidence scope: {scope}")
    return scoped


def _select_rank_budget(ranks: list[int], budget: int) -> list[int]:
    """Choose a deterministic first/middle/last rank subset for screen-only AR."""
    if budget <= 0 or len(ranks) <= budget:
        return ranks
    indices = torch.linspace(0, len(ranks) - 1, budget).round().long().tolist()
    return [ranks[index] for index in sorted(set(indices))]


def _autoregressive_model_inputs(batch: dict[str, Any], p_output, r_output,
                                 protein_tokens: torch.Tensor, rna_tokens: torch.Tensor,
                                 protein_visible: torch.Tensor,
                                 rna_visible: torch.Tensor,
                                 protein_fixed: torch.Tensor | None = None,
                                 rna_fixed: torch.Tensor | None = None) -> dict[str, Any]:
    inputs = {"protein_prior_logits": p_output.logits,
              "rna_prior_logits": r_output.logits,
              "protein_decode": p_output.h_decode,
              "rna_decode": r_output.h_decode,
              "protein_struct": p_output.h_struct,
              "rna_struct": r_output.h_struct,
              "protein_tokens": protein_tokens,
              "rna_tokens": rna_tokens,
              "protein_visible": protein_visible,
              "rna_visible": rna_visible,
              "protein_rank": batch["protein_rank"],
              "rna_rank": batch["rna_rank"],
              "graph": batch["graph"]}
    if protein_fixed is not None:
        inputs["protein_fixed"] = protein_fixed
    if rna_fixed is not None:
        inputs["rna_fixed"] = rna_fixed
    if getattr(batch.get("model"), "requires_design_masks", False):
        inputs["protein_design"] = batch["protein_design"]
        inputs["rna_design"] = batch["rna_design"]
    if getattr(batch.get("model"), "supports_interface_masks", False):
        inputs["protein_interface"] = batch["protein_model_interface"]
        inputs["rna_interface"] = batch["rna_model_interface"]
    if getattr(batch.get("model"), "requires_structure_only_proposals", False):
        inputs["protein_structure_only_logits"] = batch[
            "protein_structure_only_logits"]
        inputs["rna_structure_only_logits"] = batch[
            "rna_structure_only_logits"]
        inputs["protein_structure_only_decode"] = batch[
            "protein_structure_only_decode"]
        inputs["rna_structure_only_decode"] = batch[
            "rna_structure_only_decode"]
    return inputs


def _train_step_free_running(model: torch.nn.Module,
                             optimizer: torch.optim.Optimizer | dict[str, torch.optim.Optimizer],
                             batch: dict[str, Any], gradient_clip_norm: float,
                             loss_config: dict[str, Any]) -> dict[str, float | None]:
    """Train one example while exposing generated history to later ranks.

    Frozen priors are recomputed at every rank.  The current target token is
    supervised with cross-entropy, but the argmax token is detached and fed to
    subsequent ranks.  This deliberately measures the training/deployment
    mismatch without changing the benchmark split, task, mask, or decode order.
    Auxiliary pair/contact/priority losses are disabled for this diagnostic
    path so its effect is attributable to the free-running history exposure.
    """
    if not {"protein_wrapper", "rna_wrapper", "protein_context", "rna_context",
            "protein_prior_visible", "rna_prior_visible"}.issubset(batch):
        raise KeyError("free-running training requires causal prior batch fields")
    hybrid_auxiliary = bool(loss_config.get("hybrid_autoregressive", False))
    # ``train_prmpnn.py`` stores this switch under ``training.losses``.  The
    # exact AR path previously ignored it and always optimized token CE plus
    # the repair objective, even during a declared ``*_gate`` phase.  That
    # made gate calibration update against a different objective than the
    # checkpoint metadata claimed.  Read both locations for backwards
    # compatibility, with the nested loss configuration taking precedence.
    gate_only = bool(loss_config.get(
        "losses", {}).get("gate_only", loss_config.get("gate_only", False)))
    if (not hybrid_auxiliary and any(float(loss_config.get(key, 0.0)) != 0.0 for key in (
            "pair_loss_weight", "contact_loss_weight", "interface_priority_weight"))):
        raise ValueError("free-running diagnostic requires pair/contact/priority weights to be zero")
    model.train()
    independent_optimizers = isinstance(optimizer, dict)
    if independent_optimizers:
        for side_optimizer in optimizer.values():
            side_optimizer.zero_grad(set_to_none=True)
    else:
        optimizer.zero_grad(set_to_none=True)
    p_design = batch["protein_design"].bool()
    r_design = batch["rna_design"].bool()
    p_target = batch["protein_target"].long()
    r_target = batch["rna_target"].long()
    p_tokens = p_target.clone(); r_tokens = r_target.clone()
    p_tokens[p_design] = 0; r_tokens[r_design] = 0
    p_done = ~p_design; r_done = ~r_design
    # The frozen prior's visibility and the adapter's immutable fixed mask
    # are different state variables.  The prior may see a task-specific
    # conditioning sequence, while the adapter must know only which residues
    # are genuinely fixed; generated history is supplied separately below.
    p_prior_base = batch["protein_prior_visible"].bool()
    r_prior_base = batch["rna_prior_visible"].bool()
    p_fixed_base = batch["protein_visible"].bool()
    r_fixed_base = batch["rna_visible"].bool()
    p_visible_base = p_fixed_base
    r_visible_base = r_fixed_base
    # The priors are frozen, but their decoder state is causal.  Re-running
    # the full MPNN decoder from scratch at every rank is numerically correct
    # and was used as the reference implementation; it is also needlessly
    # expensive because ``FrozenMPNNWrapper`` already exposes an exact
    # prefix-state cache.  Start one cache per side and advance/commit it in
    # the same order as the generated tokens.  The cache preserves fixed-node
    # refreshes and never exposes native future design tokens, so this is a
    # throughput implementation of the same AR protocol rather than a
    # teacher-forced approximation.
    p_rollout = batch["protein_wrapper"].start_rollout(
        batch["protein_context"], p_tokens, p_prior_base,
        batch["protein_rank"], design_mask=p_design)
    r_rollout = batch["rna_wrapper"].start_rollout(
        batch["rna_context"], r_tokens, r_prior_base,
        batch["rna_rank"], design_mask=r_design)
    p_losses: list[torch.Tensor] = []; r_losses: list[torch.Tensor] = []
    optimized_loss_value = 0.0
    model_for_inputs = dict(batch); model_for_inputs["model"] = model
    total = int(p_design.sum() + r_design.sum())
    p_count = max(int(p_design.sum()), 1)
    r_count = max(int(r_design.sum()), 1)
    backward_started = False
    auxiliary_value = output_value = 0.0
    auxiliary_active_ranks = 0
    protein_counterfactual_value = 0.0
    rna_counterfactual_value = 0.0
    protein_rms = 0.0
    rna_rms = 0.0
    protein_evidence_tokens = 0
    rna_evidence_tokens = 0
    protein_prior_wrong_evidence = 0
    rna_prior_wrong_evidence = 0
    protein_scale = rna_scale = None
    auxiliary_detail_sums: dict[str, float] = {}
    auxiliary_detail_counts: dict[str, int] = {}
    ranks = sorted(set(batch["protein_rank"][p_design].tolist()
                       + batch["rna_rank"][r_design].tolist()))
    last_rank = max(ranks)
    # A joint rollout is one training example with two independent heads.  All
    # side losses, including the decision loss, must receive the same 1/2
    # task factor.  Previously CE was halved but decision loss was not, making
    # the effective joint objective side- and rank-dependent.
    p_task_factor = 1.0 if not r_design.any() else 0.5
    r_task_factor = 1.0 if not p_design.any() else 0.5
    p_output = r_output = None
    for rank in ranks:
        p_pos = torch.where(p_design & (batch["protein_rank"] == rank))[0]
        r_pos = torch.where(r_design & (batch["rna_rank"] == rank))[0]
        p_output = batch["protein_wrapper"].advance_rollout(p_rollout, rank)
        r_output = batch["rna_wrapper"].advance_rollout(r_rollout, rank)
        p_visible = p_visible_base | (p_done & p_design)
        r_visible = r_visible_base | (r_done & r_design)
        rank_model_inputs = _autoregressive_model_inputs(
            model_for_inputs, p_output, r_output, p_tokens, r_tokens,
            p_visible, r_visible, p_fixed_base, r_fixed_base)
        output = model(**rank_model_inputs)
        counterfactual_outputs: dict[str, dict[str, torch.Tensor]] = {}
        counterfactual_weight = float(
            loss_config.get("losses", {}).get(
                "counterfactual_partner_weight", 0.0))
        if counterfactual_weight and not gate_only:
            if counterfactual_weight < 0.0:
                raise ValueError("counterfactual_partner_weight must be non-negative")
            # One directional intervention per prediction head.  The former
            # AR implementation changed both polymers in one pass, including
            # the target's own fixed/generated history.  That confounded
            # partner compatibility with a changed target autoregressive
            # state.  Hold the target bit-identical and alter only its partner.
            for target, partner, vocab in (("protein", "rna", 4),
                                            ("rna", "protein", 20)):
                tokens = rank_model_inputs[f"{partner}_tokens"]
                visible = rank_model_inputs[f"{partner}_visible"].bool()
                indices = torch.where(visible)[0]
                if len(indices):
                    counterfactual_inputs = dict(rank_model_inputs)
                    counterfactual_inputs[f"{partner}_tokens"] = (
                        _deranged_visible_tokens(
                            tokens, visible, vocab,
                            batch.get(f"{partner}_chain_labels")))
                    counterfactual_outputs[target] = model(**counterfactual_inputs)
        protein_rms += float(output["protein_delta"].detach().square().mean().sqrt())
        rna_rms += float(output["rna_delta"].detach().square().mean().sqrt())
        protein_scale = output.get("protein_correction_scale")
        rna_scale = output.get("rna_correction_scale")
        if len(p_pos) + len(r_pos) < 1:
            raise ValueError("free-running decode rank must identify at least one residue")
        p_group = output["protein_logits"].sum() * 0.0
        r_group = output["rna_logits"].sum() * 0.0
        rollout_decision_weight = float(
            loss_config.get("free_running_decision_weight", 1.0))
        if len(p_pos):
            if not gate_only:
                token_loss = torch.nn.functional.cross_entropy(
                    output["protein_logits"][p_pos], p_target[p_pos])
                p_losses.append(token_loss.detach())
                p_weight = float(loss_config.get("losses", {}).get("protein_ce", 1.0))
                scale = p_weight * (1.0 if not r_design.any() else 0.5) / p_count
                p_group = p_group + token_loss * scale * len(p_pos)
            if rollout_decision_weight and "protein_evidence_mask" in output:
                configured = loss_config.get("losses", {})
                p_evidence = _scope_evidence_mask(
                    output["protein_evidence_mask"], batch, "protein", configured)
                if gate_only:
                    # Eligibility is learned before correction and needs both
                    # interface positives and safe non-interface negatives.
                    p_evidence = output["protein_evidence_mask"].bool()
                p_active = torch.zeros_like(p_design)
                p_active[p_pos] = True
                p_decision, p_parts = bilateral_decision_loss(
                    output["protein_logits"], p_output.logits,
                    p_target, p_active, p_evidence,
                    float(configured.get("protein_repair_margin", 0.30)),
                    float(configured.get("protein_preserve_floor", 0.05)),
                    float(configured.get("protein_preserve_cap", 2.0)),
                    float(configured.get("protein_repair_ce_weight",
                                         configured.get("repair_ce_weight", 0.25))),
                    float(configured.get("residual_l2_weight", 0.01)),
                    output.get("protein_repair_gate_logits"),
                    float(configured.get("protein_repair_gate_weight",
                                       configured.get("repair_gate_weight", 0.0))),
                    gate_only,
                    float(configured.get("protein_candidate_pairwise_weight",
                                         configured.get("candidate_pairwise_weight", 0.0))),
                    float(configured.get("protein_candidate_pairwise_margin",
                                         configured.get("candidate_pairwise_margin", 0.30))),
                    float(configured.get("protein_candidate_pairwise_cap",
                                         configured.get("candidate_pairwise_cap", 1.0))),
                    float(configured.get("protein_preserve_kl_weight",
                                         configured.get("preserve_kl_weight", 0.0))),
                    str(configured.get("protein_repair_gate_target",
                                       configured.get("repair_gate_target", "prior_wrong"))),
                    output.get("protein_candidate_logits"),
                    batch["protein_interface"].bool(),
                    gate_positive_weight=float(configured.get(
                        "protein_gate_positive_weight",
                        configured.get("gate_positive_weight", 1.0))))
                p_sites = (p_active & p_evidence).sum()
                p_total_sites = (p_design & p_evidence).sum()
                protein_evidence_tokens += int(p_sites.detach())
                protein_prior_wrong_evidence += int(
                    (p_active & p_evidence
                     & (p_output.logits.argmax(-1) != p_target)).sum().detach())
                p_group = p_group + rollout_decision_weight * p_task_factor * p_decision * (
                    p_sites.to(p_decision.dtype)
                    / p_total_sites.clamp_min(1).to(p_decision.dtype))
            if "protein" in counterfactual_outputs:
                labels = p_target[p_pos]
                # Learn identity-conditioned compatibility before the frozen
                # eligibility gate; otherwise rejected nodes have no gradient.
                native = (p_output.logits + output["protein_candidate_delta"])[p_pos]
                mismatch = (p_output.logits + counterfactual_outputs["protein"][
                    "protein_candidate_delta"])[p_pos]
                native_target = native.gather(1, labels[:, None]).squeeze(1)
                mismatch_target = mismatch.gather(1, labels[:, None]).squeeze(1)
                native_other = native.clone()
                mismatch_other = mismatch.clone()
                native_other.scatter_(1, labels[:, None], float("-inf"))
                mismatch_other.scatter_(1, labels[:, None], float("-inf"))
                native_margin = native_target - native_other.max(-1).values
                mismatch_margin = mismatch_target - mismatch_other.max(-1).values
                advantage = native_margin - mismatch_margin
                required = float(configured.get(
                    "counterfactual_partner_margin", 0.10))
                cf_loss = F.softplus(required - advantage).mean()
                protein_counterfactual_value += float(cf_loss.detach())
                p_group = p_group + counterfactual_weight * p_task_factor * cf_loss * (
                    len(p_pos) / p_count)
        if len(r_pos):
            if not gate_only:
                token_loss = torch.nn.functional.cross_entropy(
                    output["rna_logits"][r_pos], r_target[r_pos])
                r_losses.append(token_loss.detach())
                r_weight = float(loss_config.get("losses", {}).get("rna_ce", 1.0))
                scale = r_weight * (1.0 if not p_design.any() else 0.5) / r_count
                r_group = r_group + token_loss * scale * len(r_pos)
            if rollout_decision_weight and "rna_evidence_mask" in output:
                configured = loss_config.get("losses", {})
                r_evidence = _scope_evidence_mask(
                    output["rna_evidence_mask"], batch, "rna", configured)
                if gate_only:
                    r_evidence = output["rna_evidence_mask"].bool()
                r_active = torch.zeros_like(r_design)
                r_active[r_pos] = True
                r_decision, r_parts = bilateral_decision_loss(
                    output["rna_logits"], r_output.logits,
                    r_target, r_active, r_evidence,
                    float(configured.get("rna_repair_margin", 0.30)),
                    float(configured.get("rna_preserve_floor", 0.05)),
                    float(configured.get("rna_preserve_cap", 2.0)),
                    float(configured.get("rna_repair_ce_weight",
                                         configured.get("repair_ce_weight", 0.25))),
                    float(configured.get("residual_l2_weight", 0.01)),
                    output.get("rna_repair_gate_logits"),
                    float(configured.get("rna_repair_gate_weight",
                                       configured.get("repair_gate_weight", 0.0))),
                    gate_only,
                    float(configured.get("rna_candidate_pairwise_weight",
                                         configured.get("candidate_pairwise_weight", 0.0))),
                    float(configured.get("rna_candidate_pairwise_margin",
                                         configured.get("candidate_pairwise_margin", 0.30))),
                    float(configured.get("rna_candidate_pairwise_cap",
                                         configured.get("candidate_pairwise_cap", 1.0))),
                    float(configured.get("rna_preserve_kl_weight",
                                         configured.get("preserve_kl_weight", 0.0))),
                    str(configured.get("rna_repair_gate_target",
                                       configured.get("repair_gate_target", "prior_wrong"))),
                    output.get("rna_candidate_logits"),
                    batch["rna_interface"].bool(),
                    gate_positive_weight=float(configured.get(
                        "rna_gate_positive_weight",
                        configured.get("gate_positive_weight", 1.0))))
                r_sites = (r_active & r_evidence).sum()
                r_total_sites = (r_design & r_evidence).sum()
                rna_evidence_tokens += int(r_sites.detach())
                rna_prior_wrong_evidence += int(
                    (r_active & r_evidence
                     & (r_output.logits.argmax(-1) != r_target)).sum().detach())
                r_group = r_group + rollout_decision_weight * r_task_factor * r_decision * (
                    r_sites.to(r_decision.dtype)
                    / r_total_sites.clamp_min(1).to(r_decision.dtype))
            if "rna" in counterfactual_outputs:
                labels = r_target[r_pos]
                native = (r_output.logits + output["rna_candidate_delta"])[r_pos]
                mismatch = (r_output.logits + counterfactual_outputs["rna"][
                    "rna_candidate_delta"])[r_pos]
                native_target = native.gather(1, labels[:, None]).squeeze(1)
                mismatch_target = mismatch.gather(1, labels[:, None]).squeeze(1)
                native_other = native.clone()
                mismatch_other = mismatch.clone()
                native_other.scatter_(1, labels[:, None], float("-inf"))
                mismatch_other.scatter_(1, labels[:, None], float("-inf"))
                native_margin = native_target - native_other.max(-1).values
                mismatch_margin = mismatch_target - mismatch_other.max(-1).values
                advantage = native_margin - mismatch_margin
                required = float(configured.get(
                    "counterfactual_partner_margin", 0.10))
                cf_loss = F.softplus(required - advantage).mean()
                rna_counterfactual_value += float(cf_loss.detach())
                r_group = r_group + counterfactual_weight * r_task_factor * cf_loss * (
                    len(r_pos) / r_count)
        if hybrid_auxiliary and not gate_only:
            # Supervise only the positions predicted under this exact history.
            # The last-rank state cannot supervise earlier target positions:
            # its decoder already contains their committed identities.
            auxiliary_batch = dict(batch)
            # ``batch[side_visible]`` describes the initial conditioning
            # state. During an exact free-running rollout, already committed
            # tokens are additional visible partner evidence. Passing the
            # stale batch masks here silently reduced the native edge masks to
            # zero for most ranks, so the pair head was trained on almost no
            # causal interface states despite the model receiving them in its
            # forward input. Use the same per-rank visibility that produced
            # ``output`` above; this keeps pair supervision and deployment on
            # one information state.
            auxiliary_batch["protein_visible"] = p_visible.detach()
            auxiliary_batch["rna_visible"] = r_visible.detach()
            for side, positions in (("protein", p_pos), ("rna", r_pos)):
                active = torch.zeros_like(batch[f"{side}_design"])
                active[positions] = True
                auxiliary_batch[f"{side}_design"] = active
            auxiliary, rank_auxiliary_details = _hybrid_pair_auxiliary_loss(
                output, auxiliary_batch, loss_config,
                protein_prior_logits=p_output.logits,
                rna_prior_logits=r_output.logits)
            rank_auxiliary_value = float(auxiliary.detach())
            auxiliary_value += rank_auxiliary_value
            # Preserve the full AR trajectory in the audit record.  The old
            # code overwrote this dictionary at every rank, so a pair-active
            # early rank was reported as zero whenever the final rank had no
            # causal pair edge.  Counts are summed; loss-like diagnostics are
            # averaged over ranks on which the auxiliary was non-zero or had
            # at least one supervised pair site.
            rank_pair_sites = float(rank_auxiliary_details.get(
                "pair_sites", auxiliary.new_zeros(())).detach())
            rank_is_active = rank_pair_sites > 0.0 or rank_auxiliary_value != 0.0
            auxiliary_active_ranks += int(rank_is_active)
            for key, value in rank_auxiliary_details.items():
                scalar = float(value.detach())
                if key.startswith("loss_"):
                    if rank_is_active:
                        auxiliary_detail_sums[key] = auxiliary_detail_sums.get(key, 0.0) + scalar
                        auxiliary_detail_counts[key] = auxiliary_detail_counts.get(key, 0) + 1
                else:
                    auxiliary_detail_sums[key] = auxiliary_detail_sums.get(key, 0.0) + scalar
            auxiliary = float(loss_config.get(
                "hybrid_auxiliary_weight", 1.0)) * auxiliary
            if len(p_pos):
                p_group = p_group + auxiliary * len(p_pos) / total
            if len(r_pos):
                r_group = r_group + auxiliary * len(r_pos) / total
        optimized_loss_value += float((p_group + r_group).detach())
        if independent_optimizers:
            if len(p_pos) and p_group.requires_grad:
                p_group.backward(retain_graph=bool(len(r_pos)))
                backward_started = True
            if len(r_pos) and r_group.requires_grad:
                r_group.backward()
                backward_started = True
        else:
            combined_group = p_group + r_group
            if combined_group.requires_grad:
                combined_group.backward(); backward_started = True
        if len(p_pos):
            next_tokens = p_tokens.clone()
            next_tokens[p_pos] = output["protein_logits"][p_pos].argmax(-1).detach()
            p_commit = torch.zeros_like(p_design)
            p_commit[p_pos] = True
            batch["protein_wrapper"].commit_rollout(
                p_rollout, p_commit, next_tokens)
            p_tokens = next_tokens; next_done = p_done.clone(); next_done[p_pos] = True; p_done = next_done
        if len(r_pos):
            next_tokens = r_tokens.clone()
            next_tokens[r_pos] = output["rna_logits"][r_pos].argmax(-1).detach()
            r_commit = torch.zeros_like(r_design)
            r_commit[r_pos] = True
            batch["rna_wrapper"].commit_rollout(
                r_rollout, r_commit, next_tokens)
            r_tokens = next_tokens; next_done = r_done.clone(); next_done[r_pos] = True; r_done = next_done
    p_loss = torch.stack(p_losses).mean() if p_losses else None
    r_loss = torch.stack(r_losses).mean() if r_losses else None
    # A diagnostic rank budget may sample ranks from only one polymer in a
    # joint task.  The optimized per-rank losses above remain valid; reporting
    # must not pretend the omitted side was an invalid task batch.
    reported = [value for value in (p_loss, r_loss) if value is not None]
    loss = torch.stack(reported).mean() if reported else output["protein_logits"].sum() * 0.0
    if not backward_started:
        loss = loss + sum(parameter.sum() * 0.0 for parameter in model.parameters())
        loss.backward()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite free-running training loss")
    if independent_optimizers:
        groups = model.trainable_parameter_groups()
        p_parameters = [p for p in groups["protein"] if p.requires_grad]
        r_parameters = [p for p in groups["rna"] if p.requires_grad]
        p_grad = float(torch.nn.utils.clip_grad_norm_(
            p_parameters, gradient_clip_norm)) if p_parameters else 0.0
        r_grad = float(torch.nn.utils.clip_grad_norm_(
            r_parameters, gradient_clip_norm)) if r_parameters else 0.0
        optimizer["protein"].step()
        optimizer["rna"].step()
        total_grad = (p_grad * p_grad + r_grad * r_grad) ** 0.5
    else:
        total_grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm))
        optimizer.step()
        p_grad = r_grad = total_grad
    return {"loss_total": optimized_loss_value,
            "loss_protein": float(p_loss.detach()) if p_loss is not None else None,
            "loss_rna": float(r_loss.detach()) if r_loss is not None else None,
            "grad_norm_total_before_clip": total_grad,
            "grad_norm_protein_direction": p_grad,
            "grad_norm_rna_direction": r_grad,
            "protein_correction_rms": protein_rms / max(len(ranks), 1),
            "rna_correction_rms": rna_rms / max(len(ranks), 1),
            "protein_learned_scale": (float(protein_scale.detach())
                                       if protein_scale is not None else None),
            "rna_learned_scale": (float(rna_scale.detach())
                                   if rna_scale is not None else None),
            "protein_evidence_tokens": protein_evidence_tokens,
            "rna_evidence_tokens": rna_evidence_tokens,
            "protein_prior_wrong_evidence": protein_prior_wrong_evidence,
            "rna_prior_wrong_evidence": rna_prior_wrong_evidence,
            "loss_pair_ce": 0.0, "pair_sites": 0, "loss_contact_ce": 0.0,
            "free_running_tokens": total,
            "loss_hybrid_auxiliary": (
                auxiliary_value / max(auxiliary_active_ranks, 1)),
            "pair_auxiliary_active_ranks": auxiliary_active_ranks,
            "loss_protein_counterfactual": (
                protein_counterfactual_value / max(len(ranks), 1)),
            "loss_rna_counterfactual": (
                rna_counterfactual_value / max(len(ranks), 1)),
            **{
                key: (value / max(auxiliary_detail_counts.get(key, 1), 1)
                      if key.startswith("loss_") else value)
                for key, value in auxiliary_detail_sums.items()
            }}


def _train_step_adapter_free_running(model: torch.nn.Module,
                                     optimizer: torch.optim.Optimizer | dict[str, torch.optim.Optimizer],
                                     batch: dict[str, Any],
                                     gradient_clip_norm: float,
                                     loss_config: dict[str, Any]) -> dict[str, float | None]:
    """Train against the actual generated prefix.

    Frozen prior decoder states and logits are recomputed at every decode rank
    from the currently committed tokens.  The full wrapper pass is intentional:
    the archived MPNN layer has a bidirectional fixed-context state update, so
    a local rank cache is not algebraically equivalent after a generated token
    becomes visible.  Native teacher-forced hidden states are never substituted
    for the generated prefix.
    """
    model.train()
    independent_optimizers = isinstance(optimizer, dict)
    if independent_optimizers:
        for side_optimizer in optimizer.values():
            side_optimizer.zero_grad(set_to_none=True)
    else:
        optimizer.zero_grad(set_to_none=True)
    p_design = batch["protein_design"].bool()
    r_design = batch["rna_design"].bool()
    p_target = batch["protein_target"].long()
    r_target = batch["rna_target"].long()
    p_tokens = p_target.clone(); r_tokens = r_target.clone()
    p_tokens[p_design] = 0; r_tokens[r_design] = 0
    p_done = ~p_design; r_done = ~r_design
    p_prior_base = batch["protein_prior_visible"].bool()
    r_prior_base = batch["rna_prior_visible"].bool()
    p_fixed_base = batch["protein_visible"].bool()
    r_fixed_base = batch["rna_visible"].bool()
    p_wrapper = batch.get("protein_wrapper")
    r_wrapper = batch.get("rna_wrapper")
    legacy_p_output = SimpleNamespace(
        logits=batch["protein_prior_logits"].detach(),
        h_decode=batch["protein_decode"].detach(),
        h_struct=batch["protein_struct"].detach())
    legacy_r_output = SimpleNamespace(
        logits=batch["rna_prior_logits"].detach(),
        h_decode=batch["rna_decode"].detach(),
        h_struct=batch["rna_struct"].detach())
    p_losses: list[torch.Tensor] = []; r_losses: list[torch.Tensor] = []
    total = int(p_design.sum() + r_design.sum())
    processed_tokens = 0
    p_count = max(int(p_design.sum()), 1)
    r_count = max(int(r_design.sum()), 1)
    model_inputs = {key: batch[key] for key in (
        "protein_rank", "rna_rank", "graph")}
    if getattr(model, "requires_design_masks", False):
        model_inputs["protein_design"] = p_design
        model_inputs["rna_design"] = r_design
    if getattr(model, "supports_interface_masks", False):
        model_inputs["protein_interface"] = batch["protein_model_interface"]
        model_inputs["rna_interface"] = batch["rna_model_interface"]
    if getattr(model, "requires_structure_only_proposals", False):
        model_inputs["protein_structure_only_logits"] = batch[
            "protein_structure_only_logits"]
        model_inputs["rna_structure_only_logits"] = batch[
            "rna_structure_only_logits"]
        model_inputs["protein_structure_only_decode"] = batch[
            "protein_structure_only_decode"]
        model_inputs["rna_structure_only_decode"] = batch[
            "rna_structure_only_decode"]
    backward_started = False
    optimized_loss_value = 0.0
    hybrid_auxiliary = bool(loss_config.get("hybrid_autoregressive", False))
    rollout_decision_weight = float(
        loss_config.get("free_running_decision_weight", 1.0))
    configured = loss_config.get("losses", {})
    phase = str(loss_config.get("phase", ""))
    # The deployed path is the only path that may receive sequence loss.  The
    # old implementation trained ``candidate_logits`` during joint fine-tune
    # and then evaluated ``protein_logits``/``rna_logits`` after a separate
    # gate.  That left a trainable correction and a frozen gate with different
    # objectives.  Gate phases are explicit; all other phases train the
    # deployed residual path.  In particular, a delta phase must not optimize
    # an ungated residual while rolling out tokens with the gated logits: that
    # creates a second train/deployment mismatch in the generated prefix.
    gate_only = phase.endswith("_gate") or phase == "joint_gate"
    auxiliary_value = 0.0
    auxiliary_details: dict[str, torch.Tensor] = {}
    protein_rms = 0.0
    rna_rms = 0.0
    protein_evidence_tokens = 0
    rna_evidence_tokens = 0
    protein_prior_wrong_evidence = 0
    rna_prior_wrong_evidence = 0
    ranks = sorted(set(batch["protein_rank"][p_design].tolist()
                       + batch["rna_rank"][r_design].tolist()))
    rank_budget = int(loss_config.get("free_running_rank_budget", 0))
    ranks = _select_rank_budget(ranks, rank_budget)
    last_rank = max(ranks)
    for rank in ranks:
        p_visible_now = p_fixed_base | (p_done & p_design)
        r_visible_now = r_fixed_base | (r_done & r_design)
        # Full recomputation is the only admitted exact path for the archived
        # prior semantics; the local cache audit is intentionally not used.
        p_output = (p_wrapper.forward_teacher_forced(
                        batch["protein_context"], p_tokens,
                        p_prior_base | (p_done & p_design),
                        batch["protein_rank"], design_mask=p_design)
                    if hasattr(p_wrapper, "forward_teacher_forced") else legacy_p_output)
        r_output = (r_wrapper.forward_teacher_forced(
                        batch["rna_context"], r_tokens,
                        r_prior_base | (r_done & r_design),
                        batch["rna_rank"], design_mask=r_design)
                    if hasattr(r_wrapper, "forward_teacher_forced") else legacy_r_output)
        model_inputs.update({
            "protein_prior_logits": p_output.logits,
            "rna_prior_logits": r_output.logits,
            "protein_decode": p_output.h_decode,
            "rna_decode": r_output.h_decode,
            "protein_struct": p_output.h_struct,
            "rna_struct": r_output.h_struct,
            "protein_tokens": p_tokens,
            "rna_tokens": r_tokens,
            "protein_visible": p_visible_now,
            "rna_visible": r_visible_now,
            # The adapter must know which generated positions are already
            # committed; passing the original static mask was a causal bug.
            # ``*_fixed`` is the immutable conditioning mask.  Generated
            # tokens are visible history, but must remain probabilistic
            # partner context rather than being silently hardened to one-hot.
            "protein_fixed": p_fixed_base,
            "rna_fixed": r_fixed_base,
        })
        output = model(**model_inputs)
        p_pos = torch.where(p_design & (batch["protein_rank"] == rank))[0]
        r_pos = torch.where(r_design & (batch["rna_rank"] == rank))[0]
        if len(p_pos) + len(r_pos) < 1:
            raise ValueError("adapter free-running decode rank must identify at least one residue")
        processed_tokens += len(p_pos) + len(r_pos)
        p_group = output["protein_logits"].sum() * 0.0
        r_group = output["rna_logits"].sum() * 0.0
        protein_rms += float(output["protein_delta"].detach().square().mean().sqrt())
        rna_rms += float(output["rna_delta"].detach().square().mean().sqrt())
        if len(p_pos):
            p_train_pos = p_pos if not gate_only else p_pos[:0]
            p_training_logits = output["protein_logits"]
        if len(p_pos) and len(p_train_pos):
            token_loss = torch.nn.functional.cross_entropy(
                p_training_logits[p_train_pos], p_target[p_train_pos])
            p_losses.append(token_loss.detach())
            p_weight = float(loss_config.get("losses", {}).get("protein_ce", 1.0))
            p_group = p_group + token_loss * (
                p_weight * (1.0 if not r_design.any() else 0.5) / p_count) * len(p_train_pos)
        # Gate calibration must still receive the decision loss when token CE
        # is disabled.  The previous nesting made every gate-only update a
        # zero loss because ``p_train_pos`` is intentionally empty there.
        if (len(p_pos) and rollout_decision_weight
                and "protein_evidence_mask" in output):
            p_evidence = _scope_evidence_mask(
                output["protein_evidence_mask"], batch, "protein", configured)
            if gate_only:
                p_evidence = output["protein_evidence_mask"].bool()
            p_active = torch.zeros_like(p_design)
            p_active[p_pos] = True
            p_decision, _ = bilateral_decision_loss(
                output["protein_logits"],
                p_output.logits,
                p_target, p_active, p_evidence,
                float(configured.get("protein_repair_margin", 0.30)),
                float(configured.get("protein_preserve_floor", 0.05)),
                float(configured.get("protein_preserve_cap", 2.0)),
                float(configured.get("protein_repair_ce_weight",
                                     configured.get("repair_ce_weight", 0.25))),
                float(configured.get("residual_l2_weight", 0.01)),
                output.get("protein_repair_gate_logits"),
                float(configured.get("protein_repair_gate_weight",
                                     configured.get("repair_gate_weight", 1.0))),
                gate_only,
                float(configured.get("protein_candidate_pairwise_weight",
                                     configured.get("candidate_pairwise_weight", 0.0))),
                float(configured.get("protein_candidate_pairwise_margin",
                                     configured.get("candidate_pairwise_margin", 0.30))),
                float(configured.get("protein_candidate_pairwise_cap",
                                     configured.get("candidate_pairwise_cap", 1.0))),
                float(configured.get("protein_preserve_kl_weight",
                                     configured.get("preserve_kl_weight", 0.0))),
                str(configured.get("protein_repair_gate_target",
                                   configured.get("repair_gate_target", "prior_wrong"))),
                output.get("protein_candidate_logits"),
                batch["protein_interface"].bool(),
                gate_positive_weight=float(configured.get(
                    "protein_gate_positive_weight",
                    configured.get("gate_positive_weight", 1.0))))
            p_sites = (p_active & p_evidence).sum()
            p_total_sites = (p_design & p_evidence).sum()
            protein_evidence_tokens += int(p_sites.detach())
            protein_prior_wrong_evidence += int(
                (p_active & p_evidence
                 & (p_output.logits.argmax(-1) != p_target)).sum().detach())
            p_group = p_group + rollout_decision_weight * p_task_factor * p_decision * (
                p_sites.to(p_decision.dtype)
                / p_total_sites.clamp_min(1).to(p_decision.dtype))
        if len(p_pos):
            p_next = p_tokens.clone()
            p_next[p_pos] = output["protein_logits"][p_pos].argmax(-1).detach()
            p_tokens = p_next
            p_next_done = p_done.clone(); p_next_done[p_pos] = True; p_done = p_next_done
        if len(r_pos):
            r_train_pos = r_pos if not gate_only else r_pos[:0]
            r_training_logits = output["rna_logits"]
        if len(r_pos) and len(r_train_pos):
            token_loss = torch.nn.functional.cross_entropy(
                r_training_logits[r_train_pos], r_target[r_train_pos])
            r_losses.append(token_loss.detach())
            r_weight = float(loss_config.get("losses", {}).get("rna_ce", 1.0))
            r_group = r_group + token_loss * (
                r_weight * (1.0 if not p_design.any() else 0.5) / r_count) * len(r_train_pos)
        if (len(r_pos) and rollout_decision_weight
                and "rna_evidence_mask" in output):
            r_evidence = _scope_evidence_mask(
                output["rna_evidence_mask"], batch, "rna", configured)
            if gate_only:
                r_evidence = output["rna_evidence_mask"].bool()
            r_active = torch.zeros_like(r_design)
            r_active[r_pos] = True
            r_decision, _ = bilateral_decision_loss(
                output["rna_logits"],
                r_output.logits,
                r_target, r_active, r_evidence,
                float(configured.get("rna_repair_margin", 0.30)),
                float(configured.get("rna_preserve_floor", 0.05)),
                float(configured.get("rna_preserve_cap", 2.0)),
                float(configured.get("rna_repair_ce_weight",
                                     configured.get("repair_ce_weight", 0.25))),
                float(configured.get("residual_l2_weight", 0.01)),
                output.get("rna_repair_gate_logits"),
                float(configured.get("rna_repair_gate_weight",
                                     configured.get("repair_gate_weight", 1.0))),
                gate_only,
                float(configured.get("rna_candidate_pairwise_weight",
                                     configured.get("candidate_pairwise_weight", 0.0))),
                float(configured.get("rna_candidate_pairwise_margin",
                                     configured.get("candidate_pairwise_margin", 0.30))),
                float(configured.get("rna_candidate_pairwise_cap",
                                     configured.get("candidate_pairwise_cap", 1.0))),
                float(configured.get("rna_preserve_kl_weight",
                                     configured.get("preserve_kl_weight", 0.0))),
                str(configured.get("rna_repair_gate_target",
                                   configured.get("repair_gate_target", "prior_wrong"))),
                output.get("rna_candidate_logits"),
                batch["rna_interface"].bool(),
                gate_positive_weight=float(configured.get(
                    "rna_gate_positive_weight",
                    configured.get("gate_positive_weight", 1.0))))
            r_sites = (r_active & r_evidence).sum()
            r_total_sites = (r_design & r_evidence).sum()
            rna_evidence_tokens += int(r_sites.detach())
            rna_prior_wrong_evidence += int(
                (r_active & r_evidence
                 & (r_output.logits.argmax(-1) != r_target)).sum().detach())
            r_group = r_group + rollout_decision_weight * r_task_factor * r_decision * (
                r_sites.to(r_decision.dtype)
                / r_total_sites.clamp_min(1).to(r_decision.dtype))
        if len(r_pos):
            r_next = r_tokens.clone()
            r_next[r_pos] = output["rna_logits"][r_pos].argmax(-1).detach()
            r_tokens = r_next
            r_next_done = r_done.clone(); r_next_done[r_pos] = True; r_done = r_next_done
        if hybrid_auxiliary and rank == last_rank and not gate_only:
            auxiliary, auxiliary_details = _hybrid_pair_auxiliary_loss(
                output, batch, loss_config)
            auxiliary_value = float(auxiliary.detach())
            auxiliary = float(loss_config.get(
                "hybrid_auxiliary_weight", 1.0)) * auxiliary
            if len(p_pos):
                p_group = p_group + auxiliary * 0.5
            if len(r_pos):
                r_group = r_group + auxiliary * 0.5
        joint_weight = float(configured.get(
            "joint_candidate_consistency_weight", 0.0))
        contact_mask = batch.get("pair_contact_mask")
        if (phase == "joint_finetune" and joint_weight > 0.0 and rank == last_rank
                and output.get("j_aggregate") is not None
                and output["j_aggregate"].numel()
                and contact_mask is not None and contact_mask.any()):
            pi, ri = output["pair_edge_index"]
            contact_mask = contact_mask.bool()
            pi, ri = pi[contact_mask], ri[contact_mask]
            pair_logits = output["j_aggregate"][contact_mask]
            pair_target = p_target[pi] * 4 + r_target[ri]
            pair_loss = torch.nn.functional.cross_entropy(
                pair_logits.reshape(-1, 80), pair_target,
                reduction="none")
            # Degree normalization prevents large interfaces from dominating
            # a complex and gives each native contact neighbourhood comparable
            # influence without introducing another trainable module.
            p_degree = torch.bincount(pi, minlength=len(p_target)).clamp_min(1)
            r_degree = torch.bincount(ri, minlength=len(r_target)).clamp_min(1)
            pair_weight = 0.5 * (p_degree[pi].float().reciprocal()
                                 + r_degree[ri].float().reciprocal())
            pair_loss = (pair_loss * pair_weight).sum() / pair_weight.sum().clamp_min(1.0)
            p_group = p_group + 0.5 * joint_weight * pair_loss
            r_group = r_group + 0.5 * joint_weight * pair_loss
            auxiliary_details["loss_joint_candidate_consistency"] = pair_loss.detach()
        optimized_loss_value += float((p_group + r_group).detach())
        if independent_optimizers:
            # A decoded rank can contain designed tokens but no formal safe
            # cross-evidence.  In a frozen-corrector detector stage its token
            # CE then has no trainable path.  Skip that side instead of calling
            # backward on a constant tensor; another rank/complex supplies
            # the actual detector supervision.
            p_has_grad = bool(len(p_pos)) and p_group.requires_grad
            r_has_grad = bool(len(r_pos)) and r_group.requires_grad
            if p_has_grad:
                p_group.backward(retain_graph=r_has_grad)
                backward_started = True
            if r_has_grad:
                r_group.backward()
                backward_started = True
        else:
            combined_group = p_group + r_group
            if combined_group.requires_grad:
                combined_group.backward()
                backward_started = True
    p_loss = torch.stack(p_losses).mean() if p_losses else None
    r_loss = torch.stack(r_losses).mean() if r_losses else None
    reported = [value for value in (p_loss, r_loss) if value is not None]
    loss = torch.stack(reported).mean() if reported else output["protein_logits"].sum() * 0.0
    if not backward_started:
        loss = loss + sum(parameter.sum() * 0.0 for parameter in model.parameters())
        loss.backward()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite adapter free-running training loss")
    if independent_optimizers:
        groups = model.trainable_parameter_groups()
        p_parameters = [p for p in groups["protein"] if p.requires_grad]
        r_parameters = [p for p in groups["rna"] if p.requires_grad]
        p_grad = float(torch.nn.utils.clip_grad_norm_(
            p_parameters, gradient_clip_norm)) if p_parameters else 0.0
        r_grad = float(torch.nn.utils.clip_grad_norm_(
            r_parameters, gradient_clip_norm)) if r_parameters else 0.0
        optimizer["protein"].step()
        optimizer["rna"].step()
        total_grad = (p_grad * p_grad + r_grad * r_grad) ** 0.5
    else:
        total_grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm))
        p_grad = r_grad = total_grad
        optimizer.step()
    return {"loss_total": optimized_loss_value,
            "loss_protein": float(p_loss.detach()) if p_loss is not None else None,
            "loss_rna": float(r_loss.detach()) if r_loss is not None else None,
            "grad_norm_total_before_clip": total_grad,
            "grad_norm_protein_direction": p_grad,
            "grad_norm_rna_direction": r_grad,
            "protein_correction_rms": protein_rms / max(len(ranks), 1),
            "rna_correction_rms": rna_rms / max(len(ranks), 1),
            "protein_evidence_tokens": protein_evidence_tokens,
            "rna_evidence_tokens": rna_evidence_tokens,
            "protein_prior_wrong_evidence": protein_prior_wrong_evidence,
            "rna_prior_wrong_evidence": rna_prior_wrong_evidence,
            "loss_pair_ce": 0.0, "pair_sites": 0, "loss_contact_ce": 0.0,
            "adapter_free_running_tokens": processed_tokens,
            "free_running_rank_budget": rank_budget,
            "loss_hybrid_auxiliary": auxiliary_value,
            **{key: float(value.detach()) for key, value in auxiliary_details.items()}}


def _train_step_prior_refinement(
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | dict[str, torch.optim.Optimizer],
        batch: dict[str, Any], gradient_clip_norm: float,
        loss_config: dict[str, Any]) -> dict[str, float | None]:
    """Train one independent head on the exact prior-first repair state.

    Both polymers are complete frozen-prior generations.  Exactly one target
    position is hidden; every other generated token, including the entire
    partner polymer, is fixed context.  This matches bilateral conditional
    refinement and avoids both native-partner leakage and mutually generated
    residual feedback during the initial sequence construction.
    """
    side = str(loss_config.get("prior_refinement_side", ""))
    if side not in {"protein", "rna"}:
        raise ValueError("prior_refinement_side must be protein or rna")
    design = batch[f"{side}_design"].bool()
    raw_positions = batch.get("refinement_positions")
    if raw_positions is None:
        raw_positions = [int(batch.get("refinement_position", -1))]
    positions = [int(position) for position in raw_positions]
    if not positions or any(position < 0 or position >= len(design)
                            or not bool(design[position])
                            for position in positions):
        raise ValueError("all refinement_positions must be active design sites")
    if len(set(positions)) != len(positions):
        raise ValueError("refinement_positions must be unique")
    model.train()
    independent = isinstance(optimizer, dict)
    if independent:
        for value in optimizer.values():
            value.zero_grad(set_to_none=True)
    else:
        optimizer.zero_grad(set_to_none=True)
    configured = loss_config.get("losses", {})
    p_tokens = batch["protein_refinement_tokens"].detach().clone()
    r_tokens = batch["rna_refinement_tokens"].detach().clone()
    total_value = 0.0
    part_totals: dict[str, float] = {}
    gate_logits_values: list[torch.Tensor] = []
    gate_prior_values: list[torch.Tensor] = []
    gate_target_values: list[torch.Tensor] = []
    gate_candidate_values: list[torch.Tensor] = []
    gate_interface_values: list[torch.Tensor] = []
    gate_evidence_values: list[torch.Tensor] = []
    pair_candidate_values: list[torch.Tensor] = []
    counterfactual_values: list[torch.Tensor] = []
    pair_counterfactual_values: list[torch.Tensor] = []
    gate_only = bool(configured.get("gate_only",
                                   loss_config.get("gate_only", False)))
    raw_gate_weight = configured.get(
        f"{side}_refinement_gate_positive_weight", "auto")
    gate_positive_weight = (None if raw_gate_weight is None or str(
        raw_gate_weight).lower() == "auto" else float(raw_gate_weight))
    gate_target_mode = str(configured.get(
        f"{side}_repair_gate_target",
        configured.get("repair_gate_target", "prior_wrong")))
    refinement_stage = str(loss_config.get("prior_refinement_stage", "all"))
    # Candidate and gate optimisation are deliberately separate.  A frozen
    # gate still depends on candidate action features, so retaining its BCE in
    # the delta stage silently sends gate gradients into the candidate branch.
    gate_weight = (1.0 if gate_only else (
        0.0 if refinement_stage == "delta" else float(configured.get(
            f"{side}_repair_gate_weight",
            configured.get("repair_gate_weight", 0.25)))))
    acceptance_mode = (refinement_stage in {"all", "delta"}
                       and bool(configured.get(
                           "target_scoped_acceptance", False)))
    pair_primary_weight = float(configured.get(
        f"{side}_pair_primary_acceptance_weight",
        configured.get("pair_primary_acceptance_weight", 0.0)))
    if pair_primary_weight < 0.0:
        raise ValueError("pair_primary_acceptance_weight must be non-negative")
    prior_correct_count = 0
    adapted_correct_count = 0
    protein_rms = 0.0
    rna_rms = 0.0
    for position in positions:
        p_fixed = torch.ones_like(batch["protein_design"], dtype=torch.bool)
        r_fixed = torch.ones_like(batch["rna_design"], dtype=torch.bool)
        (p_fixed if side == "protein" else r_fixed)[position] = False
        p_out = batch["protein_wrapper"].forward_teacher_forced(
            batch["protein_context"], p_tokens, p_fixed, batch["protein_rank"],
            design_mask=batch["protein_design"])
        r_out = batch["rna_wrapper"].forward_teacher_forced(
            batch["rna_context"], r_tokens, r_fixed, batch["rna_rank"],
            design_mask=batch["rna_design"])
        model_batch = dict(batch)
        model_batch["model"] = model
        model_inputs = _autoregressive_model_inputs(
            model_batch, p_out, r_out, p_tokens, r_tokens,
            p_fixed, r_fixed, p_fixed, r_fixed)
        output = model(**model_inputs)
        # Compatibility identification and deployment calibration are
        # different statistical problems. Generated partner sequences are
        # valid deployment context but noisy labels for learning the physical
        # compatibility table. During this explicit identification stage,
        # only pair-primary supervision receives native partner identities;
        # the deployed candidate and every validation remain generated-history
        # computations, so native labels never enter inference.
        native_pair_supervision = bool(configured.get(
            "pair_primary_native_partner_supervision", False))
        native_counterfactual_only = bool(configured.get(
            "native_partner_counterfactual_only", False))
        if native_counterfactual_only and not native_pair_supervision:
            raise ValueError(
                "native_partner_counterfactual_only requires native partner supervision")
        pair_supervision_output = output
        pair_supervision_inputs = model_inputs
        if native_pair_supervision and not gate_only:
            partner_side = "rna" if side == "protein" else "protein"
            pair_supervision_inputs = dict(model_inputs)
            native_partner_tokens = batch[f"{partner_side}_target"].long()
            native_partner_fixed = torch.ones_like(
                batch[f"{partner_side}_design"], dtype=torch.bool)
            native_partner_output = batch[
                f"{partner_side}_wrapper"].forward_teacher_forced(
                    batch[f"{partner_side}_context"], native_partner_tokens,
                    native_partner_fixed, batch[f"{partner_side}_rank"],
                    design_mask=batch[f"{partner_side}_design"])
            # Native identity supervision must be internally consistent.  The
            # old path replaced only token IDs while retaining decoder states
            # computed from the generated partner sequence; the rich head then
            # saw mutually contradictory identity and hidden-state evidence.
            pair_supervision_inputs[f"{partner_side}_tokens"] = (
                native_partner_tokens)
            pair_supervision_inputs[f"{partner_side}_prior_logits"] = (
                native_partner_output.logits)
            pair_supervision_inputs[f"{partner_side}_decode"] = (
                native_partner_output.h_decode)
            pair_supervision_inputs[f"{partner_side}_struct"] = (
                native_partner_output.h_struct)
            pair_supervision_inputs[f"{partner_side}_visible"] = (
                native_partner_fixed)
            pair_supervision_inputs[f"{partner_side}_fixed"] = (
                native_partner_fixed)
            pair_supervision_output = model(**pair_supervision_inputs)
        active = torch.zeros_like(design)
        active[position] = True
        prior_logits = p_out.logits if side == "protein" else r_out.logits
        # A frozen selective gate is intentionally closed on uncertain sites.
        # Delta learning must therefore supervise the ungated bounded
        # candidate field; otherwise the hard gate multiplies its gradient by
        # zero forever.  ``candidate_delta`` is also the exact field audited
        # and deployed by the model.
        # Delta training must bypass the frozen hard gate, while the later
        # helpful-gate calibration must inspect that same ungated correction
        # to label whether applying it actually improves the prior margin.
        # Using output[*_logits] for the gate phase made a closed selective
        # gate look like a zero correction and produced a non-operational
        # classifier with attractive but useless AUPRC.
        candidate_supervision_output = (
            pair_supervision_output
            if (native_pair_supervision and not native_counterfactual_only
                and not pair_primary_weight) else output)
        if refinement_stage == "delta":
            # Candidate fitting and acceptance calibration are deliberately
            # separate stages.  The gate is frozen (and usually closed) here;
            # multiplying by it suppresses the very gradient needed to learn
            # a useful candidate and makes the later helpful-correction label
            # almost always negative.  Fit the exact bounded *ungated*
            # intervention.  Deployment applies this same field atomically
            # after the subsequent gate stage has learned acceptance.
            training_logits = (
                prior_logits
                + candidate_supervision_output[f"{side}_candidate_delta"])
        elif refinement_stage in {"gate", "all"}:
            training_logits = (prior_logits + output[f"{side}_candidate_delta"]
                               if refinement_stage in {"gate", "all"}
                               else output[f"{side}_logits"])
        else:
            training_logits = output[f"{side}_logits"]
        gate_key = f"{side}_repair_gate_logits"
        if gate_key in output:
            gate_logits_values.append(output[gate_key][active])
            gate_prior_values.append(prior_logits[active])
            gate_target_values.append(batch[f"{side}_target"][active])
            gate_candidate_values.append(training_logits[active])
            gate_interface_values.append(batch[f"{side}_interface"][active])
            gate_evidence_values.append(output[
                f"{side}_evidence_mask"][active].bool())
            if acceptance_mode:
                # Supervise the deployed, node-aggregated categorical
                # compatibility field itself.  Supervising only the complete
                # candidate allowed the auxiliary prior/geometry path to fit
                # every target while the opposite-polymer identity path had
                # essentially zero causal effect.
                pair_candidate_values.append(
                    (prior_logits
                     + pair_supervision_output[
                         f"{side}_pair_primary_delta"])[active])
        # Target-scoped acceptance is computed once over every selected site
        # below.  This gives one complex/side normalization and one explicit
        # repair/preserve/off-interface partition instead of summing sparse
        # edge and token surrogates with incompatible denominators.
        if acceptance_mode:
            value = training_logits.sum() * 0.0
            parts: dict[str, torch.Tensor] = {}
        else:
            scoped_evidence = _scope_evidence_mask(
                output[f"{side}_evidence_mask"], batch, side, configured)
            value, parts = bilateral_decision_loss(
                training_logits,
                prior_logits,
                batch[f"{side}_target"], active,
                scoped_evidence,
                float(configured.get(f"{side}_repair_margin", 0.30)),
                float(configured.get(f"{side}_preserve_floor", 0.05)),
                float(configured.get(f"{side}_preserve_cap", 2.0)),
                float(configured.get(f"{side}_repair_ce_weight",
                                     configured.get("repair_ce_weight", 0.25))),
                float(configured.get("residual_l2_weight", 0.01)),
                None, 0.0, False,
                float(configured.get(f"{side}_candidate_pairwise_weight",
                                     configured.get("candidate_pairwise_weight", 0.0))),
                float(configured.get(f"{side}_candidate_pairwise_margin",
                                     configured.get("candidate_pairwise_margin", 0.30))),
                float(configured.get(f"{side}_candidate_pairwise_cap",
                                     configured.get("candidate_pairwise_cap", 1.0))),
                float(configured.get(f"{side}_preserve_kl_weight",
                                     configured.get("preserve_kl_weight", 0.0))),
                gate_target_mode, output.get(f"{side}_candidate_logits"),
                batch[f"{side}_interface"].bool(), None)
        if not gate_only and not acceptance_mode:
            pair_auxiliary, pair_details = _prior_refinement_pair_auxiliary_loss(
                output, batch, loss_config, p_out.logits, r_out.logits,
                p_fixed, r_fixed, active, side)
            value = value + pair_auxiliary
            parts.update(pair_details)
        counterfactual_weight = float(configured.get(
            "counterfactual_partner_weight", 0.0))
        # Partner sensitivity is an identification constraint for a repair at
        # a native-interface prior error.  Applying it to off-interface sites
        # directly contradicts residual identity; applying it to prior-correct
        # interface sites contradicts preservation and creates regressions.
        # Scope it to the same repair population that can legitimately change.
        interface_here = batch[f"{side}_interface"].bool()[active]
        evidence_here = output[f"{side}_evidence_mask"].bool()[active]
        prior_wrong_here = (
            prior_logits[active].argmax(-1)
            != batch[f"{side}_target"][active].long())
        counterfactual_repair = bool(
            (interface_here & evidence_here & prior_wrong_here).any())
        if counterfactual_weight and not gate_only and counterfactual_repair:
            if counterfactual_weight < 0.0:
                raise ValueError("counterfactual_partner_weight must be non-negative")
            partner = "rna" if side == "protein" else "protein"
            counterfactual_inputs = dict(pair_supervision_inputs)
            partner_tokens = pair_supervision_inputs[
                f"{partner}_tokens"].clone()
            partner_visible = pair_supervision_inputs.get(
                f"{partner}_fixed",
                pair_supervision_inputs[f"{partner}_visible"]).bool()
            # Keep complex, geometry, masks and decode ranks identical.  Only
            # causally visible partner identities are deranged, independently
            # within each chain; repeated identities are forced to change.
            partner_tokens = _deranged_visible_tokens(
                partner_tokens, partner_visible,
                4 if partner == "rna" else 20,
                batch.get(f"{partner}_chain_labels"))
            # A sequence intervention must produce one internally consistent
            # frozen-prior state.  Replacing token IDs alone leaves logits and
            # decoder states from the native sequence attached to the
            # deranged identities; that is neither a valid counterfactual nor
            # a state deployment can ever observe.  Re-run the frozen wrapper
            # on the intervened sequence while keeping geometry, masks and
            # decode rank fixed.
            counterfactual_partner_output = batch[
                f"{partner}_wrapper"].forward_teacher_forced(
                    batch[f"{partner}_context"], partner_tokens,
                    partner_visible, batch[f"{partner}_rank"],
                    design_mask=batch[f"{partner}_design"])
            counterfactual_inputs[f"{partner}_tokens"] = partner_tokens
            counterfactual_inputs[f"{partner}_prior_logits"] = (
                counterfactual_partner_output.logits)
            counterfactual_inputs[f"{partner}_decode"] = (
                counterfactual_partner_output.h_decode)
            counterfactual_inputs[f"{partner}_struct"] = (
                counterfactual_partner_output.h_struct)
            counterfactual_inputs[f"{partner}_visible"] = partner_visible
            counterfactual_inputs[f"{partner}_fixed"] = partner_visible
            counterfactual_output = model(**counterfactual_inputs)
            if native_pair_supervision and pair_primary_weight:
                # Candidate-level deployment calibration remains a later
                # generated-history stage.  Here the only contrast is the
                # explicit physical compatibility path below.
                counterfactual_logits = training_logits
            elif refinement_stage == "delta":
                counterfactual_logits = (
                    prior_logits
                    + counterfactual_output[f"{side}_candidate_delta"])
            elif refinement_stage == "gate":
                counterfactual_logits = (
                    prior_logits + counterfactual_output[
                        f"{side}_candidate_delta"])
            else:
                counterfactual_logits = counterfactual_output[
                    f"{side}_logits"]

            def _margin(values: torch.Tensor) -> torch.Tensor:
                labels = batch[f"{side}_target"].long()
                target_value = values.gather(1, labels[:, None]).squeeze(1)
                competitors = values.clone()
                competitors.scatter_(1, labels[:, None], float("-inf"))
                return target_value - competitors.max(-1).values

            # In the joint transfer stage, deployment acceptance is learned
            # from the exact generated history while partner identification is
            # retained by a separate internally-consistent native contrast.
            # Comparing a generated positive to a native-derived negative
            # recreates the original distribution-confounded objective.
            if native_counterfactual_only:
                native_counterfactual_logits = (
                    prior_logits + pair_supervision_output[
                        f"{side}_candidate_delta"])
                native_margin = _margin(native_counterfactual_logits)[active]
            else:
                native_margin = _margin(training_logits)[active]
            shuffled_margin = _margin(counterfactual_logits)[active]
            cf_margin = float(configured.get(
                "counterfactual_partner_margin", 0.10))
            counterfactual_loss = torch.nn.functional.softplus(
                cf_margin - (native_margin - shuffled_margin)).mean()
            # The complete candidate contains an auxiliary geometry/context
            # path, so candidate-level contrast alone does not identify the
            # explicit compatibility table.  Apply the same-history contrast
            # directly to pair-primary logits as well: auxiliary features can
            # no longer satisfy the partner-identity objective on its behalf.
            native_pair_logits = (
                prior_logits + pair_supervision_output[
                    f"{side}_pair_primary_delta"])
            shuffled_pair_logits = (
                prior_logits
                + counterfactual_output[f"{side}_pair_primary_delta"])
            pair_counterfactual_loss = torch.nn.functional.softplus(
                cf_margin - (
                    _margin(native_pair_logits)[active]
                    - _margin(shuffled_pair_logits)[active])).mean()
            if acceptance_mode:
                # Identify partner dependence exactly once on the pathway
                # that owns the declared objective.  A pair-primary stage
                # contrasts the explicit table; the richer directional head
                # contrasts the deployed candidate when no separate pair
                # objective is enabled.  Never count both for one site.
                if pair_primary_weight:
                    pair_counterfactual_values.append(pair_counterfactual_loss)
                else:
                    counterfactual_values.append(counterfactual_loss)
            else:
                if not native_pair_supervision:
                    value = value + counterfactual_weight * counterfactual_loss
                value = value + counterfactual_weight * pair_counterfactual_loss
                if not native_pair_supervision:
                    parts["counterfactual_partner"] = counterfactual_loss
                parts["pair_counterfactual_partner"] = pair_counterfactual_loss
        if gate_only:
            # In a gate stage the correction field is frozen and must not
            # contribute a second objective; the aggregated gate term below is
            # the only differentiable quantity by design.
            value = output[gate_key].sum() * 0.0
            parts = {}
        if not torch.isfinite(value):
            raise FloatingPointError("non-finite prior-refinement loss")
        if not gate_only and not acceptance_mode:
            (value / len(positions)).backward()
        total_value += float(value.detach())
        for key, item in parts.items():
            part_totals[key] = part_totals.get(key, 0.0) + float(item.detach())
        prior_correct_count += int(
            prior_logits[position].argmax() == batch[f"{side}_target"][position])
        adapted_correct_count += int(
            training_logits[position].argmax()
            == batch[f"{side}_target"][position])
        if acceptance_mode:
            candidate_rms = float(output[
                f"{side}_candidate_delta"].detach().square().mean().sqrt())
            if side == "protein":
                protein_rms += candidate_rms
            else:
                rna_rms += candidate_rms
        else:
            protein_rms += float(output["protein_delta"].detach().square().mean().sqrt())
            rna_rms += float(output["rna_delta"].detach().square().mean().sqrt())
    if acceptance_mode:
        acceptance_loss, acceptance_parts = target_scoped_acceptance_loss(
            torch.cat(gate_candidate_values), torch.cat(gate_prior_values),
            torch.cat(gate_target_values), torch.cat(gate_evidence_values),
            torch.cat(gate_interface_values), torch.cat(gate_logits_values),
            float(configured.get(f"{side}_repair_margin", 0.30)),
            float(configured.get(f"{side}_repair_ce_weight",
                                 configured.get("repair_ce_weight", 1.0))),
            float(configured.get(f"{side}_preserve_kl_weight",
                                 configured.get("preserve_kl_weight", 2.0))),
            float(configured.get(f"{side}_preserve_floor", 0.20)),
            float(configured.get(f"{side}_preserve_margin_weight",
                                 configured.get("preserve_margin_weight", 1.0))),
            float(configured.get(f"{side}_off_interface_identity_weight",
                                 configured.get(
                                     "off_interface_identity_weight", 2.0))),
            gate_weight, gate_positive_weight,
            gate_target_mode, torch.cat(gate_candidate_values), None)
        if native_pair_supervision and pair_primary_weight:
            # This is a compatibility-identification stage, not deployment
            # calibration.  Keeping the complete generated-history candidate
            # objective here let the same pair parameters reduce a much larger
            # loss through geometry-only target memorisation while the
            # native-vs-shuffled identity contrast stayed at its no-information
            # baseline.  The explicit native pair-primary objective below is
            # the sole trainable contract in this stage; generated-history
            # candidate calibration is performed only after identification.
            acceptance_loss = acceptance_loss * 0.0
            acceptance_parts = {}
        if counterfactual_values:
            counterfactual_loss = torch.stack(counterfactual_values).mean()
            acceptance_loss = (acceptance_loss
                               + counterfactual_weight * counterfactual_loss)
            acceptance_parts["counterfactual_partner"] = counterfactual_loss
        if pair_primary_weight:
            pair_loss, pair_parts = target_scoped_acceptance_loss(
                torch.cat(pair_candidate_values),
                torch.cat(gate_prior_values),
                torch.cat(gate_target_values),
                torch.cat(gate_evidence_values),
                torch.cat(gate_interface_values),
                torch.cat(gate_logits_values).detach(),
                float(configured.get(f"{side}_repair_margin", 0.30)),
                float(configured.get(f"{side}_repair_ce_weight",
                                     configured.get("repair_ce_weight", 1.0))),
                float(configured.get(f"{side}_preserve_kl_weight",
                                     configured.get("preserve_kl_weight", 2.0))),
                float(configured.get(f"{side}_preserve_floor", 0.20)),
                float(configured.get(f"{side}_preserve_margin_weight",
                                     configured.get("preserve_margin_weight", 1.0))),
                float(configured.get(f"{side}_off_interface_identity_weight",
                                     configured.get(
                                         "off_interface_identity_weight", 2.0))),
                0.0, 1.0)
            if pair_counterfactual_values:
                pair_cf_loss = torch.stack(pair_counterfactual_values).mean()
                # The pair head is a residual corrector on top of the frozen
                # single-side inverse-folding prior.  Train the exact
                # node-aggregated field used by inference; never ask each
                # contact edge to reconstruct the full residue identity from
                # scratch.  Native supervision changes only the visible
                # partner identities.  The same-history shuffled-partner
                # contrast prevents a geometry-only shortcut.
                pair_loss = pair_loss + counterfactual_weight * pair_cf_loss
                pair_parts["counterfactual_partner"] = pair_cf_loss
            acceptance_loss = acceptance_loss + pair_primary_weight * pair_loss
            for key, item in pair_parts.items():
                if key.startswith("acceptance_gate"):
                    continue
                acceptance_parts[f"pair_primary_{key}"] = item
        if not torch.isfinite(acceptance_loss):
            raise FloatingPointError("non-finite target-scoped acceptance loss")
        acceptance_loss.backward()
        total_value += float(acceptance_loss.detach()) * len(positions)
        for key, item in acceptance_parts.items():
            part_totals[key] = (part_totals.get(key, 0.0)
                                + float(item.detach()) * len(positions))
    elif gate_logits_values:
        gate_threshold = float(getattr(
            model.core, f"{side}_risk_threshold", 0.5))
        gate_loss, gate_parts = repair_gate_binary_loss(
            torch.cat(gate_logits_values), torch.cat(gate_prior_values),
            torch.cat(gate_target_values),
            torch.ones_like(torch.cat(gate_evidence_values), dtype=torch.bool),
            torch.cat(gate_evidence_values), gate_target_mode,
            torch.cat(gate_candidate_values), torch.cat(gate_interface_values),
            gate_positive_weight, gate_threshold)
        if not torch.isfinite(gate_loss):
            raise FloatingPointError("non-finite aggregated prior-refinement gate loss")
        # Delta stages intentionally freeze the gate.  The gate output still
        # exists for diagnostics, but it has no autograd graph there; calling
        # backward unconditionally made the first full generated-partner delta
        # run fail before its first training step.  Only a trainable gate may
        # contribute this objective.
        if gate_weight and gate_loss.requires_grad:
            gate_contribution = gate_weight * gate_loss
            gate_contribution.backward()
            # Per-position decision terms are averaged by ``count`` below.
            # The aggregated gate term is already a mean over all selected
            # sites, so multiply its bookkeeping contribution by ``count`` to
            # preserve the same reported objective and avoid a misleading
            # 1/count gate loss.
            total_value += float(gate_contribution.detach()) * len(positions)
        for key, item in {"repair_gate_bce": gate_loss, **gate_parts}.items():
            part_totals[key] = (part_totals.get(key, 0.0)
                                + float(item.detach()) * len(positions))
    if independent:
        # Directional refinement is an ownership boundary, not just an
        # optimizer choice.  A gradient on the opposite prediction head means
        # the stage is retaining an unintended cross-side graph; because that
        # optimizer is not stepped, such gradients also used to accumulate
        # across steps and inflate memory.  Fail at the first offending batch
        # rather than allowing a late OOM or a misleading directional result.
        opposite = "rna" if side == "protein" else "protein"
        leaked = [parameter for parameter in
                  model.trainable_parameter_groups()[opposite]
                  if parameter.grad is not None]
        if leaked:
            raise RuntimeError(
                f"{side} refinement produced {len(leaked)} {opposite}-side gradients")
        parameters = [p for p in model.trainable_parameter_groups()[side]
                      if p.requires_grad]
        grad = float(torch.nn.utils.clip_grad_norm_(
            parameters, gradient_clip_norm)) if parameters else 0.0
        optimizer[side].step()
        p_grad = grad if side == "protein" else 0.0
        r_grad = grad if side == "rna" else 0.0
    else:
        grad = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip_norm))
        optimizer.step()
        p_grad = r_grad = grad
    count = float(len(positions))
    def _part(name: str) -> float:
        return part_totals.get(name, 0.0) / count
    return {
        "loss_total": total_value / count,
        "loss_protein": total_value / count if side == "protein" else None,
        "loss_rna": total_value / count if side == "rna" else None,
        "grad_norm_total_before_clip": grad,
        "grad_norm_protein_direction": p_grad,
        "grad_norm_rna_direction": r_grad,
        "protein_correction_rms": protein_rms / count,
        "rna_correction_rms": rna_rms / count,
        "loss_pair_ce": _part("loss_pair_ce"),
        "pair_sites": _part("pair_sites"),
        "loss_pair_margin_repair": _part("loss_pair_margin_repair"),
        "loss_deployed_pair_margin": _part("loss_deployed_pair_margin"),
        "loss_contact_ce": 0.0, "loss_hybrid_auxiliary": 0.0,
        "refinement_sites": len(positions),
        "refinement_prior_correct": prior_correct_count,
        "refinement_adapted_correct": adapted_correct_count,
        **{f"{side}_{key}": item / count
           for key, item in part_totals.items()},
    }


def train_step(model: torch.nn.Module,
               optimizer: torch.optim.Optimizer | dict[str, torch.optim.Optimizer],
               batch: dict[str, Any], gradient_clip_norm: float,
               loss_config: dict[str, Any] | None = None) -> dict[str, float | None]:
    model.train()
    loss_config = loss_config or {}
    independent_optimizers = isinstance(optimizer, dict)
    if loss_config.get("prior_refinement_side") is not None:
        return _train_step_prior_refinement(
            model, optimizer, batch, gradient_clip_norm, loss_config)
    if bool(loss_config.get("autoregressive_free_running", False)):
        # This path already exposes a detached generated token at every
        # global decode rank and recomputes both frozen priors from that
        # prefix.  A separate scheduled-sampling probability would therefore
        # be dead configuration (and would make provenance ambiguous).
        if float(loss_config.get("generated_interface_condition_probability", 0.0)) != 0.0:
            raise ValueError(
                "generated_interface_condition_probability must be zero when "
                "autoregressive_free_running is enabled; the rollout is fully generated")
        return _train_step_free_running(model, optimizer, batch, gradient_clip_norm,
                                        loss_config)
    if bool(loss_config.get("adapter_free_running", False)):
        return _train_step_adapter_free_running(model, optimizer, batch,
                                                 gradient_clip_norm, loss_config)
    if independent_optimizers:
        for side_optimizer in optimizer.values():
            side_optimizer.zero_grad(set_to_none=True)
    else:
        optimizer.zero_grad(set_to_none=True)
    model_inputs = {key: batch[key] for key in (
        "protein_prior_logits", "rna_prior_logits", "protein_decode", "rna_decode",
        "protein_struct", "rna_struct", "protein_tokens", "rna_tokens",
        "protein_visible", "rna_visible", "protein_rank", "rna_rank", "graph")}
    if getattr(model, "requires_fixed_partner_masks", False):
        # ``*_visible`` is the immutable conditioning mask. Generated
        # history must remain causal context rather than becoming one-hot
        # teacher-forced partner evidence.
        model_inputs["protein_fixed"] = batch["protein_visible"]
        model_inputs["rna_fixed"] = batch["rna_visible"]
    if getattr(model, "requires_design_masks", False):
        model_inputs["protein_design"] = batch["protein_design"]
        model_inputs["rna_design"] = batch["rna_design"]
    if getattr(model, "supports_interface_masks", False):
        model_inputs["protein_interface"] = batch["protein_model_interface"]
        model_inputs["rna_interface"] = batch["rna_model_interface"]
    if getattr(model, "requires_structure_only_proposals", False):
        model_inputs["protein_structure_only_logits"] = batch[
            "protein_structure_only_logits"]
        model_inputs["rna_structure_only_logits"] = batch[
            "rna_structure_only_logits"]
        model_inputs["protein_structure_only_decode"] = batch[
            "protein_structure_only_decode"]
        model_inputs["rna_structure_only_decode"] = batch[
            "rna_structure_only_decode"]
    output = model(**model_inputs)
    sampling_probability = float(loss_config.get(
        "generated_interface_condition_probability", 0.0))
    if not 0.0 <= sampling_probability <= 1.0:
        raise ValueError("generated interface condition probability must be in [0, 1]")
    if sampling_probability:
        # Scheduled sampling is a real fallback only for the non-free-running
        # path.  Apply it to every task that exposes an interface mask instead
        # of silently restricting it to shell_completion, where it used to be
        # a mostly dead configuration field.  Re-evaluate the adapter with
        # detached generated interface tokens so later predictions do not
        # train exclusively against native previous-stage identities.
        if not all(f"{side}_interface" in batch for side in ("protein", "rna")):
            raise ValueError(
                "generated interface conditioning requires explicit interface masks")
        sampled_inputs = dict(model_inputs)
        for side in ("protein", "rna"):
            interface = batch[f"{side}_interface"].bool()
            visible = batch[f"{side}_visible"].bool()
            eligible = interface & visible
            if eligible.any():
                draw = torch.rand(eligible.shape, device=eligible.device)
                replace_mask = eligible & (draw < sampling_probability)
                tokens = batch[f"{side}_tokens"].clone()
                tokens[replace_mask] = output[f"{side}_logits"].argmax(-1).detach()[replace_mask]
                sampled_inputs[f"{side}_tokens"] = tokens
        output = model(**sampled_inputs)
    objective = str(loss_config.get("objective", "interface_balanced"))
    details: dict[str, torch.Tensor] = {}

    def side_loss(side: str) -> torch.Tensor | None:
        design = batch[f"{side}_design"]
        if not design.any():
            return None
        if objective == "bilateral_decision":
            evidence_key = f"{side}_evidence_mask"
            if evidence_key not in output:
                raise ValueError(
                    "bilateral_decision requires an explicit cross-evidence mask")
            configured = loss_config.get("losses", {})
            evidence = output[evidence_key].bool()
            evidence_scope = str(configured.get("evidence_scope", "safe_cross"))
            if evidence_scope == "native_interface":
                # Native full-atom contacts are supervision only.  They are
                # never forwarded into the model; deployed inputs remain the
                # identity-neutral safe cross graph.
                evidence = evidence & batch[f"{side}_interface"].bool()
            elif evidence_scope == "interface_and_shell1":
                evidence = evidence & (batch[f"{side}_shell"] <= 1)
            elif evidence_scope != "safe_cross":
                raise ValueError(f"unsupported bilateral evidence scope: {evidence_scope}")
            value, parts = bilateral_decision_loss(
                output[f"{side}_logits"], batch[f"{side}_prior_logits"],
                batch[f"{side}_target"], design, evidence,
                float(configured.get(f"{side}_repair_margin", 0.30)),
                float(configured.get(f"{side}_preserve_floor", 0.05)),
                float(configured.get(f"{side}_preserve_cap", 2.0)),
                float(configured.get(f"{side}_repair_ce_weight",
                                     configured.get("repair_ce_weight", 0.25))),
                float(configured.get("residual_l2_weight", 0.01)),
                output.get(f"{side}_repair_gate_logits"),
                float(configured.get(f"{side}_repair_gate_weight",
                                     configured.get("repair_gate_weight", 0.25))),
                bool(configured.get("gate_only", False)),
                float(configured.get(f"{side}_candidate_pairwise_weight",
                                     configured.get("candidate_pairwise_weight", 0.0))),
                float(configured.get(f"{side}_candidate_pairwise_margin",
                                     configured.get("candidate_pairwise_margin", 0.30))),
                float(configured.get(f"{side}_candidate_pairwise_cap",
                                     configured.get("candidate_pairwise_cap", 1.0))),
                float(configured.get(f"{side}_preserve_kl_weight",
                                     configured.get("preserve_kl_weight", 0.0))),
                str(configured.get(f"{side}_repair_gate_target",
                                   configured.get("repair_gate_target", "prior_wrong"))),
                output.get(f"{side}_candidate_logits"),
                batch[f"{side}_interface"].bool(),
                gate_positive_weight=float(configured.get(
                    f"{side}_gate_positive_weight",
                    configured.get("gate_positive_weight", 1.0))))
            details.update({f"{side}_{key}": item for key, item in parts.items()})
            return value
        if objective == "interface_balanced":
            return interface_balanced_side_loss(
                output[f"{side}_logits"], batch[f"{side}_target"], design,
                batch[f"{side}_interface"])
        if objective != "prior_anchored_overall":
            raise ValueError(f"unsupported training objective: {objective}")
        configured = loss_config.get("losses", {})
        value, parts = prior_anchored_side_loss(
            output[f"{side}_logits"], batch[f"{side}_prior_logits"],
            batch[f"{side}_target"], design, batch[f"{side}_interface"],
            float(loss_config.get("interface_aux_weight", 0.0)),
            float(loss_config.get("non_interface_prior_kl_weight", 0.0)),
            float(configured.get(f"{side}_decision_margin_weight",
                                 loss_config.get("argmax_margin_weight", 0.0))),
            float(configured.get(f"{side}_decision_margin",
                                 loss_config.get("argmax_margin", 0.0))),
            bool(configured.get("decision_repair_only", False)))
        details.update({f"{side}_{key}": item for key, item in parts.items()})
        return value

    p_loss, r_loss = side_loss("protein"), side_loss("rna")
    configured_losses = loss_config.get("losses", {})
    p_weight = float(configured_losses.get("protein_ce", 1.0))
    r_weight = float(configured_losses.get("rna_ce", 1.0))
    weighted_p = None if p_loss is None else p_loss * p_weight
    weighted_r = None if r_loss is None else r_loss * r_weight
    loss = multitask_loss(batch["task_type"], weighted_p, weighted_r)
    counterfactual_partner = loss.new_zeros(())
    counterfactual_weight = float(configured_losses.get(
        "counterfactual_partner_weight", 0.0))
    if counterfactual_weight:
        if counterfactual_weight < 0:
            raise ValueError("counterfactual_partner_weight must be non-negative")
        # Build one intervention per prediction direction.  The historical
        # implementation rotated *both* polymers in one forward pass, so a
        # Protein loss also saw altered Protein history and could satisfy the
        # contrast without using RNA identity (and vice versa).  Change only
        # the opposite polymer's causally visible identities; target history,
        # graph, geometry, masks and decode ranks remain bit-identical.
        counterfactual_outputs = {}
        for target_side, partner_side in (("protein", "rna"),
                                          ("rna", "protein")):
            tokens = model_inputs[f"{partner_side}_tokens"]
            visible = model_inputs[f"{partner_side}_visible"].bool()
            indices = torch.where(visible)[0]
            if len(indices):
                inputs = dict(model_inputs)
                vocab = 4 if partner_side == "rna" else 20
                inputs[f"{partner_side}_tokens"] = _deranged_visible_tokens(
                    tokens, visible, vocab,
                    batch.get(f"{partner_side}_chain_labels"))
                counterfactual_outputs[target_side] = model(**inputs)
        margin = float(configured_losses.get(
            "counterfactual_partner_margin", 0.10))
        terms = []
        for side, partner in (("protein", "rna"), ("rna", "protein")):
            active = (batch[f"{side}_design"].bool()
                      & batch[f"{side}_interface"].bool()
                      & output[f"{side}_evidence_mask"].bool())
            if not active.any() or not model_inputs[f"{partner}_visible"].any():
                continue
            labels = batch[f"{side}_target"][active].long()

            def residual_margin(candidate_output):
                # Compatibility is learned before deployment eligibility.
                # Using final logits here multiplied the contrast by the
                # frozen hard gate, giving exactly zero gradient on every
                # rejected interface node and leaving the loss pinned near
                # softplus(margin).  The gate decides *where* a correction may
                # deploy; it must not prevent the directional head learning
                # *what* native partner identity implies.
                key = f"{side}_candidate_delta"
                if key not in candidate_output:
                    raise RuntimeError(
                        "counterfactual partner loss requires ungated candidate deltas")
                residual = (batch[f"{side}_prior_logits"]
                            + candidate_output[key])[active]
                native = residual.gather(1, labels[:, None]).squeeze(1)
                competitors = residual.clone()
                competitors.scatter_(1, labels[:, None], float("-inf"))
                return native - competitors.max(-1).values

            true_margin = residual_margin(output)
            false_outputs = ([counterfactual_outputs[side]]
                             if side in counterfactual_outputs else [])
            for false_output in false_outputs:
                false_margin = residual_margin(false_output)
                terms.append(F.softplus(
                    margin - (true_margin - false_margin)).mean())
        if terms:
            counterfactual_partner = torch.stack(terms).mean()
            loss = loss + counterfactual_weight * counterfactual_partner
    # The clean bilateral gate is a first-class repair decision, not merely a
    # side effect of the priority head.  The historical implementation only
    # trained it inside ``bilateral_decision``; an overall-NLL objective then
    # left gate logits unsupervised while still multiplying deployed deltas by
    # the gate.  Keep the gate term explicit for every other objective too.
    if objective != "bilateral_decision":
        gate_weight = float(configured_losses.get("repair_gate_weight", 0.25))
        if gate_weight:
            for side in ("protein", "rna"):
                gate_key = f"{side}_repair_gate_logits"
                evidence_key = f"{side}_evidence_mask"
                design = batch[f"{side}_design"].bool()
                if gate_key not in output or evidence_key not in output:
                    continue
                active = design & output[evidence_key].bool()
                if active.any():
                    target = (batch[f"{side}_prior_logits"].argmax(-1)
                              != batch[f"{side}_target"].long()).to(
                                  output[gate_key].dtype)
                    gate_bce = F.binary_cross_entropy_with_logits(
                        output[gate_key][active], target[active])
                    loss = loss + gate_weight * gate_bce
                    details[f"{side}_repair_gate_bce"] = gate_bce
    if getattr(model, "supports_interface_masks", False):
        from .v3_losses import region_prior_kl
        shell_weights = {int(key): float(value) for key, value in loss_config.get(
            "losses", {}).get("prior_kl_by_shell", {}).items()}
        for side, side_loss_value in (("protein", p_loss), ("rna", r_loss)):
            design = batch[f"{side}_design"].bool()
            if design.any() and shell_weights:
                prior_term = region_prior_kl(
                    output[f"{side}_logits"], batch[f"{side}_prior_logits"],
                    batch[f"{side}_shell"], shell_weights, design)
                loss = loss + prior_term.raw
                details[f"{side}_shell_prior_kl"] = prior_term.raw
        priority_weight = _interface_priority_weight(loss_config)
        priority_terms = []
        if priority_weight:
            for side in ("protein", "rna"):
                design = batch[f"{side}_design"].bool()
                if design.any():
                    logits = output[f"{side}_priority_logits"][design]
                    target = batch[f"{side}_interface"][design].to(logits.dtype)
                    positives = target.sum()
                    negatives = target.numel() - positives
                    pos_weight = (negatives / positives.clamp_min(1.0)).clamp(1.0, 20.0)
                    priority_terms.append(torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, target, pos_weight=pos_weight))
        if priority_terms:
            priority_loss = torch.stack(priority_terms).mean()
            loss = loss + priority_weight * priority_loss
            details["interface_priority"] = priority_loss
    pair_weight = float(loss_config.get("losses", {}).get(
        "raw_conditioned_pair", loss_config.get("pair_loss_weight", 0.0)))
    pair_ce = loss.new_zeros(())
    pair_sites = 0
    if pair_weight:
        if "pair_logits" not in output or "pair_edge_index" not in output:
            raise ValueError("pair_loss_weight requires a pairwise adapter")
        if "pair_contact_mask" not in batch:
            raise ValueError("pair_loss_weight requires audited pair_contact_mask")
        pair_mask = batch["pair_contact_mask"].bool()
        edge = output["pair_edge_index"]
        design_edge = batch["protein_design"][edge[0]] | batch["rna_design"][edge[1]]
        pair_mask = pair_mask & design_edge
        pair_sites = int(pair_mask.sum())
        pair_mode = str(loss_config.get("pair_loss_mode", "joint"))
        if pair_mode == "v3_raw_conditioned":
            from .v3_losses import raw_conditioned_pair_compatibility_loss
            repair_only = bool(configured_losses.get("pair_repair_only", False))
            pi, ri = edge
            # Geometry-only edges remain model inputs, but a native pair label
            # is valid only when the opposite token is visible in the exact
            # conditioning state. Otherwise the categorical head is trained
            # against an identity it cannot observe at deployment.
            p_mask = (pair_mask & batch["protein_design"][pi].bool()
                      & batch["rna_visible"][ri].bool())
            r_mask = (pair_mask & batch["rna_design"][ri].bool()
                      & batch["protein_visible"][pi].bool())
            if "protein_pair_active_edge" in output:
                p_mask = p_mask & output["protein_pair_active_edge"].bool()
            if "rna_pair_active_edge" in output:
                r_mask = r_mask & output["rna_pair_active_edge"].bool()
            pair_ce = raw_conditioned_pair_compatibility_loss(
                output["j_protein_raw"], output["j_rna_raw"], edge,
                batch["protein_prior_logits"], batch["rna_prior_logits"],
                batch["protein_target"], batch["rna_target"],
                p_mask, r_mask,
                output.get("protein_partner_distribution"),
                output.get("rna_partner_distribution"),
                output.get("j_protein_deployed"),
                output.get("j_rna_deployed"),
                repair_only=repair_only,
                standalone_compatibility=bool(configured_losses.get(
                    "pair_standalone_ce", False))).raw
            p_sites, r_sites = p_mask, r_mask
            if repair_only:
                p_sites = p_sites & (
                    batch["protein_prior_logits"][pi].argmax(-1)
                    != batch["protein_target"][pi].long())
                r_sites = r_sites & (
                    batch["rna_prior_logits"][ri].argmax(-1)
                    != batch["rna_target"][ri].long())
            pair_sites = int(p_sites.sum() + r_sites.sum())
        elif pair_mode == "conditioned":
            if "protein_partner_distribution" not in output or "rna_partner_distribution" not in output:
                raise ValueError("conditioned pair loss requires partner distributions")
            pair_ce = conditioned_pairwise_contact_loss(
                output["pair_logits"], edge, batch["protein_prior_logits"],
                batch["rna_prior_logits"], output["protein_partner_distribution"],
                output["rna_partner_distribution"], batch["protein_target"],
                batch["rna_target"], pair_mask, batch["protein_design"],
                batch["rna_design"], output.get("pair_logits_rna"))
        else:
            pair_ce = pairwise_contact_loss(
                output["pair_logits"], edge, batch["protein_prior_logits"],
                batch["rna_prior_logits"], batch["protein_target"], batch["rna_target"],
                pair_mask, output.get("pair_logits_rna"))
        loss = loss + pair_weight * pair_ce
    ranking_weight = float(loss_config.get("losses", {}).get(
        "constructed_decoy_ranking", 0.0))
    ranking_loss = loss.new_zeros(())
    if ranking_weight:
        if "j_raw" not in output or "pair_edge_index" not in output:
            raise ValueError("constructed_decoy_ranking requires explicit pair factors")
        edge = output["pair_edge_index"]
        pair_mask = batch["pair_contact_mask"].bool()
        if pair_mask.any():
            from .v3_losses import pair_ranking_loss
            pi, ri = edge[:, pair_mask]
            native = torch.stack([batch["protein_target"][pi],
                                  batch["rna_target"][ri]], -1).long()
            # Deterministic, guaranteed non-native one-step cyclic decoys.
            rna_decoy = native.clone()
            rna_decoy[:, 1] = (rna_decoy[:, 1] + 1) % output["j_raw"].shape[-1]
            protein_decoy = native.clone()
            protein_decoy[:, 0] = (protein_decoy[:, 0] + 1) % output["j_raw"].shape[-2]
            # Supervise both conditionals.  The former RNA-only cyclic decoy
            # made the explicit compatibility objective directionally
            # incomplete even though the architecture itself is symmetric.
            terms = []
            protein_edge_mask = pair_mask & batch["protein_design"][edge[0]].bool()
            rna_edge_mask = pair_mask & batch["rna_design"][edge[1]].bool()
            if protein_edge_mask.any():
                terms.append(pair_ranking_loss(
                    output.get("j_protein_raw", output["j_raw"])[protein_edge_mask],
                    torch.stack([batch["protein_target"][edge[0][protein_edge_mask]],
                                 batch["rna_target"][edge[1][protein_edge_mask]]], -1).long(),
                    rna_decoy[protein_edge_mask[pair_mask]]).raw)
            if rna_edge_mask.any():
                terms.append(pair_ranking_loss(
                    output.get("j_rna_raw", output["j_raw"])[rna_edge_mask],
                    torch.stack([batch["protein_target"][edge[0][rna_edge_mask]],
                                 batch["rna_target"][edge[1][rna_edge_mask]]], -1).long(),
                    protein_decoy[rna_edge_mask[pair_mask]]).raw)
            ranking_loss = torch.stack(terms).mean() if terms else loss.new_zeros(())
            loss = loss + ranking_weight * ranking_loss
    contrastive_weight = float(loss_config.get("losses", {}).get(
        "complex_contrastive", loss_config.get("complex_contrastive_weight", 0.0)))
    contrastive_loss = loss.new_zeros(())
    if contrastive_weight:
        if "j_raw" not in output or "pair_edge_index" not in output:
            raise ValueError("complex_contrastive requires explicit pair factors")
        from .v3_losses import complex_pair_contrastive_loss
        active_keys = []
        if batch["protein_design"].any():
            active_keys.append("j_protein_raw")
        if batch["rna_design"].any():
            active_keys.append("j_rna_raw")
        contrastive_loss = torch.stack([complex_pair_contrastive_loss(
            output.get(key, output["j_raw"]), output["pair_edge_index"],
            batch["protein_target"], batch["rna_target"],
            batch.get("protein_chain_labels"), batch.get("rna_chain_labels"),
            batch.get("pair_contact_mask"),
            margin=float(loss_config.get("losses", {}).get(
                "complex_contrastive_margin", 0.5)),
            protein_prior_logits=batch.get("protein_prior_logits"),
            rna_prior_logits=batch.get("rna_prior_logits"),
            prior_mix=float(loss_config.get("losses", {}).get(
                "complex_contrastive_prior_mix", 0.5)),
            protein_decoy_distribution=batch.get("protein_cross_complex_decoy"),
             rna_decoy_distribution=batch.get("rna_cross_complex_decoy"),
             direction="protein" if key == "j_protein_raw" else "rna").raw
            for key in active_keys]).mean()
        loss = loss + contrastive_weight * contrastive_loss
    contact_weight = float(loss_config.get("losses", {}).get(
        "contact_auxiliary", loss_config.get("contact_loss_weight", 0.0)))
    contact_ce = loss.new_zeros(())
    if contact_weight:
        if "contact_logits" not in output or "pair_contact_mask" not in batch:
            raise ValueError("contact_loss_weight requires pairwise contact outputs/labels")
        if not output["contact_logits"].requires_grad:
            raise ValueError(
                "contact_loss_weight is invalid for fixed safe-geometry contact logits")
        contact_ce = contact_classification_loss(output["contact_logits"],
                                                 batch["pair_contact_mask"])
        loss = loss + contact_weight * contact_ce
    # A valid complex can have no audited cross-polymer edges for one side.
    # Its adapter correction is intentionally zero, so there is no autograd
    # path for that side; attach a zero-valued parameter term to make the
    # optimizer step a well-defined no-op instead of raising in backward().
    if not loss.requires_grad:
        zero = torch.zeros((), device=loss.device)
        for parameter in model.parameters():
            zero = zero + parameter.sum() * 0.0
        loss = loss + zero
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite training loss")
    loss.backward()
    if hasattr(model, "core") and hasattr(model.core, "protein_from_rna"):
        p_grad = _grad_norm(model.core.protein_from_rna)
        r_grad = _grad_norm(model.core.rna_from_protein)
    elif (hasattr(model, "core") and hasattr(model.core, "protein_head")
          and hasattr(model.core, "rna_head")):
        p_grad = _grad_norm(model.core.protein_head)
        r_grad = _grad_norm(model.core.rna_head)
    elif hasattr(model, "core"):
        p_grad = _named_grad_norm(model, (
            "pair_factor.p_unary", "global_protein", "local_protein",
            "interface_memory.p_read", "pair_factor.pair_head"))
        r_grad = _named_grad_norm(model, (
            "pair_factor.r_unary", "global_rna", "local_rna",
            "interface_memory.r_read", "pair_factor.rna_pair_head"))
    else:
        p_module = getattr(model, "protein_direction", getattr(model, "p", model))
        r_module = getattr(model, "rna_direction", getattr(model, "r", model))
        p_grad = _grad_norm(p_module)
        r_grad = _grad_norm(r_module)
    if independent_optimizers:
        if not hasattr(model, "trainable_parameter_groups"):
            raise ValueError("independent side optimizers require side parameter groups")
        parameter_groups = model.trainable_parameter_groups()
        active = {
            "protein": bool(batch["protein_design"].any()),
            "rna": bool(batch["rna_design"].any()),
        }
        side_norms = []
        for side in ("protein", "rna"):
            if not active[side]:
                continue
            side_norms.append(torch.nn.utils.clip_grad_norm_(
                parameter_groups[side], gradient_clip_norm))
        total_grad = float(torch.stack([value.detach() for value in side_norms]).pow(2).sum().sqrt()
                           if side_norms else torch.tensor(0.0, device=loss.device))
        for side in ("protein", "rna"):
            if active[side]:
                optimizer[side].step()
    else:
        total_grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm))
        optimizer.step()
    pair_tensor = output.get("pair_logits")
    pair_rms = (float(pair_tensor.square().mean().sqrt().detach())
                if pair_tensor is not None and pair_tensor.numel() else 0.0)
    result: dict[str, float | None] = {"loss_total": float(loss.detach()),
            "loss_protein": float(p_loss.detach()) if p_loss is not None else None,
            "loss_rna": float(r_loss.detach()) if r_loss is not None else None,
            "grad_norm_protein_direction": p_grad, "grad_norm_rna_direction": r_grad,
            "grad_norm_total_before_clip": total_grad,
            "protein_correction_rms": float(output["protein_delta"].square().mean().sqrt().detach()),
            "rna_correction_rms": float(output["rna_delta"].square().mean().sqrt().detach()),
            "loss_pair_ce": float(pair_ce.detach()), "pair_sites": pair_sites,
            "loss_pair_ranking": float(ranking_loss.detach()),
            "loss_complex_contrastive": float(contrastive_loss.detach()),
            "protein_ce_weight": p_weight, "rna_ce_weight": r_weight,
            "generated_interface_condition_probability": sampling_probability,
            "loss_contact_ce": float(contact_ce.detach()),
            "loss_counterfactual_partner": float(counterfactual_partner.detach()),
            "pair_correction_rms": pair_rms}
    if "j_raw" in output:
        raw_pair = output.get("j_protein_raw", output["j_raw"])
        aggregate_pair = output.get("j_protein_aggregate", output["j_aggregate"])
        rna_raw_pair = output.get("j_rna_raw", raw_pair)
        rna_aggregate_pair = output.get("j_rna_aggregate", aggregate_pair)
        result["raw_pair_rms_protein"] = (float(raw_pair.square().mean().sqrt().detach())
                                           if raw_pair.numel() else 0.0)
        result["raw_pair_rms_rna"] = (float(rna_raw_pair.square().mean().sqrt().detach())
                                       if rna_raw_pair.numel() else 0.0)
        result["aggregate_pair_rms_protein"] = (float(aggregate_pair.square().mean().sqrt().detach())
                                                 if aggregate_pair.numel() else 0.0)
        result["aggregate_pair_rms_rna"] = (float(rna_aggregate_pair.square().mean().sqrt().detach())
                                             if rna_aggregate_pair.numel() else 0.0)
        # Backward-compatible metric names are explicit Protein aliases, not
        # a claim that the two directional laws were merged.
        result["raw_pair_rms"] = result["raw_pair_rms_protein"]
        result["aggregate_pair_rms"] = result["aggregate_pair_rms_protein"]
        if hasattr(model.core, "pair_factor"):
            result["grad_norm_pair_head"] = _grad_norm(model.core.pair_factor.pair_head)
            result["grad_norm_contact_head"] = _grad_norm(model.core.pair_factor.contact_head)
            result["grad_norm_interface_memory"] = _grad_norm(model.core.interface_memory)
        else:
            result["grad_norm_pair_head"] = _grad_norm(model.core)
            result["grad_norm_contact_head"] = 0.0
            result["grad_norm_interface_memory"] = 0.0
    result.update({f"loss_{key}": float(value.detach()) for key, value in details.items()})
    return result


def checkpoint_payload(model: torch.nn.Module,
                       optimizer: torch.optim.Optimizer | dict[str, torch.optim.Optimizer],
                       epoch: int, step: int, config: dict, split_hash: str,
                       prior_hashes: dict, best_validation: dict,
                       code_version: str, config_hash: str | None = None) -> dict:
    if isinstance(optimizer, dict):
        optimizer_state = {side: value.state_dict()
                           for side, value in optimizer.items()}
        legacy_optimizer = next(iter(optimizer.values())).state_dict()
    else:
        optimizer_state = None
        legacy_optimizer = optimizer.state_dict()
    payload = {"model": model.state_dict(), "optimizer": legacy_optimizer,
            "epoch": epoch, "step": step, "config": config, "split_hash": split_hash,
            "prior_hashes": prior_hashes, "best_validation": best_validation,
            "code_version": code_version, "config_sha256": config_hash,
            "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                          "torch_cpu": torch.random.get_rng_state(),
                          "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}
    if hasattr(model, "checkpoint_contract"):
        payload["model_contract"] = model.checkpoint_contract()
    if optimizer_state is not None:
        payload["optimizers"] = optimizer_state
    return payload
