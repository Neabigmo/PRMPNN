"""Loss composition for PRMPNN-v3 with explicit raw/weighted accounting."""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LossTerm:
    raw: torch.Tensor
    weight: float
    count: int

    @property
    def weighted(self) -> torch.Tensor:
        return self.raw * self.weight


def complex_side_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> LossTerm:
    mask = mask.bool()
    raw = F.cross_entropy(logits[mask], target[mask].long()) if mask.any() else logits.sum() * 0.0
    return LossTerm(raw, 1.0, int(mask.sum()))


def raw_conditioned_pair_loss(j_raw: torch.Tensor, edge_index: torch.Tensor,
                              protein_logits: torch.Tensor, rna_logits: torch.Tensor,
                              protein_target: torch.Tensor, rna_target: torch.Tensor,
                              edge_mask: torch.Tensor,
                              protein_partner_distribution: torch.Tensor | None = None,
                              rna_partner_distribution: torch.Tensor | None = None,
                              rna_j_raw: torch.Tensor | None = None,
                              protein_j_raw: torch.Tensor | None = None) -> LossTerm:
    """Supervise J through the same causal partner distributions as deployment."""
    mask = edge_mask.bool()
    if not mask.any():
        return LossTerm(j_raw.sum() * 0.0, 1.0, 0)
    pi, ri = edge_index[:, mask]
    pair = j_raw[mask] if protein_j_raw is None else protein_j_raw[mask]
    rna_pair = pair if rna_j_raw is None else rna_j_raw[mask]
    if protein_partner_distribution is None:
        p_partner = F.one_hot(protein_target[pi].long(), pair.shape[-2]).to(pair.dtype)
    else:
        p_partner = protein_partner_distribution[mask]
    if rna_partner_distribution is None:
        r_partner = F.one_hot(rna_target[ri].long(), pair.shape[-1]).to(pair.dtype)
    else:
        r_partner = rna_partner_distribution[mask]
    p_message = torch.einsum("eab,eb->ea", pair, r_partner)
    r_message = torch.einsum("eab,ea->eb", rna_pair, p_partner)
    p_losses = F.cross_entropy(
        protein_logits[pi].detach() + p_message,
        protein_target[pi].long(), reduction="none")
    r_losses = F.cross_entropy(
        rna_logits[ri].detach() + r_message,
        rna_target[ri].long(), reduction="none")
    values = []
    for losses, indices in ((p_losses, pi), (r_losses, ri)):
        node_means = [losses[indices == node].mean() for node in torch.unique(indices)]
        if node_means:
            values.append(torch.stack(node_means).mean())
    return LossTerm(torch.stack(values).mean(), 1.0, int(len(pi)))


def raw_conditioned_pair_compatibility_loss(
        protein_j_raw: torch.Tensor, rna_j_raw: torch.Tensor,
        edge_index: torch.Tensor,
        protein_prior_logits: torch.Tensor, rna_prior_logits: torch.Tensor,
        protein_target: torch.Tensor, rna_target: torch.Tensor,
        protein_edge_mask: torch.Tensor, rna_edge_mask: torch.Tensor,
        protein_partner_distribution: torch.Tensor | None = None,
        rna_partner_distribution: torch.Tensor | None = None,
        protein_j_deployed: torch.Tensor | None = None,
        rna_j_deployed: torch.Tensor | None = None,
        repair_only: bool = False,
        standalone_compatibility: bool = False) -> LossTerm:
    """Train the raw directional 20x4 tables at the edge level.

    The deployed pair path is a per-edge expected compatibility followed by
    scatter/gating.  This objective supervises that same expectation before
    aggregation, while keeping separate Protein and RNA edge masks.  It is
    intentionally distinct from ``deployed_pair_residual_loss``: supervising
    the already-aggregated node residual cannot identify which contact edge
    supplied a correction and leaves the raw pair factor nearly untrained.
    """
    pi_all, ri_all = edge_index
    values: list[torch.Tensor] = []
    count = 0

    p_mask = protein_edge_mask.bool()
    if repair_only:
        p_mask = p_mask & (
            protein_prior_logits[pi_all].argmax(-1) != protein_target[pi_all].long())
    if p_mask.any():
        pi, ri = pi_all[p_mask], ri_all[p_mask]
        table = protein_j_raw[p_mask]
        if rna_partner_distribution is None:
            partner = F.one_hot(rna_target[ri].long(), table.shape[-1]).to(table.dtype)
        else:
            partner = rna_partner_distribution[p_mask].to(table.dtype)
        messages = [torch.einsum("eab,eb->ea", table, partner)]
        if protein_j_deployed is not None:
            messages.append(torch.einsum(
                "eab,eb->ea", protein_j_deployed[p_mask], partner))
        if standalone_compatibility:
            values.append(F.cross_entropy(
                messages[0], protein_target[pi].long()))
        else:
            values.append(torch.stack([
                F.cross_entropy(protein_prior_logits[pi].detach() + message,
                                protein_target[pi].long())
                for message in messages]).mean())
        count += int(p_mask.sum())

    r_mask = rna_edge_mask.bool()
    if repair_only:
        r_mask = r_mask & (
            rna_prior_logits[ri_all].argmax(-1) != rna_target[ri_all].long())
    if r_mask.any():
        pi, ri = pi_all[r_mask], ri_all[r_mask]
        table = rna_j_raw[r_mask]
        if protein_partner_distribution is None:
            partner = F.one_hot(protein_target[pi].long(), table.shape[-2]).to(table.dtype)
        else:
            partner = protein_partner_distribution[r_mask].to(table.dtype)
        messages = [torch.einsum("eab,ea->eb", table, partner)]
        if rna_j_deployed is not None:
            messages.append(torch.einsum(
                "eab,ea->eb", rna_j_deployed[r_mask], partner))
        if standalone_compatibility:
            values.append(F.cross_entropy(
                messages[0], rna_target[ri].long()))
        else:
            values.append(torch.stack([
                F.cross_entropy(rna_prior_logits[ri].detach() + message,
                                rna_target[ri].long())
                for message in messages]).mean())
        count += int(r_mask.sum())

    if not values:
        raw = (protein_j_raw.sum() + rna_j_raw.sum()) * 0.0
    else:
        raw = torch.stack(values).mean()
    return LossTerm(raw, 1.0, count)


def deployed_pair_residual_loss(
        protein_prior_logits: torch.Tensor, rna_prior_logits: torch.Tensor,
        protein_pair_delta: torch.Tensor, rna_pair_delta: torch.Tensor,
        protein_target: torch.Tensor, rna_target: torch.Tensor,
        protein_mask: torch.Tensor, rna_mask: torch.Tensor,
        repair_only: bool = False) -> LossTerm:
    """Supervise the exact pair correction used by the deployed model.

    Unlike the legacy per-edge objective, this loss is applied after edge
    aggregation, directional heads, gates and calibration.  Each direction is
    supervised only when that side is actually designed.
    """
    values: list[torch.Tensor] = []
    count = 0
    for prior, delta, target, mask in (
            (protein_prior_logits, protein_pair_delta, protein_target, protein_mask),
            (rna_prior_logits, rna_pair_delta, rna_target, rna_mask)):
        active = mask.bool()
        if repair_only:
            # The frozen prior is already the correct decision on these sites;
            # the pair branch must not be rewarded for moving them.  This is
            # deliberately a decision-level filter, not a label-derived
            # interface filter, and therefore remains valid at Val/inference.
            active = active & (prior.argmax(-1) != target.long())
        if active.any():
            values.append(F.cross_entropy(
                prior[active].detach() + delta[active], target[active].long()))
            count += int(active.sum())
    raw = torch.stack(values).mean() if values else (
        protein_pair_delta.sum() + rna_pair_delta.sum()) * 0.0
    return LossTerm(raw, 1.0, count)


def pair_ranking_loss(j_raw: torch.Tensor, native_pairs: torch.Tensor,
                      decoy_pairs: torch.Tensor, margin: float = 0.5) -> LossTerm:
    """Rank native candidates above explicitly constructed decoys."""
    if not j_raw.numel():
        return LossTerm(j_raw.sum() * 0.0, 1.0, 0)
    edge = torch.arange(len(j_raw), device=j_raw.device)
    native = j_raw[edge, native_pairs[:, 0], native_pairs[:, 1]]
    decoy = j_raw[edge, decoy_pairs[:, 0], decoy_pairs[:, 1]]
    return LossTerm(F.relu(margin - native + decoy).mean(), 1.0, len(j_raw))


def _within_chain_roll(values: torch.Tensor, chain_labels: torch.Tensor | None,
                       direction: int = 1) -> torch.Tensor:
    """Composition-preserving sequence permutation that never crosses chains."""
    out = values.clone()
    if chain_labels is None:
        return torch.roll(values, shifts=direction, dims=0) if len(values) > 1 else out
    labels = chain_labels.to(values.device)
    for chain in torch.unique(labels):
        positions = torch.where(labels == chain)[0]
        if len(positions) > 1:
            out[positions] = values[positions].roll(shifts=direction, dims=0)
    return out


def complex_pair_contrastive_loss(
        j_raw: torch.Tensor, edge_index: torch.Tensor,
        protein_target: torch.Tensor, rna_target: torch.Tensor,
        protein_chain_labels: torch.Tensor | None = None,
        rna_chain_labels: torch.Tensor | None = None,
        edge_mask: torch.Tensor | None = None, margin: float = 0.5,
        protein_prior_logits: torch.Tensor | None = None,
        rna_prior_logits: torch.Tensor | None = None,
        prior_mix: float = 0.5,
        protein_decoy_distribution: torch.Tensor | None = None,
        rna_decoy_distribution: torch.Tensor | None = None,
        direction: str = "joint") -> LossTerm:
    """Rank native complex compatibility above chain-preserving partner swaps.

    This is deliberately sequence-level rather than another one-residue
    cyclic decoy.  It trains the interaction term to distinguish a compatible
    interface from a composition-matched but differently ordered partner,
    without exposing the decoy as an input at inference.
    """
    if not j_raw.numel():
        return LossTerm(j_raw.sum() * 0.0, 1.0, 0)
    mask = (torch.ones(edge_index.shape[1], dtype=torch.bool, device=j_raw.device)
            if edge_mask is None else edge_mask.bool())
    if not mask.any():
        return LossTerm(j_raw.sum() * 0.0, 1.0, 0)
    pi, ri = edge_index[:, mask]
    p = F.one_hot(protein_target.long(), j_raw.shape[-2]).to(j_raw.dtype)
    r = F.one_hot(rna_target.long(), j_raw.shape[-1]).to(j_raw.dtype)
    if protein_prior_logits is not None:
        if protein_prior_logits.shape != p.shape:
            raise ValueError("protein_prior_logits shape does not match J vocabulary")
        p = (1.0 - float(prior_mix)) * p + float(prior_mix) * F.softmax(
            protein_prior_logits.detach(), -1)
    if rna_prior_logits is not None:
        if rna_prior_logits.shape != r.shape:
            raise ValueError("rna_prior_logits shape does not match J vocabulary")
        r = (1.0 - float(prior_mix)) * r + float(prior_mix) * F.softmax(
            rna_prior_logits.detach(), -1)
    r_swap = (_within_chain_roll(r, rna_chain_labels, direction=1)
              if rna_decoy_distribution is None else rna_decoy_distribution.to(r))
    p_swap = (_within_chain_roll(p, protein_chain_labels, direction=-1)
              if protein_decoy_distribution is None else protein_decoy_distribution.to(p))
    if r_swap.shape != r.shape or p_swap.shape != p.shape:
        raise ValueError("cross-complex decoy distributions must match target-side shapes")
    edge_ids = torch.arange(len(pi), device=j_raw.device)
    pair = j_raw[mask]
    native = torch.einsum("eab,ea,eb->e", pair, p[pi], r[ri])
    r_decoy = torch.einsum("eab,ea,eb->e", pair, p[pi], r_swap[ri])
    p_decoy = torch.einsum("eab,ea,eb->e", pair, p_swap[pi], r[ri])
    if direction not in {"protein", "rna", "joint"}:
        raise ValueError("direction must be protein, rna or joint")
    if direction == "protein":
        # Protein conditional: change only the partner RNA.
        decoy = r_decoy
    elif direction == "rna":
        # RNA conditional: change only the partner protein.
        decoy = p_decoy
    else:
        decoy = 0.5 * (r_decoy + p_decoy)
    raw = F.relu(float(margin) - native.mean() + decoy.mean())
    return LossTerm(raw, 1.0, int(mask.sum()))


def region_prior_kl(logits: torch.Tensor, prior_logits: torch.Tensor,
                    shell: torch.Tensor, weights: dict[int, float],
                    design_mask: torch.Tensor | None = None) -> LossTerm:
    values, count = [], 0
    for region, weight in weights.items():
        mask = shell == int(region)
        if design_mask is not None:
            mask = mask & design_mask.bool()
        if mask.any() and weight:
            prior = F.softmax(prior_logits[mask].detach(), -1)
            values.append(float(weight) * F.kl_div(F.log_softmax(logits[mask], -1), prior, reduction="batchmean"))
            count += int(mask.sum())
    raw = torch.stack(values).sum() if values else logits.sum() * 0.0
    return LossTerm(raw, 1.0, count)


def compose_terms(terms: dict[str, LossTerm]) -> tuple[torch.Tensor, dict[str, float | int]]:
    total = torch.stack([term.weighted for term in terms.values()]).sum()
    log: dict[str, float | int] = {"loss_total": float(total.detach())}
    for name, term in terms.items():
        log[f"{name}_raw"] = float(term.raw.detach())
        log[f"{name}_weight"] = term.weight
        log[f"{name}_weighted"] = float(term.weighted.detach())
        log[f"{name}_count"] = term.count
    return total, log

