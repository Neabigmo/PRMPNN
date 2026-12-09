from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def interface_balanced_side_loss(logits: torch.Tensor, target: torch.Tensor,
                                 design_mask: torch.Tensor,
                                 interface_mask: torch.Tensor) -> torch.Tensor:
    design = design_mask.bool()
    if not design.any():
        raise ValueError("side has no design tokens")
    per_token = F.cross_entropy(logits[design], target[design].long(), reduction="none")
    selected_interface = interface_mask[design].bool()
    regions = []
    if selected_interface.any():
        regions.append(per_token[selected_interface].mean())
    if (~selected_interface).any():
        regions.append(per_token[~selected_interface].mean())
    return torch.stack(regions).mean()


def prior_anchored_side_loss(logits: torch.Tensor, prior_logits: torch.Tensor,
                             target: torch.Tensor, design_mask: torch.Tensor,
                             interface_mask: torch.Tensor,
                             interface_aux_weight: float = 0.0,
                             non_interface_prior_kl_weight: float = 0.0,
                             argmax_margin_weight: float = 0.0,
                             argmax_margin: float = 0.0,
                             repair_only: bool = False) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Optimize overall fit while keeping off-interface residuals near the prior.

    The previous region-balanced loss assigned 50% of the objective to interface
    residues even when they were a small minority.  This objective uses the
    deployment-aligned overall token NLL as primary, permits a modest explicit
    interface auxiliary, and treats the frozen prior as a trust-region anchor
    away from the audited interface.
    """
    if (interface_aux_weight < 0 or non_interface_prior_kl_weight < 0
            or argmax_margin_weight < 0 or argmax_margin < 0):
        raise ValueError("loss weights must be non-negative")
    if argmax_margin_weight and argmax_margin <= 0:
        raise ValueError("argmax_margin must be positive when its weight is non-zero")
    design = design_mask.bool()
    if not design.any():
        raise ValueError("side has no design tokens")
    selected_logits = logits[design]
    selected_target = target[design].long()
    overall = F.cross_entropy(selected_logits, selected_target)
    selected_interface = interface_mask[design].bool()
    interface = overall.new_zeros(())
    if selected_interface.any():
        interface = F.cross_entropy(selected_logits[selected_interface],
                                    selected_target[selected_interface])
    non_interface_kl = overall.new_zeros(())
    non_interface = ~selected_interface
    if non_interface.any() and non_interface_prior_kl_weight:
        prior_prob = F.softmax(prior_logits[design][non_interface].detach(), dim=-1)
        non_interface_kl = F.kl_div(
            F.log_softmax(selected_logits[non_interface], dim=-1),
            prior_prob, reduction="batchmean").clamp_min(0.0)
    total = (overall + interface_aux_weight * interface
             + non_interface_prior_kl_weight * non_interface_kl)
    margin_loss = overall.new_zeros(())
    if argmax_margin_weight:
        margin_selected = torch.ones_like(selected_target, dtype=torch.bool)
        if repair_only:
            prior_wrong = prior_logits[design].argmax(-1) != selected_target
            margin_selected = selected_interface & prior_wrong
        if margin_selected.any():
            margin_logits = selected_logits[margin_selected]
            margin_target = selected_target[margin_selected]
            target_logit = margin_logits.gather(1, margin_target[:, None]).squeeze(1)
            other_logits = margin_logits.clone()
            other_logits.scatter_(1, margin_target[:, None], float("-inf"))
            best_other = other_logits.max(dim=1).values
            margin_loss = F.relu(argmax_margin - (target_logit - best_other)).mean()
        total = total + argmax_margin_weight * margin_loss
    return total, {"overall_nll": overall, "interface_nll": interface,
                   "non_interface_prior_kl": non_interface_kl,
                   "argmax_margin": margin_loss}


def repair_gate_binary_loss(
        gate_logits: torch.Tensor,
        prior_logits: torch.Tensor,
        target: torch.Tensor,
        design_mask: torch.Tensor,
        evidence_mask: torch.Tensor,
        repair_gate_target: str = "prior_wrong",
        gate_candidate_logits: torch.Tensor | None = None,
        gate_positive_mask: torch.Tensor | None = None,
        gate_positive_weight: float | None = None,
        gate_decision_threshold: float = 0.5,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute one calibrated gate loss over a real collection of sites.

    Refinement training may obtain one model output per hidden position.  The
    caller must concatenate those outputs before calling this function.  A
    per-position BCE has no class imbalance to correct (each ``batch`` has one
    label), so it silently turns the configured ``auto`` weighting into 1.0.
    Keeping the target construction here also guarantees that teacher-forced,
    refinement, and free-running paths use the same gate semantics.
    """
    if repair_gate_target not in {"prior_wrong", "helpful_correction",
                                  "interface_prior_wrong"}:
        raise ValueError(f"unsupported repair gate target: {repair_gate_target}")
    if not 0.0 < gate_decision_threshold < 1.0:
        raise ValueError("gate_decision_threshold must be in (0, 1)")
    active = design_mask.bool() & evidence_mask.bool()
    if not active.any():
        zero = gate_logits.sum() * 0.0
        return zero, {"gate_positive_sites": zero, "gate_sites": zero,
                      "gate_positive_weight": zero}

    selected_gate = gate_logits[active]
    prior = prior_logits[active].detach()
    labels = target[active].long()

    def target_margin(values: torch.Tensor) -> torch.Tensor:
        target_value = values.gather(1, labels[:, None]).squeeze(1)
        competitors = values.clone()
        competitors.scatter_(1, labels[:, None], float("-inf"))
        return target_value - competitors.max(-1).values

    prior_wrong = prior.argmax(-1) != labels
    gate_target = prior_wrong
    if repair_gate_target == "interface_prior_wrong":
        if gate_positive_mask is None:
            raise ValueError(
                "interface_prior_wrong requires an explicit interface mask")
        gate_target = prior_wrong & gate_positive_mask[active].bool()
    elif repair_gate_target == "helpful_correction":
        candidate = (prior if gate_candidate_logits is None
                     else gate_candidate_logits[active].detach())
        gate_target = prior_wrong & (target_margin(candidate) > 0.0)

    # A gate controls an *action*, not an arbitrary design site.  Sites where
    # the candidate and prior have the same top-1 decision are deployment
    # no-ops; treating their overwhelming count as negatives trained the gate
    # to close everywhere while reporting a small BCE.  Restrict supervision
    # to actual candidate actions, then normalize helpful and harmful actions
    # independently so class frequency cannot change the objective.
    candidate = (prior if gate_candidate_logits is None
                 else gate_candidate_logits[active].detach())
    actionable = candidate.argmax(-1) != prior.argmax(-1)
    positive_mask = actionable & gate_target
    negative_mask = actionable & ~gate_target
    positives = positive_mask.sum()
    negatives = negative_mask.sum()
    if not positive_mask.any() or not negative_mask.any():
        zero = selected_gate.sum() * 0.0
        return zero, {
            "gate_positive_sites": positives,
            "gate_negative_sites": negatives,
            "gate_actionable_sites": actionable.sum(),
            "gate_sites": selected_gate.new_tensor(float(gate_target.numel())),
            "gate_positive_weight": selected_gate.new_tensor(1.0),
        }

    boundary = selected_gate.new_tensor(math.log(
        gate_decision_threshold / (1.0 - gate_decision_threshold)))
    centered_gate = selected_gate - boundary
    positive_loss = F.softplus(-centered_gate[positive_mask]).mean()
    negative_loss = F.softplus(centered_gate[negative_mask]).mean()
    if gate_positive_weight is None:
        positive_weight = selected_gate.new_tensor(1.0)
    else:
        if gate_positive_weight <= 0.0:
            raise ValueError("gate_positive_weight must be positive")
        positive_weight = selected_gate.new_tensor(float(gate_positive_weight))
    # The default is a strict 50/50 action objective.  An explicit weight is
    # interpreted as a relative utility cost, not a sample-frequency repair.
    gate_bce = (positive_weight * positive_loss + negative_loss) / (
        positive_weight + 1.0)
    return gate_bce, {
        "gate_positive_sites": positives,
        "gate_negative_sites": negatives,
        "gate_actionable_sites": actionable.sum(),
        "gate_sites": selected_gate.new_tensor(float(gate_target.numel())),
        "gate_positive_weight": positive_weight,
        "gate_decision_threshold": selected_gate.new_tensor(
            gate_decision_threshold),
    }


def target_scoped_acceptance_loss(
        candidate_logits: torch.Tensor, prior_logits: torch.Tensor,
        target: torch.Tensor, evidence_mask: torch.Tensor,
        interface_mask: torch.Tensor, gate_logits: torch.Tensor,
        repair_margin: float = 0.30, repair_ce_weight: float = 1.0,
        preserve_kl_weight: float = 2.0,
        preserve_margin: float = 0.20,
        preserve_margin_weight: float = 1.0,
        off_interface_identity_weight: float = 2.0,
        gate_weight: float = 1.0,
        gate_positive_weight: float | None = None,
        repair_gate_target: str = "prior_wrong",
        gate_candidate_logits: torch.Tensor | None = None,
        gate_positive_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Learn a candidate correction and its acceptance decision together.

    The frozen inverse-folding prior remains the base model.  Candidate logits
    may repair prior-wrong native-interface sites, must preserve prior-correct
    interface sites, and are driven back to the prior on safe-geometry sites
    that are not native interface.  The independent gate learns the first
    question -- whether the frozen prior is wrong at a true interface site --
    while the candidate learns the separate question of how to correct it.
    Every term is a per-site mean, so contact degree cannot reweight a complex.
    """
    if min(repair_margin, repair_ce_weight, preserve_kl_weight,
           preserve_margin, preserve_margin_weight,
           off_interface_identity_weight, gate_weight) < 0.0:
        raise ValueError("target-scoped acceptance weights must be non-negative")
    if candidate_logits.shape != prior_logits.shape:
        raise ValueError("candidate/prior logit shape mismatch")
    site_count = candidate_logits.shape[0]
    if target.shape != (site_count,) or evidence_mask.shape != (site_count,):
        raise ValueError("target/evidence shape mismatch")
    if interface_mask.shape != (site_count,) or gate_logits.shape != (site_count,):
        raise ValueError("interface/gate shape mismatch")

    evidence = evidence_mask.bool()
    interface = interface_mask.bool() & evidence
    outside = evidence & ~interface_mask.bool()
    prior = prior_logits.detach()
    labels = target.long()
    prior_correct = prior.argmax(-1) == labels
    repair_sites = interface & ~prior_correct
    preserve_sites = interface & prior_correct

    def _margin(values: torch.Tensor) -> torch.Tensor:
        chosen = values.gather(1, labels[:, None]).squeeze(1)
        competitors = values.clone()
        competitors.scatter_(1, labels[:, None], float("-inf"))
        return chosen - competitors.max(-1).values

    zero = candidate_logits.sum() * 0.0
    # One selected site is one statistical observation.  Normalize every
    # correction contract by the same selected-site denominator before its
    # declared weight is applied.  The former independent subset means made a
    # single repair site contribute as much as many preservation sites and
    # caused update magnitude to depend on the accidental class composition
    # of a complex.
    selected_sites = evidence.sum().to(candidate_logits.dtype)
    site_denominator = selected_sites.clamp_min(1.0)
    candidate_margin = _margin(candidate_logits)
    repair = zero
    repair_ce = zero
    if repair_sites.any():
        repair = (F.relu(
            repair_margin - candidate_margin[repair_sites]).sum()
                  / site_denominator)
        repair_ce = (F.cross_entropy(
            candidate_logits[repair_sites], labels[repair_sites],
            reduction="sum") / site_denominator)

    preserve_kl = zero
    preserve_decision_margin = zero
    if preserve_sites.any():
        preserve_kl = (F.kl_div(
            F.log_softmax(candidate_logits[preserve_sites], -1),
            F.softmax(prior[preserve_sites], -1), reduction="none"
        ).sum(-1).sum() / site_denominator)
        # KL proximity does not preserve an argmax when the frozen prior has a
        # narrow decision margin (especially in the 20-class protein head).
        # Protect the native class explicitly at prior-correct interface sites.
        preserve_decision_margin = (F.relu(
            preserve_margin - candidate_margin[preserve_sites]).sum()
                                    / site_denominator)

    outside_identity = zero
    if outside.any():
        # Logit-space identity is invariant to the prior confidence and
        # directly enforces a zero residual outside the supervised interface.
        candidate_delta = candidate_logits[outside] - prior[outside]
        candidate_delta = candidate_delta - candidate_delta.mean(-1, keepdim=True)
        outside_identity = (candidate_delta.square().mean(-1).sum()
                            / site_denominator)

    gate_bce = zero
    gate_details: dict[str, torch.Tensor] = {}
    if gate_weight:
        gate_bce, gate_details = repair_gate_binary_loss(
            gate_logits, prior_logits, target,
            torch.ones_like(evidence, dtype=torch.bool), evidence,
            repair_gate_target, gate_candidate_logits,
            gate_positive_mask, gate_positive_weight)

    total = (repair + repair_ce_weight * repair_ce
             + preserve_kl_weight * preserve_kl
             + preserve_margin_weight * preserve_decision_margin
             + off_interface_identity_weight * outside_identity
             + gate_weight * gate_bce)
    return total, {
        "acceptance_repair_margin": repair,
        "acceptance_repair_ce": repair_ce,
        "acceptance_preserve_kl": preserve_kl,
        "acceptance_preserve_margin": preserve_decision_margin,
        "acceptance_off_interface_identity": outside_identity,
        "acceptance_gate_bce": gate_bce,
        "acceptance_repair_sites": repair_sites.sum().to(candidate_logits.dtype),
        "acceptance_preserve_sites": preserve_sites.sum().to(candidate_logits.dtype),
        "acceptance_off_interface_sites": outside.sum().to(candidate_logits.dtype),
        "acceptance_selected_sites": selected_sites,
        "acceptance_site_denominator": site_denominator,
        **{f"acceptance_{key}": value for key, value in gate_details.items()},
    }


def bilateral_decision_loss(logits: torch.Tensor, prior_logits: torch.Tensor,
                            target: torch.Tensor, design_mask: torch.Tensor,
                            evidence_mask: torch.Tensor,
                            repair_margin: float = 0.30,
                            preserve_floor: float = 0.05,
                            preserve_cap: float = 2.0,
                            repair_ce_weight: float = 0.25,
                            residual_l2_weight: float = 0.01,
                            repair_gate_logits: torch.Tensor | None = None,
                            repair_gate_weight: float = 0.25,
                            gate_only: bool = False,
                            candidate_pairwise_weight: float = 0.0,
                            candidate_pairwise_margin: float = 0.30,
                            candidate_pairwise_cap: float = 1.0,
                            preserve_kl_weight: float = 0.0,
                            repair_gate_target: str = "prior_wrong",
                            gate_candidate_logits: torch.Tensor | None = None,
                            gate_positive_mask: torch.Tensor | None = None,
                            gate_positive_weight: float | None = None,
                            ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Repair frozen-prior mistakes without sacrificing correct decisions.

    Only residues with a safe cross-partner edge are trainable.  Prior-wrong
    sites receive a target-margin repair objective; prior-correct sites must
    retain a positive target margin, capped so an overconfident prior cannot
    dominate training.  This is the complete side objective for the clean
    bilateral architecture, not an auxiliary patch on top of token-wide CE.
    """
    if min(repair_margin, preserve_floor, preserve_cap,
           repair_ce_weight, residual_l2_weight, candidate_pairwise_weight,
           candidate_pairwise_margin, candidate_pairwise_cap,
           preserve_kl_weight) < 0:
        raise ValueError("bilateral decision-loss values must be non-negative")
    if preserve_cap < preserve_floor:
        raise ValueError("preserve_cap must be at least preserve_floor")
    if repair_gate_target not in {"prior_wrong", "helpful_correction",
                                  "interface_prior_wrong"}:
        raise ValueError(f"unsupported repair gate target: {repair_gate_target}")
    active = design_mask.bool() & evidence_mask.bool()
    if not active.any():
        zero = logits.sum() * 0.0
        return zero, {"repair_margin": zero, "preserve_margin": zero,
                      "repair_ce": zero, "residual_l2": zero,
                      "candidate_pairwise": zero,
                      "preserve_kl": zero,
                      "repair_sites": zero, "preserve_sites": zero}

    selected = logits[active]
    prior = prior_logits[active].detach()
    labels = target[active].long()

    def target_margin(values: torch.Tensor) -> torch.Tensor:
        target_value = values.gather(1, labels[:, None]).squeeze(1)
        competitors = values.clone()
        competitors.scatter_(1, labels[:, None], float("-inf"))
        return target_value - competitors.max(-1).values

    prior_margin = target_margin(prior)
    adapted_margin = target_margin(selected)
    prior_correct = prior.argmax(-1) == labels
    prior_wrong = ~prior_correct

    repair = selected.sum() * 0.0
    repair_ce = selected.sum() * 0.0
    if prior_wrong.any():
        repair = F.relu(repair_margin - adapted_margin[prior_wrong]).mean()
        repair_ce = F.cross_entropy(selected[prior_wrong], labels[prior_wrong])

    preserve = selected.sum() * 0.0
    preserve_kl = selected.sum() * 0.0
    if prior_correct.any():
        required = prior_margin[prior_correct].clamp(
            min=preserve_floor, max=preserve_cap)
        preserve = F.relu(required - adapted_margin[prior_correct]).mean()
        preserve_kl = F.kl_div(
            F.log_softmax(selected[prior_correct], -1),
            F.softmax(prior[prior_correct], -1), reduction="batchmean")

    residual_l2 = (selected - prior).square().mean()
    pairwise = selected.sum() * 0.0
    if prior_wrong.any() and candidate_pairwise_weight:
        repair_logits = selected[prior_wrong]
        repair_labels = labels[prior_wrong]
        target_value = repair_logits.gather(
            1, repair_labels[:, None]).squeeze(1)
        pair_margin = target_value[:, None] - repair_logits
        competitor = ~F.one_hot(
            repair_labels, repair_logits.shape[-1]).bool()
        # Average competitors within each site, cap the site's contribution,
        # then average sites. One very hard residue can no longer consume the
        # whole RNA update.
        per_site = F.relu(
            candidate_pairwise_margin - pair_margin)[competitor].reshape(
                len(repair_logits), repair_logits.shape[-1] - 1).mean(-1)
        # Smoothly bound each site while retaining gradient for hard errors.
        # clamp_max() made every site above the cap exactly gradient-free,
        # which disabled learning on the residues that needed the largest
        # correction.
        if candidate_pairwise_cap > 0:
            per_site = candidate_pairwise_cap * (
                1.0 - torch.exp(-per_site / candidate_pairwise_cap))
        pairwise = per_site.mean()
    gate_bce = selected.sum() * 0.0
    gate_details: dict[str, torch.Tensor] = {}
    if repair_gate_logits is not None:
        gate_bce, gate_details = repair_gate_binary_loss(
            repair_gate_logits, prior_logits, target, design_mask,
            evidence_mask, repair_gate_target, gate_candidate_logits,
            gate_positive_mask, gate_positive_weight)
    total = (gate_bce if gate_only else
             repair + preserve + repair_ce_weight * repair_ce
             + preserve_kl_weight * preserve_kl
             + repair_gate_weight * gate_bce
             + candidate_pairwise_weight * pairwise
             + residual_l2_weight * residual_l2)
    return total, {
        "repair_margin": repair,
        "preserve_margin": preserve,
        "preserve_kl": preserve_kl,
        "repair_ce": repair_ce,
        "residual_l2": residual_l2,
        "repair_gate_bce": gate_bce,
        **gate_details,
        "candidate_pairwise": pairwise,
        "repair_sites": prior_wrong.sum().to(selected.dtype),
        "preserve_sites": prior_correct.sum().to(selected.dtype),
    }


def multitask_loss(task_type: str, protein_loss: torch.Tensor | None,
                   rna_loss: torch.Tensor | None) -> torch.Tensor:
    if task_type == "protein_only" and protein_loss is not None:
        return protein_loss
    if task_type == "rna_only" and rna_loss is not None:
        return rna_loss
    if task_type == "joint" and protein_loss is not None and rna_loss is not None:
        return 0.5 * protein_loss + 0.5 * rna_loss
    raise ValueError("loss availability does not match task type")


def pairwise_contact_loss(pair_logits: torch.Tensor, edge_index: torch.Tensor,
                          protein_prior_logits: torch.Tensor,
                          rna_prior_logits: torch.Tensor,
                          protein_target: torch.Tensor, rna_target: torch.Tensor,
                          supervision_mask: torch.Tensor,
                          rna_pair_logits: torch.Tensor | None = None) -> torch.Tensor:
    """Prior-conditioned CE over native amino-acid/base contact pairs.

    ``pair_logits`` is a double-centered interaction term and therefore must
    not be asked to relearn the two single-side marginals.  The joint score is
    ``L_P(a) + L_R(b) + J(a,b)`` as in the reviewed PRIF objective.
    """
    mask = supervision_mask.bool()
    if pair_logits.shape != (edge_index.shape[1], 20, 4):
        raise ValueError("pair factor shape mismatch")
    if mask.shape != (edge_index.shape[1],):
        raise ValueError("pair supervision mask shape mismatch")
    if not mask.any():
        return pair_logits.sum() * 0.0
    pi, ri = edge_index[:, mask]
    target = protein_target[pi].long() * 4 + rna_target[ri].long()
    joint = (pair_logits[mask]
             + protein_prior_logits[pi, :, None].detach()
             + rna_prior_logits[ri, None, :].detach())
    protein_loss = F.cross_entropy(joint.flatten(1), target)
    if rna_pair_logits is None:
        return protein_loss
    if rna_pair_logits.shape != pair_logits.shape:
        raise ValueError("RNA pair factor shape mismatch")
    rna_joint = (rna_pair_logits[mask]
                 + protein_prior_logits[pi, :, None].detach()
                 + rna_prior_logits[ri, None, :].detach())
    return 0.5 * (protein_loss + F.cross_entropy(rna_joint.flatten(1), target))


def conditioned_pairwise_contact_loss(
        pair_logits: torch.Tensor, edge_index: torch.Tensor,
        protein_prior_logits: torch.Tensor, rna_prior_logits: torch.Tensor,
        protein_partner_distribution: torch.Tensor,
        rna_partner_distribution: torch.Tensor,
        protein_target: torch.Tensor, rna_target: torch.Tensor,
        supervision_mask: torch.Tensor,
        protein_design: torch.Tensor, rna_design: torch.Tensor,
        rna_pair_logits: torch.Tensor | None = None) -> torch.Tensor:
    """Supervise the causal partner-conditioned marginals used at inference."""
    mask = supervision_mask.bool()
    if pair_logits.shape != (edge_index.shape[1], 20, 4):
        raise ValueError("pair factor shape mismatch")
    if protein_partner_distribution.shape != (edge_index.shape[1], 20):
        raise ValueError("protein partner distribution shape mismatch")
    if rna_partner_distribution.shape != (edge_index.shape[1], 4):
        raise ValueError("rna partner distribution shape mismatch")
    if rna_pair_logits is not None and rna_pair_logits.shape != pair_logits.shape:
        raise ValueError("RNA pair factor shape mismatch")
    if mask.shape != (edge_index.shape[1],):
        raise ValueError("pair supervision mask shape mismatch")
    pi, ri = edge_index
    terms = []
    p_mask = mask & protein_design[pi].bool()
    if p_mask.any():
        p_logits = (protein_prior_logits[pi[p_mask]].detach()
                    + torch.einsum("eab,eb->ea", pair_logits[p_mask],
                                   rna_partner_distribution[p_mask]))
        terms.append(F.cross_entropy(p_logits, protein_target[pi[p_mask]].long()))
    r_mask = mask & rna_design[ri].bool()
    if r_mask.any():
        rna_factor = pair_logits if rna_pair_logits is None else rna_pair_logits
        r_logits = (rna_prior_logits[ri[r_mask]].detach()
                    + torch.einsum("eab,ea->eb", rna_factor[r_mask],
                                   protein_partner_distribution[r_mask]))
        terms.append(F.cross_entropy(r_logits, rna_target[ri[r_mask]].long()))
    if not terms:
        return pair_logits.sum() * 0.0
    return torch.stack(terms).mean()


def contact_classification_loss(contact_logits: torch.Tensor,
                                contact_mask: torch.Tensor) -> torch.Tensor:
    """Balanced binary contact loss over positive and candidate negative edges."""
    target = contact_mask.to(contact_logits.dtype)
    if contact_logits.shape != target.shape:
        raise ValueError("contact logit/label shape mismatch")
    if not target.numel():
        return contact_logits.sum() * 0.0
    positives = target.sum()
    negatives = target.numel() - positives
    pos_weight = (negatives / positives.clamp_min(1.0)).clamp(1.0, 20.0)
    return F.binary_cross_entropy_with_logits(contact_logits, target,
                                              pos_weight=pos_weight)

