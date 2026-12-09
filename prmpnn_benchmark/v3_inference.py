"""Interface-first generation orchestration for PRMPNN-v3."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Callable, Any

import torch

from .v3 import InterfaceCandidate, beam_search_interface
from .tasks import make_paired_hierarchical_decode_ranks


def _interleaved_queue(protein_sites: list[int], rna_sites: list[int]) -> list[tuple[str, int]]:
    queue: list[tuple[str, int]] = []
    for offset in range(max(len(protein_sites), len(rna_sites))):
        if offset < len(rna_sites):
            queue.append(("r", rna_sites[offset]))
        if offset < len(protein_sites):
            queue.append(("p", protein_sites[offset]))
    return queue


def _ranks_from_queue(n_protein: int, n_rna: int,
                      queue: list[tuple[str, int]], device: torch.device
                      ) -> tuple[torch.Tensor, torch.Tensor]:
    protein_rank = torch.full((n_protein,), -1, dtype=torch.long, device=device)
    rna_rank = torch.full((n_rna,), -1, dtype=torch.long, device=device)
    for rank, (side, site) in enumerate(queue):
        (protein_rank if side == "p" else rna_rank)[site] = rank
    return protein_rank, rna_rank


def _call_step(step, p, r, pf, rf, pr, rr):
    # Preserve compatibility with simple four-argument controls while the
    # formal evaluator receives the synchronized global ranks explicitly.
    if len(inspect.signature(step).parameters) >= 6:
        return step(p, r, pf, rf, pr, rr)
    return step(p, r, pf, rf)


@dataclass(frozen=True)
class HierarchicalGeneration:
    protein_sequence: torch.Tensor
    rna_sequence: torch.Tensor
    interface_candidates: list[InterfaceCandidate]
    trace: list[dict[str, Any]]


@torch.no_grad()
def refine_prior_sequences_bilaterally(
        step: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                        torch.Tensor, torch.Tensor], dict[str, torch.Tensor]],
        protein_initial: torch.Tensor, rna_initial: torch.Tensor,
        protein_design: torch.Tensor, rna_design: torch.Tensor,
        protein_shell: torch.Tensor, rna_shell: torch.Tensor,
        protein_rank: torch.Tensor, rna_rank: torch.Tensor,
        *, sweeps: int = 1,
        side_order: tuple[str, str] = ("protein", "rna"),
        max_shell: int = 1) -> HierarchicalGeneration:
    """Conditionally repair a complete prior-generated complex sequence.

    Joint generation is first completed by the frozen single-side priors.  A
    repair sweep then hides exactly one target residue while treating the
    complete opposite polymer as fixed observed context.  This matches the
    known-partner directional training contract and prevents two uncertain
    residual streams from amplifying one another during initial generation.
    No native design token is consumed: ``protein_initial`` and
    ``rna_initial`` are generated sequences.
    """
    if sweeps < 1 or max_shell < 0:
        raise ValueError("refinement sweeps must be positive and max_shell non-negative")
    if set(side_order) != {"protein", "rna"}:
        raise ValueError("side_order must contain protein and rna exactly once")
    p = protein_initial.clone()
    r = rna_initial.clone()
    pd, rd = protein_design.bool(), rna_design.bool()
    p_fixed = torch.ones_like(pd)
    r_fixed = torch.ones_like(rd)
    trace: list[dict[str, Any]] = []
    for sweep in range(sweeps):
        # Jacobi-style refinement: every proposal in a sweep is conditioned on
        # the same complete sequence snapshot, then all accepted argmax tokens
        # are committed together. In-place Gauss-Seidel updates made RNA see an
        # already adapted Protein (or vice versa), although training always saw
        # the frozen-prior pair, creating order bias and residual cascades.
        p_snapshot, r_snapshot = p.clone(), r.clone()
        proposals: list[tuple[str, int, int, dict[str, Any]]] = []
        order = side_order if sweep % 2 == 0 else tuple(reversed(side_order))
        for side in order:
            design = pd if side == "protein" else rd
            shell = protein_shell if side == "protein" else rna_shell
            rank = protein_rank if side == "protein" else rna_rank
            positions = torch.where(design & (shell <= max_shell))[0].tolist()
            positions.sort(key=lambda index: (int(shell[index]), int(rank[index]), index))
            for position in positions:
                p_query_fixed = p_fixed.clone()
                r_query_fixed = r_fixed.clone()
                (p_query_fixed if side == "protein" else r_query_fixed)[position] = False
                output = _call_step(
                    step, p_snapshot, r_snapshot, p_query_fixed, r_query_fixed,
                    protein_rank, rna_rank)
                logits = output[f"{side}_logits"][position]
                token = int(logits.argmax())
                record: dict[str, Any] = {
                    "prior_token": int((p_snapshot if side == "protein" else
                                        r_snapshot)[position]),
                }
                candidate_logits = output.get(f"{side}_candidate_logits")
                prior_logits = output.get(f"{side}_refinement_prior_logits")
                gate_logits = output.get(f"{side}_repair_gate_logits")
                effective_gate = output.get(f"{side}_effective_repair_gate")
                evidence = output.get(f"{side}_evidence_mask")
                if candidate_logits is not None:
                    record["candidate_logits"] = (
                        candidate_logits[position].detach().cpu().tolist())
                    record["candidate_argmax"] = int(
                        candidate_logits[position].argmax())
                if prior_logits is not None:
                    record["prior_logits"] = (
                        prior_logits[position].detach().cpu().tolist())
                    record["prior_argmax"] = int(prior_logits[position].argmax())
                if gate_logits is not None:
                    record["gate_logit"] = float(gate_logits[position].detach().cpu())
                    record["risk_probability"] = float(
                        gate_logits[position].detach().sigmoid().cpu())
                if effective_gate is not None:
                    record["effective_gate"] = float(
                        effective_gate[position].detach().cpu())
                if evidence is not None:
                    record["evidence"] = bool(evidence[position].detach().cpu())
                proposals.append((side, int(position), token, record))
        for side, position, token, trace_record in proposals:
            (p if side == "protein" else r)[position] = token
            trace.append({"stage": f"prior_refine_{sweep + 1}",
                          **trace_record, "side": side, "position": position,
                          "token": token, "update_mode": "simultaneous"})
    return HierarchicalGeneration(p, r, [], trace)


@torch.no_grad()
def beam_search_interface_causal(
        step: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], dict[str, torch.Tensor]],
        protein_initial: torch.Tensor, rna_initial: torch.Tensor,
        protein_sites: torch.Tensor, rna_sites: torch.Tensor,
        protein_fixed: torch.Tensor, rna_fixed: torch.Tensor,
        *, beam_size: int = 8, candidates_per_site: int = 4,
        pair_weight: float = 1.0,
        pair_edge_scores: torch.Tensor | None = None,
        protein_rank: torch.Tensor | None = None,
        rna_rank: torch.Tensor | None = None) -> list[InterfaceCandidate]:
    """Beam-search the interface while rescoring each partial sequence causally.

    The former interface search scored every candidate from one initial model
    call.  That made a candidate's later partner token invisible to the
    logits/partner prior used at the next interface position.  This routine
    keeps the same site order, beam width and candidate count, but calls the
    declared ``step`` function for each surviving partial beam before expanding
    the next site.  The direct-prior control uses the same routine, so this is
    a decoder repair rather than a model-specific advantage.
    """
    if beam_size < 1 or candidates_per_site < 1:
        raise ValueError("beam_size and candidates_per_site must be positive")
    p_sites = [int(x) for x in torch.where(protein_sites.bool())[0]]
    r_sites = [int(x) for x in torch.where(rna_sites.bool())[0]]
    queue = _interleaved_queue(p_sites, r_sites)
    probe = None
    if protein_rank is None or rna_rank is None:
        provisional_p, provisional_r = _ranks_from_queue(
            len(protein_initial), len(rna_initial), queue, protein_initial.device)
        probe = _call_step(step, protein_initial, rna_initial, protein_fixed.bool(),
                           rna_fixed.bool(), provisional_p, provisional_r)
        edges = probe.get("pair_edge_index", torch.empty(2, 0, dtype=torch.long))
        protein_rank, rna_rank = make_paired_hierarchical_decode_ranks(
            protein_sites, rna_sites, torch.zeros_like(protein_sites, dtype=torch.long),
            torch.zeros_like(rna_sites, dtype=torch.long), edges.cpu(), seed=0,
            pair_edge_scores=pair_edge_scores.cpu() if pair_edge_scores is not None else None)
        protein_rank = protein_rank.to(protein_initial.device)
        rna_rank = rna_rank.to(rna_initial.device)
    p0 = protein_initial.clone()
    r0 = rna_initial.clone()
    pf0 = protein_fixed.bool().clone()
    rf0 = rna_fixed.bool().clone()
    edge_index = None
    beams = [(0.0, p0, r0, pf0, rf0)]
    groups: list[list[tuple[str, int]]] = []
    for rank in sorted(set(protein_rank[protein_sites].tolist() +
                           rna_rank[rna_sites].tolist())):
        group = [("p", int(i)) for i in torch.where(protein_sites & (protein_rank == rank))[0]]
        group += [("r", int(i)) for i in torch.where(rna_sites & (rna_rank == rank))[0]]
        if sum(side == "p" for side, _ in group) > 1 or sum(
                side == "r" for side, _ in group) > 1:
            raise ValueError("decode rank contains multiple sites from one polymer")
        groups.append(group)

    for group in groups:
        expanded: list[tuple[float, torch.Tensor, torch.Tensor,
                              torch.Tensor, torch.Tensor]] = []
        for old_score, p_tokens, r_tokens, p_fixed, r_fixed in beams:
            output = _call_step(step, p_tokens, r_tokens, p_fixed, r_fixed,
                                protein_rank, rna_rank)
            if len(group) == 2:
                (_, pi), (_, ri) = sorted(group, key=lambda x: x[0])
                p_logp = torch.log_softmax(output["protein_logits"][pi], -1)
                r_logp = torch.log_softmax(output["rna_logits"][ri], -1)
                scores = p_logp[:, None] + r_logp[None, :]
                p_factors = output.get("j_protein_deployed", output.get(
                    "j_protein_raw", output.get("j_aggregate", output.get("j_raw"))))
                r_factors = output.get("j_rna_deployed", output.get(
                    "j_rna_raw", output.get("j_aggregate", output.get("j_raw"))))
                edges = output.get("pair_edge_index")
                if (p_factors is not None and r_factors is not None
                        and edges is not None and pair_weight):
                    hits = torch.where((edges[0] == pi) & (edges[1] == ri))[0]
                    if len(hits):
                        edge = int(hits[0])
                        p_factor = p_factors[edge]
                        r_factor = r_factors[edge]
                        p_dist = output.get("protein_partner_distribution")
                        r_dist = output.get("rna_partner_distribution")
                        directional = ("j_protein_raw" in output
                                       and "j_rna_raw" in output)
                        correction = p_factor + r_factor if directional else p_factor
                        if p_dist is not None and r_dist is not None:
                            p_correction = (p_factor
                                - (p_factor * r_dist[edge][None]).sum(-1)[:, None])
                            if directional:
                                correction = (p_correction + (r_factor
                                    - (r_factor * p_dist[edge][:, None]).sum(0)[None, :]))
                            else:
                                correction = p_correction
                        scores = scores + pair_weight * correction
                count = min(scores.numel(), max(beam_size, candidates_per_site ** 2))
                values, flat_tokens = torch.topk(scores.flatten(), count)
                for value, flat in zip(values.tolist(), flat_tokens.tolist()):
                    pt, rt = divmod(int(flat), scores.shape[1])
                    pn, rn = p_tokens.clone(), r_tokens.clone()
                    pfn, rfn = p_fixed.clone(), r_fixed.clone()
                    pn[pi] = pt; rn[ri] = rt; pfn[pi] = True; rfn[ri] = True
                    expanded.append((old_score + float(value), pn, rn, pfn, rfn))
                continue
            side, site = group[0]
            logits = output[f"{'protein' if side == 'p' else 'rna'}_logits"][site]
            candidate_scores = torch.log_softmax(logits, -1)
            # Sequence logits already contain E_q[J].  Once the partner token
            # is fixed, replace that expectation with the realized factor
            # instead of adding J a second time.
            factors = output.get(
                "j_protein_deployed" if side == "p" else "j_rna_deployed",
                output.get("j_protein_raw" if side == "p" else "j_rna_raw",
                           output.get("j_aggregate", output.get("j_raw"))))
            edges = output.get("pair_edge_index")
            if factors is not None and edges is not None and edges.numel() and pair_weight:
                p_dist = output.get("protein_partner_distribution")
                r_dist = output.get("rna_partner_distribution")
                for edge, (pi, ri) in enumerate(edges.T.tolist()):
                    if side == "p" and pi == site and r_fixed[ri]:
                        expected = ((factors[edge] * r_dist[edge][None]).sum(-1)
                                    if r_dist is not None else 0.0)
                        candidate_scores = candidate_scores + pair_weight * (
                            factors[edge, :, int(r_tokens[ri])] - expected)
                    elif side == "r" and ri == site and p_fixed[pi]:
                        expected = ((factors[edge] * p_dist[edge][:, None]).sum(0)
                                    if p_dist is not None else 0.0)
                        candidate_scores = candidate_scores + pair_weight * (
                            factors[edge, int(p_tokens[pi]), :] - expected)
            # The interface factor must be able to rescue a candidate omitted
            # by the single-side top-k.  Vocabularies are only 20 and 4, so
            # score every candidate whenever pair factors are available.
            candidate_count = (int(logits.shape[-1])
                               if factors is not None and factors.numel() and pair_weight
                               else min(candidates_per_site, int(logits.shape[-1])))
            values, tokens = torch.topk(
                candidate_scores,
                candidate_count)
            if edge_index is None:
                edge_index = output.get("pair_edge_index")
            for unary, token_value in zip(values.tolist(), tokens.tolist()):
                pn, rn = p_tokens.clone(), r_tokens.clone()
                pfn, rfn = p_fixed.clone(), r_fixed.clone()
                token = int(token_value)
                if side == "p":
                    pn[site] = token; pfn[site] = True
                else:
                    rn[site] = token; rfn[site] = True
                expanded.append((old_score + float(unary), pn, rn, pfn, rfn))
        beams = sorted(expanded, key=lambda item: item[0], reverse=True)[:beam_size]
    # Keep an additive log-score.  Shell completion also accumulates token
    # log-scores, so averaging only the interface stage would silently
    # down-weight interface quality during full-sequence reranking.
    return [InterfaceCandidate(p, r, score)
            for score, p, r, _, _ in beams]


def _choose(logits: torch.Tensor, temperature: float,
            generator: torch.Generator) -> int:
    if temperature == 0:
        return int(logits.argmax())
    return int(torch.multinomial(torch.softmax(logits / temperature, -1), 1,
                                 generator=generator))


@torch.no_grad()
def generate_interface_first(
        step: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], dict[str, torch.Tensor]],
        protein_initial: torch.Tensor, rna_initial: torch.Tensor,
        protein_design: torch.Tensor, rna_design: torch.Tensor,
        protein_shell: torch.Tensor, rna_shell: torch.Tensor,
        *, beam_size: int = 8, candidates_per_site: int = 4,
        pair_weight: float = 1.0, temperature: float = 0.0,
        seed: int = 0, completion_candidates: int = 4,
        pair_edge_scores: torch.Tensor | None = None,
        refinement_sweeps: int = 0) -> HierarchicalGeneration:
    """Generate interface jointly, freeze it, then complete shells outward.

    ``step`` must recompute both frozen priors and PRMPNN-v3 using only tokens
    marked fixed.  This callback boundary makes sequence visibility explicit
    and keeps native future tokens outside the generation implementation.
    """
    if temperature < 0 or refinement_sweeps < 0:
        raise ValueError("temperature must be non-negative")
    p = protein_initial.clone(); r = rna_initial.clone()
    pd, rd = protein_design.bool(), rna_design.bool()
    p_fixed, r_fixed = ~pd, ~rd
    p[pd] = 0; r[rd] = 0
    p_interface = pd & (protein_shell == 0)
    r_interface = rd & (rna_shell == 0)
    full_queue: list[tuple[str, int]] = []
    max_shell = int(max(protein_shell[pd].max() if pd.any() else 0,
                        rna_shell[rd].max() if rd.any() else 0))
    for shell in range(max_shell + 1):
        full_queue.extend(_interleaved_queue(
            [int(i) for i in torch.where(pd & (protein_shell == shell))[0]],
            [int(i) for i in torch.where(rd & (rna_shell == shell))[0]]))
    provisional_p, provisional_r = _ranks_from_queue(len(p), len(r), full_queue, p.device)
    probe = _call_step(step, p, r, p_fixed, r_fixed, provisional_p, provisional_r)
    protein_rank, rna_rank = make_paired_hierarchical_decode_ranks(
        pd.cpu(), rd.cpu(), protein_shell.cpu(), rna_shell.cpu(),
        probe.get("pair_edge_index", torch.empty(2, 0, dtype=torch.long)).cpu(), seed,
        pair_edge_scores=pair_edge_scores.cpu() if pair_edge_scores is not None else None)
    protein_rank = protein_rank.to(p.device); rna_rank = rna_rank.to(r.device)
    candidates = beam_search_interface_causal(
        step, p, r, p_interface, r_interface, p_fixed, r_fixed,
        beam_size=beam_size, candidates_per_site=candidates_per_site,
        pair_weight=pair_weight, pair_edge_scores=pair_edge_scores,
        protein_rank=protein_rank, rna_rank=rna_rank)
    if not candidates:
        raise ValueError("interface-first generation requires a non-empty interface block")
    if completion_candidates < 1:
        raise ValueError("completion_candidates must be positive")
    completions = []
    for candidate_index, candidate in enumerate(candidates[:completion_candidates]):
        pc, rc = p.clone(), r.clone()
        pfc, rfc = p_fixed.clone(), r_fixed.clone()
        pc[p_interface] = candidate.protein_tokens[p_interface]
        rc[r_interface] = candidate.rna_tokens[r_interface]
        pfc |= p_interface; rfc |= r_interface
        trace: list[dict[str, Any]] = [{
            "stage": "interface", "candidate_index": candidate_index,
            "candidate_score": candidate.score,
            "protein_count": int(p_interface.sum()),
            "rna_count": int(r_interface.sum())}]
        total_score = float(candidate.score)
        generator = torch.Generator(device=p.device).manual_seed(seed + candidate_index)
        for shell in range(1, max_shell + 1):
            ranks = sorted(set(protein_rank[pd & (protein_shell == shell)].tolist() +
                               rna_rank[rd & (rna_shell == shell)].tolist()))
            for rank in ranks:
                p_positions = torch.where(pd & (protein_shell == shell) &
                                          (protein_rank == rank))[0].tolist()
                r_positions = torch.where(rd & (rna_shell == shell) &
                                          (rna_rank == rank))[0].tolist()
                if len(p_positions) > 1 or len(r_positions) > 1:
                    raise ValueError("decode rank contains multiple sites from one polymer")
                output = _call_step(step, pc, rc, pfc, rfc,
                                    protein_rank, rna_rank)
                if p_positions and r_positions:
                    pi, ri = int(p_positions[0]), int(r_positions[0])
                    scores = (torch.log_softmax(output["protein_logits"][pi], -1)[:, None]
                              + torch.log_softmax(output["rna_logits"][ri], -1)[None, :])
                    p_factors = output.get("j_protein_deployed", output.get(
                        "j_protein_raw", output.get("j_aggregate", output.get("j_raw"))))
                    r_factors = output.get("j_rna_deployed", output.get(
                        "j_rna_raw", output.get("j_aggregate", output.get("j_raw"))))
                    edges = output.get("pair_edge_index")
                    if (p_factors is not None and r_factors is not None
                            and edges is not None and pair_weight):
                        hits = torch.where((edges[0] == pi) & (edges[1] == ri))[0]
                        if len(hits):
                            edge = int(hits[0])
                            p_factor = p_factors[edge]
                            r_factor = r_factors[edge]
                            p_dist = output.get("protein_partner_distribution")
                            r_dist = output.get("rna_partner_distribution")
                            directional = ("j_protein_raw" in output
                                           and "j_rna_raw" in output)
                            correction = p_factor + r_factor if directional else p_factor
                            if p_dist is not None and r_dist is not None:
                                p_correction = (p_factor
                                    - (p_factor * r_dist[edge][None]).sum(-1)[:, None])
                                if directional:
                                    correction = (p_correction + (r_factor
                                        - (r_factor * p_dist[edge][:, None]).sum(0)[None, :]))
                                else:
                                    correction = p_correction
                            scores = scores + pair_weight * correction
                    flat = (_choose(scores.flatten(), temperature, generator))
                    pt, rt = divmod(flat, scores.shape[1])
                    total_score += float(torch.log_softmax(scores.flatten(), -1)[flat])
                    pc[pi] = pt; rc[ri] = rt; pfc[pi] = True; rfc[ri] = True
                    trace.append({"stage": f"shell_{shell}", "side": "joint",
                                  "protein_position": pi, "rna_position": ri,
                                  "protein_token": pt, "rna_token": rt})
                    continue
                side = "protein" if p_positions else "rna"
                position = int((p_positions or r_positions)[0])
                logits = output[f"{side}_logits"][position]
                token = _choose(logits, temperature, generator)
                total_score += float(torch.log_softmax(logits, -1)[token])
                if side == "protein":
                    pc[position] = token; pfc[position] = True
                else:
                    rc[position] = token; rfc[position] = True
                trace.append({"stage": f"shell_{shell}", "side": side,
                              "position": position, "token": token,
                              "log_probs": torch.log_softmax(logits, -1).cpu().tolist()})
        completions.append((total_score, pc, rc, trace))
    total_score, p, r, trace = max(completions, key=lambda item: item[0])
    # Iterative conditional refinement implements the requested cyclic
    # protein↔RNA correction rather than merely alternating once. Each site is
    # hidden while all other generated sites remain visible; sweep direction
    # flips to avoid a permanent order advantage.
    if refinement_sweeps:
        refinement_generator = torch.Generator(device=p.device).manual_seed(seed ^ 0x51F15E)
        pfc = ~pd; rfc = ~rd; pfc[pd] = True; rfc[rd] = True
        for sweep in range(refinement_sweeps):
            # Revisit the interface and first propagation shell. Re-decoding
            # every distal residue would turn a small corrective module into
            # an unnecessarily expensive full-sequence Gibbs sampler.
            p_order = torch.where(pd & (protein_shell <= 1))[0].tolist()
            r_order = torch.where(rd & (rna_shell <= 1))[0].tolist()
            if sweep % 2:
                p_order.reverse(); r_order.reverse()
            blocks = (("protein", p_order), ("rna", r_order)) if sweep % 2 == 0 else (
                ("rna", r_order), ("protein", p_order))
            for side, positions in blocks:
                for position in positions:
                    fixed = pfc if side == "protein" else rfc
                    fixed[position] = False
                    output = _call_step(step, p, r, pfc, rfc, protein_rank, rna_rank)
                    logits = output[f"{side}_logits"][position]
                    token = _choose(logits, temperature, refinement_generator)
                    (p if side == "protein" else r)[position] = token
                    fixed[position] = True
                    trace.append({"stage": f"refinement_{sweep + 1}", "side": side,
                                  "position": int(position), "token": token})
    trace[0]["completed_sequence_score"] = total_score
    trace[0]["n_interface_candidates_completed"] = len(completions)
    return HierarchicalGeneration(p, r, candidates, trace)

