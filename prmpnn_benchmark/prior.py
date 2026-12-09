from __future__ import annotations

from dataclasses import dataclass
import hashlib

import torch
import torch.nn.functional as F


def _gather_nodes(nodes: torch.Tensor, neighbor_idx: torch.Tensor) -> torch.Tensor:
    batch, _, channels = nodes.shape
    flat = neighbor_idx.reshape(batch, -1)
    flat = flat.unsqueeze(-1).expand(-1, -1, channels)
    return torch.gather(nodes, 1, flat).reshape(*neighbor_idx.shape, channels)


def _cat_neighbors_nodes(nodes: torch.Tensor, neighbors: torch.Tensor,
                         neighbor_idx: torch.Tensor) -> torch.Tensor:
    return torch.cat([neighbors, _gather_nodes(nodes, neighbor_idx)], dim=-1)


def ranks_from_order(order: torch.Tensor) -> torch.Tensor:
    if order.ndim != 1 or len(torch.unique(order)) != len(order):
        raise ValueError("order must be a one-dimensional permutation")
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(len(order), device=order.device)
    return ranks


@dataclass(frozen=True)
class PriorOutput:
    h_struct: torch.Tensor
    h_decode: torch.Tensor
    logits: torch.Tensor
    log_probs: torch.Tensor
    valid_mask: torch.Tensor
    visible_mask: torch.Tensor


@dataclass
class PriorRolloutState:
    """Exact causal decoder cache for one generated prefix.

    ``stack`` contains decoder-layer states only for fixed or already
    committed positions.  Uncommitted design positions remain zero in every
    layer, so a future native token can never enter a current proposal.  The
    cache is deliberately mutable and is owned by one rollout invocation.
    """

    context: object
    target_tokens: torch.Tensor
    visible_mask: torch.Tensor
    decode_rank: torch.Tensor
    design_mask: torch.Tensor
    processed: torch.Tensor
    tokens: torch.Tensor
    hs: torch.Tensor
    stack: list[torch.Tensor]
    h_decode: torch.Tensor
    logits: torch.Tensor
    log_probs: torch.Tensor
    h_base: torch.Tensor | None = None
    h_exv: torch.Tensor | None = None

    def output(self) -> PriorOutput:
        h_struct = self.context.h[0] if self.h_base is None else self.h_base[0]
        return PriorOutput(
            h_struct.detach(), self.h_decode.detach(),
            self.logits.detach(), self.log_probs.detach(),
            self.context.mask[0].bool().detach(), self.visible_mask.detach())


class FrozenMPNNWrapper:
    """Causal wrapper for the archived ProteinMPNN/RNA-only MPNN experts."""
    def __init__(self, prior) -> None:
        self.prior = prior
        self._static_cache: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
        if any(parameter.requires_grad for parameter in prior.model.parameters()):
            raise ValueError("prior parameters must be frozen")
        # Frozen parameters do not disable dropout or other train/eval
        # behavior.  A stochastic prior made nominally identical step-zero
        # validation panels vary with the training seed.
        self.prior.model.eval()

    @property
    def alphabet_size(self) -> int:
        return int(self.prior.alphabet_size)

    def encode(self, backbone, structure_id: str):
        with torch.no_grad():
            return self.prior.encode(backbone, structure_id)

    def _static_decoder_inputs(self, context) -> dict[str, torch.Tensor]:
        """Cache decoder inputs that are invariant across a causal rollout.

        Stored directly on ``context`` so garbage collection can never reuse
        ``id(context)`` across distinct complexes or leak unbounded memory.
        """
        cached = getattr(context, "_static_decoder_cache", None)
        if cached is None or cached.get("device") != str(context.device):
            h = context.h
            h_ex = _cat_neighbors_nodes(torch.zeros_like(h), context.e, context.idx)
            cached = {
                "h_exv": _cat_neighbors_nodes(h, h_ex, context.idx),
                "idx": context.idx,
                "mask": context.mask,
                "device": str(context.device),
            }
            try:
                setattr(context, "_static_decoder_cache", cached)
            except AttributeError:
                pass
        return cached

    @torch.inference_mode()
    def _forward_teacher_forced_with_stack(
            self, context, target_tokens: torch.Tensor,
            visible_mask: torch.Tensor, decode_rank: torch.Tensor,
            design_mask: torch.Tensor | None = None,
            use_rank_causal: bool = True,
            delta_h_struct: torch.Tensor | None = None) -> tuple[PriorOutput, list[torch.Tensor]]:
        """Teacher-forced decoder plus internal layer states.

        This is kept separate from the public output API because the layer
        stack is an implementation detail of the exact-prefix cache.  It is
        the same computation as ``forward_teacher_forced``; parity tests below
        ensure the two paths cannot silently diverge.
        """
        target = target_tokens.to(context.device, dtype=torch.long)
        visible = visible_mask.to(context.device, dtype=torch.bool)
        ranks = decode_rank.to(context.device, dtype=torch.long)
        if target.shape != (context.n,) or visible.shape != target.shape or ranks.shape != target.shape:
            raise ValueError("token/mask/rank shape mismatch")
        if (target < 0).any() or (target >= self.alphabet_size).any():
            raise ValueError("target token outside canonical vocabulary")
        design = (~visible if design_mask is None else
                  design_mask.to(context.device, dtype=torch.bool))
        if design.shape != target.shape:
            raise ValueError("design mask shape mismatch")
        if design.any():
            design_ranks = ranks[design]
            if (design_ranks < 0).any() or len(torch.unique(design_ranks)) != len(design_ranks):
                raise ValueError("design ranks must be unique non-negative values")
        static = self._static_decoder_inputs(context)
        e, idx, mask = context.e, static["idx"], static["mask"]
        if delta_h_struct is None:
            h0 = context.h
            h_exv = static["h_exv"]
        else:
            if delta_h_struct.shape != context.h[0].shape:
                raise ValueError("delta_h_struct shape mismatch")
            h0 = context.h + delta_h_struct.to(context.h)[None]
            h_ex = _cat_neighbors_nodes(torch.zeros_like(h0), e, idx)
            h_exv = _cat_neighbors_nodes(h0, h_ex, idx)
        h = h0.clone()
        embeddings = self.prior.model.W_s(self.prior.token_ids[target])[None]
        h_es = _cat_neighbors_nodes(embeddings, e, idx)
        neighbor_fixed = _gather_nodes(visible[None, :, None].to(h.dtype), idx).squeeze(-1).bool()
        neighbor_rank = _gather_nodes(ranks[None, :, None].to(h.dtype), idx).squeeze(-1).long()
        target_rank = ranks[None, :, None]
        rank_visible = ((neighbor_rank >= 0) & (neighbor_rank < target_rank)
                        if use_rank_causal else torch.zeros_like(neighbor_fixed))
        causal = neighbor_fixed | rank_visible
        backward = mask[:, :, None, None] * causal[..., None].to(mask.dtype)
        forward = mask[:, :, None, None] * (1.0 - causal[..., None].to(mask.dtype))
        stack = [h] + [torch.zeros_like(h) for _ in self.prior.model.decoder_layers]
        for level, layer in enumerate(self.prior.model.decoder_layers):
            h = layer(h, backward * _cat_neighbors_nodes(h, h_es, idx) + forward * h_exv, mask)
            stack[level + 1] = h
        logits = self.prior.model.W_out(h).index_select(-1, self.prior.token_ids).float()[0]
        log_probs = F.log_softmax(logits, -1)
        output = PriorOutput(h0[0].detach(), h[0].detach(), logits.detach(),
                             log_probs.detach(), context.mask[0].bool().detach(),
                             visible.detach())
        return output, [item.detach() for item in stack]

    @torch.inference_mode()
    def start_rollout(self, context, target_tokens: torch.Tensor,
                      visible_mask: torch.Tensor, decode_rank: torch.Tensor,
                      design_mask: torch.Tensor | None = None,
                      delta_h_struct: torch.Tensor | None = None) -> PriorRolloutState:
        """Create an exact cache for a generated prefix.

        All initially visible positions are decoded once together, matching
        the wrapper's fixed-context contract.  Generated positions are then
        advanced rank-by-rank with the same decoder equations, without ever
        materializing a native future token in a causal message.
        """
        target = target_tokens.to(context.device, dtype=torch.long)
        visible = visible_mask.to(context.device, dtype=torch.bool)
        ranks = decode_rank.to(context.device, dtype=torch.long)
        design = (~visible if design_mask is None else
                  design_mask.to(context.device, dtype=torch.bool))
        if target.shape != (context.n,) or visible.shape != target.shape or ranks.shape != target.shape:
            raise ValueError("token/mask/rank shape mismatch")
        if (design & visible).any():
            raise ValueError("design and fixed visibility masks overlap")
        base_output, base_stack = self._forward_teacher_forced_with_stack(
            context, target, visible, ranks, design_mask=design,
            delta_h_struct=delta_h_struct)
        fixed = visible.clone()
        if delta_h_struct is None:
            h_base = None
            h_exv = None
            stack0 = context.h.clone()
        else:
            h_base = (context.h + delta_h_struct.to(context.h)[None]).detach()
            h_ex = _cat_neighbors_nodes(torch.zeros_like(h_base), context.e, context.idx)
            h_exv = _cat_neighbors_nodes(h_base, h_ex, context.idx).detach()
            stack0 = h_base.clone()
        stack = [stack0]
        for level in range(1, len(base_stack)):
            value = torch.zeros_like(base_stack[level])
            value[:, fixed] = base_stack[level][:, fixed]
            stack.append(value)
        hs = torch.zeros_like(context.h)
        hs[:, fixed] = self.prior.model.W_s(
            self.prior.token_ids[target[fixed]])
        h_decode = torch.zeros_like(base_output.h_decode)
        h_decode[fixed] = base_output.h_decode[fixed]
        logits = base_output.logits.clone()
        log_probs = base_output.log_probs.clone()
        # Hidden design positions receive a harmless placeholder until their
        # rank is advanced.  These entries are never used as visible partner
        # state; structure-only proposals are passed separately by the engine.
        return PriorRolloutState(
            context=context, target_tokens=target.clone(),
            visible_mask=fixed, decode_rank=ranks, design_mask=design,
            processed=fixed.clone(), tokens=target.clone(), hs=hs,
            stack=stack, h_decode=h_decode, logits=logits,
            log_probs=log_probs, h_base=h_base, h_exv=h_exv)

    @torch.inference_mode()
    def advance_rollout(self, state: PriorRolloutState,
                        rank: int) -> PriorOutput:
        """Advance exactly one decode rank and return current prior outputs."""
        context = state.context
        positions = state.design_mask & (state.decode_rank == int(rank))
        if positions.any():
            static = self._static_decoder_inputs(context)
            e, idx, mask = context.e, static["idx"], static["mask"]
            h_exv = static["h_exv"] if state.h_exv is None else state.h_exv

            # The archived decoder treats every already-visible token as a
            # backward message for *every* target, including an earlier
            # generated target and an initially fixed target.  Consequently,
            # committing a token changes the decoder states of the whole
            # processed prefix; refreshing only the newly decoded position is
            # not exact.  Recompute the processed prefix plus the current rank
            # in-place.  Unprocessed positions remain zero in the cache and
            # continue to use the sequence-free ``h_exv`` branch.
            active = state.processed | positions
            neighbor_processed = _gather_nodes(
                state.processed[None, :, None].to(context.h.dtype), idx
            ).squeeze(-1).bool()
            backward = mask[:, :, None, None] * neighbor_processed[..., None].to(mask.dtype)
            forward = mask[:, :, None, None] * (1.0 - neighbor_processed[..., None].to(mask.dtype))
            es = _cat_neighbors_nodes(state.hs, e[:, active], idx[:, active])
            local_h = state.stack[0][:, active]
            for level, layer in enumerate(self.prior.model.decoder_layers):
                message = (backward[:, active] *
                           _cat_neighbors_nodes(state.stack[level], es, idx[:, active]) +
                           forward[:, active] * h_exv[:, active])
                local_h = layer(local_h, message, mask[:, active])
                state.stack[level + 1][:, active] = local_h
            active_h = state.stack[-1][:, active]
            active_logits = self.prior.model.W_out(active_h).index_select(
                -1, self.prior.token_ids).float()[0]
            state.h_decode[active] = active_h[0]
            state.logits[active] = active_logits
            state.log_probs[active] = F.log_softmax(active_logits, -1)
        return state.output()

    def forward_exact_prefixes_differentiable(
            self, context, tokens_batch: torch.Tensor,
            processed_batch: torch.Tensor,
            delta_h_struct: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable batched exact-prefix decoder matching ``advance_rollout``.

        ``processed_batch`` [B, N] marks fixed or already-committed positions at
        each queried prefix state.  Unprocessed entries in ``tokens_batch`` are
        explicitly zeroed before embedding lookup so hidden/future tokens have
        strictly zero value and zero gradient.  Prior weights remain frozen in
        eval mode while gradients flow cleanly into ``delta_h_struct``.
        """
        if any(p.requires_grad for p in self.prior.model.parameters()):
            raise RuntimeError("frozen prior parameters must not require grad")
        self.prior.model.eval()
        if tokens_batch.ndim != 2 or processed_batch.shape != tokens_batch.shape:
            raise ValueError("expected [B, N] tokens_batch and processed_batch")
        batch_size, n = tokens_batch.shape
        if n != context.n:
            raise ValueError("sequence length mismatch with encoded context")
        processed = processed_batch.to(context.device, dtype=torch.bool)
        raw_tokens = tokens_batch.to(context.device, dtype=torch.long)
        safe_tokens = torch.where(processed, raw_tokens, torch.zeros_like(raw_tokens))
        if (safe_tokens < 0).any() or (safe_tokens >= self.alphabet_size).any():
            raise ValueError("prefix token outside canonical vocabulary")
        if delta_h_struct is None:
            h0 = context.h
            h_exv_single = self._static_decoder_inputs(context)["h_exv"]
        else:
            if delta_h_struct.shape != context.h[0].shape:
                raise ValueError("delta_h_struct shape mismatch")
            h0 = context.h + delta_h_struct.to(dtype=context.h.dtype, device=context.device)[None]
            h_ex = _cat_neighbors_nodes(torch.zeros_like(h0), context.e, context.idx)
            h_exv_single = _cat_neighbors_nodes(h0, h_ex, context.idx)
        h = h0.expand(batch_size, -1, -1)
        e = context.e.expand(batch_size, -1, -1, -1)
        idx = context.idx.expand(batch_size, -1, -1)
        mask = context.mask.expand(batch_size, -1)
        h_exv = h_exv_single.expand(batch_size, -1, -1, -1)
        embedded = self.prior.model.W_s(self.prior.token_ids[safe_tokens])
        hs = torch.where(processed.unsqueeze(-1), embedded, torch.zeros_like(h))
        neighbor_processed = _gather_nodes(
            processed.unsqueeze(-1).to(h.dtype), idx
        ).squeeze(-1).bool()
        backward = mask[:, :, None, None] * neighbor_processed.unsqueeze(-1).to(mask.dtype)
        forward = mask[:, :, None, None] * (1.0 - neighbor_processed.unsqueeze(-1).to(mask.dtype))
        es = _cat_neighbors_nodes(hs, e, idx)
        for layer in self.prior.model.decoder_layers:
            # Because backward masks out any neighbor where processed==False,
            # unprocessed neighbors NEVER send their layer>=1 h through the
            # backward branch (they only send h0 via forward * h_exv!).
            h = layer(h, backward * _cat_neighbors_nodes(h, es, idx) + forward * h_exv, mask)
        logits = self.prior.model.W_out(h).index_select(-1, self.prior.token_ids).float()
        return logits, h

    @torch.inference_mode()
    def commit_rollout(self, state: PriorRolloutState,
                       positions: torch.Tensor, tokens: torch.Tensor) -> None:
        """Commit generated tokens after the adapter has made its decision."""
        positions = positions.to(state.context.device, dtype=torch.bool)
        values = tokens.to(state.context.device, dtype=torch.long)
        if positions.shape != (state.context.n,) or values.shape != (state.context.n,):
            raise ValueError("rollout commit shape mismatch")
        if (values[positions] < 0).any() or (values[positions] >= self.alphabet_size).any():
            raise ValueError("rollout token outside canonical vocabulary")
        state.tokens[positions] = values[positions]
        state.hs[:, positions] = self.prior.model.W_s(
            self.prior.token_ids[values[positions]])
        state.processed[positions] = True
        state.visible_mask[positions] = True

    @torch.inference_mode()
    def forward_teacher_forced(self, context, target_tokens: torch.Tensor,
                               visible_mask: torch.Tensor,
                               decode_rank: torch.Tensor,
                               design_mask: torch.Tensor | None = None,
                               use_rank_causal: bool = True) -> PriorOutput:
        target = target_tokens.to(context.device, dtype=torch.long)
        visible = visible_mask.to(context.device, dtype=torch.bool)
        ranks = decode_rank.to(context.device, dtype=torch.long)
        if target.shape != (context.n,) or visible.shape != target.shape or ranks.shape != target.shape:
            raise ValueError("token/mask/rank shape mismatch")
        if (target < 0).any() or (target >= self.alphabet_size).any():
            raise ValueError("target token outside canonical vocabulary")
        # Visibility and design are intentionally separate.  A geometry-only
        # partner may be hidden from the prior state while still being a
        # fixed, non-designed polymer with decode ranks -1.
        design = (~visible if design_mask is None else
                  design_mask.to(context.device, dtype=torch.bool))
        if design.shape != target.shape:
            raise ValueError("design mask shape mismatch")
        if design.any():
            design_ranks = ranks[design]
            if (design_ranks < 0).any() or len(torch.unique(design_ranks)) != len(design_ranks):
                raise ValueError("design ranks must be unique non-negative values")
        h = context.h.clone()
        static = self._static_decoder_inputs(context)
        e, idx, mask = context.e, static["idx"], static["mask"]
        embeddings = self.prior.model.W_s(self.prior.token_ids[target])[None]
        h_es = _cat_neighbors_nodes(embeddings, e, idx)
        h_exv = static["h_exv"]
        neighbor_fixed = _gather_nodes(visible[None, :, None].to(h.dtype), idx).squeeze(-1).bool()
        neighbor_rank = _gather_nodes(ranks[None, :, None].to(h.dtype), idx).squeeze(-1).long()
        target_rank = ranks[None, :, None]
        # In the ordinary teacher-forced path, an earlier decode-rank design
        # token is intentionally visible.  A structure-only proposal is a
        # different contract: every design token must remain hidden, even if
        # its rank is earlier than the target.  Without this switch, the old
        # ``visible_mask=False`` call still admitted native earlier-rank tokens
        # through the causal branch, leaking sequence identity into future
        # partner proposals.
        rank_visible = ((neighbor_rank >= 0) & (neighbor_rank < target_rank)
                        if use_rank_causal else torch.zeros_like(neighbor_fixed))
        causal = neighbor_fixed | rank_visible
        backward = mask[:, :, None, None] * causal[..., None].to(mask.dtype)
        forward = mask[:, :, None, None] * (1.0 - causal[..., None].to(mask.dtype))
        for layer in self.prior.model.decoder_layers:
            h = layer(h, backward * _cat_neighbors_nodes(h, h_es, idx) + forward * h_exv, mask)
        logits = self.prior.model.W_out(h).index_select(-1, self.prior.token_ids).float()[0]
        log_probs = F.log_softmax(logits, -1)
        return PriorOutput(context.h[0].detach(), h[0].detach(), logits.detach(), log_probs.detach(),
                           context.mask[0].bool().detach(), visible.detach())

    @torch.no_grad()
    def sample(self, context, count: int, fixed: torch.Tensor, values: torch.Tensor,
               temperature: float, seed: int) -> torch.Tensor:
        generator = torch.Generator(device=context.device).manual_seed(seed)
        return self.prior.sample(context, count=count, fixed=fixed, values=values,
                                 temperature=temperature, generator=generator)

    @torch.no_grad()
    def sample_via_wrapper(self, context, fixed: torch.Tensor,
                           values: torch.Tensor, temperature: float,
                           seed: int) -> torch.Tensor:
        """Reference-free AR sampler implemented only through this wrapper.

        It is intentionally slow and is used for parity audits, not training.
        Each next-token proposal is produced by the wrapper's causal forward
        path from the currently committed prefix, making a wrapper/reference
        sequence comparison meaningful instead of comparing a method to
        itself.
        """
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        fixed = fixed.to(context.device).bool()
        values = values.to(context.device).long()
        if fixed.shape != (context.n,) or values.shape != (context.n,):
            raise ValueError("fixed/value shape mismatch")
        result = torch.where(fixed, values,
                            torch.zeros_like(values)).clone().unsqueeze(0)
        # This is the archived expert's incremental decoder written through
        # the wrapper's immutable context.  Keeping it here makes parity a
        # real comparison against the public prior.sample path rather than a
        # call back into that same method.
        order_rank = torch.argsort(context.order, dim=-1)
        neighbor_rank = _gather_nodes(
            order_rank.unsqueeze(-1), context.idx).squeeze(-1)
        backward = (neighbor_rank < order_rank.unsqueeze(-1)).unsqueeze(-1).float()
        forward = 1.0 - backward
        h = context.h.clone()
        e, idx, mask = context.e, context.idx, context.mask
        hs = torch.zeros_like(h)
        stack = [h] + [torch.zeros_like(h) for _ in self.prior.model.decoder_layers]
        exv = _cat_neighbors_nodes(
            h, _cat_neighbors_nodes(torch.zeros_like(hs), e, idx), idx) * forward
        generator = torch.Generator(device=context.device).manual_seed(seed)
        for position in context.order[0].tolist():
            it = idx[:, position:position + 1]
            es = _cat_neighbors_nodes(hs, e[:, position:position + 1], it)
            for level, layer in enumerate(self.prior.model.decoder_layers):
                message = (backward[:, position:position + 1]
                           * _cat_neighbors_nodes(stack[level], es, it)
                           + exv[:, position:position + 1])
                stack[level + 1][:, position:position + 1] = layer(
                    stack[level][:, position:position + 1],
                    message, mask[:, position:position + 1])
            logits = self.prior.model.W_out(
                stack[-1][:, position]).index_select(-1, self.prior.token_ids).float()
            logits = logits / temperature
            chosen = (values[position].expand(1) if fixed[position] else
                      torch.multinomial(torch.softmax(logits, -1), 1,
                                        generator=generator).squeeze(-1))
            result[:, position] = chosen
            hs[:, position] = self.prior.model.W_s(
                self.prior.token_ids[chosen])
        return result

    @torch.no_grad()
    def score_sequence(self, context, sequence: torch.Tensor, visible_mask: torch.Tensor,
                       decode_rank: torch.Tensor, design_mask: torch.Tensor) -> torch.Tensor:
        output = self.forward_teacher_forced(
            context, sequence, visible_mask, decode_rank, design_mask=design_mask)
        design = design_mask.to(context.device).bool()
        return output.log_probs[design].gather(-1, sequence.to(context.device)[design, None]).sum()

    def parameter_sha256(self) -> str:
        digest = hashlib.sha256()
        for name, tensor in sorted(self.prior.model.state_dict().items()):
            digest.update(name.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

