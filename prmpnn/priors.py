from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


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
    changed: torch.Tensor | None = None

    def output(self) -> PriorOutput:
        h_struct = self.context.h[0] if self.h_base is None else self.h_base[0]
        return PriorOutput(
            h_struct.detach(), self.h_decode.detach(),
            self.logits.detach(), self.log_probs.detach(),
            self.context.mask[0].bool().detach(), self.visible_mask.detach())


class FrozenMPNNWrapper:
    """Causal wrapper for the frozen ProteinMPNN and RNA-MPNN models."""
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
            log_probs=log_probs, h_base=h_base, h_exv=h_exv, changed=torch.zeros_like(fixed))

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

            # A committed token changes first-layer messages only at its
            # reverse neighbors. Recompute that dependency cone exactly at
            # each layer, together with the newly queried position.
            active = state.processed | positions
            neighbor_processed = state.processed[idx[0]]
            changed_edges = state.changed[idx[0]].any(-1)
            update = positions.clone()
            for level, layer in enumerate(self.prior.model.decoder_layers):
                affected_neighbors = (update[idx[0]] & neighbor_processed).any(-1)
                update = active & (update | changed_edges | affected_neighbors)
                local_idx = idx[:, update]
                seen = neighbor_processed[update][None, ..., None]
                local_mask = mask[:, update]
                es = _cat_neighbors_nodes(state.hs, e[:, update], local_idx)
                causal = _cat_neighbors_nodes(state.stack[level], es, local_idx)
                message = torch.where(seen, causal, h_exv[:, update]) * local_mask[:, :, None, None]
                local_h = layer(state.stack[level][:, update], message, local_mask)
                state.stack[level + 1][:, update] = local_h
            active_h = state.stack[-1][:, update]
            active_logits = self.prior.model.W_out(active_h).index_select(
                -1, self.prior.token_ids).float()[0]
            state.h_decode[update] = active_h[0]
            state.logits[update] = active_logits
            state.log_probs[update] = F.log_softmax(active_logits, -1)
            state.changed.zero_()
        return state.output()

    @torch.inference_mode()
    def advance_site(self,state,index):
        """Advance one known site and return its exact prior logits."""
        context = state.context
        neighbors = context.idx[0]
        h_exv = self._static_decoder_inputs(context)["h_exv"] if state.h_exv is None else state.h_exv
        active = state.processed.clone()
        active[index] = True
        neighbor_processed = state.processed[neighbors]
        changed = state.changed[neighbors].any(-1)
        update = torch.zeros_like(active)
        update[index] = True
        for level,decoder in enumerate(self.prior.model.decoder_layers):
            affected = (update[neighbors] & neighbor_processed).any(-1)
            update = active & (update | changed | affected)
            sites = update.nonzero(as_tuple=False).flatten()
            hood = context.idx.index_select(1,sites)
            fixed = neighbor_processed.index_select(0,sites)[None,...,None]
            valid = context.mask.index_select(1,sites)
            es = _cat_neighbors_nodes(state.hs,context.e.index_select(1,sites),hood)
            causal = _cat_neighbors_nodes(state.stack[level],es,hood)
            message = torch.where(fixed,causal,h_exv.index_select(1,sites)) * valid[:,:,None,None]
            h = decoder(state.stack[level].index_select(1,sites),message,valid)
            state.stack[level+1].index_copy_(1,sites,h)
        state.changed.zero_()
        return self.prior.model.W_out(state.stack[-1][0,index]).index_select(-1,self.prior.token_ids).float()

    @torch.inference_mode()
    def commit_site(self,state,index,token):
        """Commit a single argmax or sampled token from the canonical vocabulary."""
        state.tokens[index] = token
        state.hs[0,index] = self.prior.model.W_s(self.prior.token_ids[token])
        state.processed[index] = True
        state.visible_mask[index] = True
        state.changed[index] = True

    def _decode_queries(self, context, h0, processed, embeddings, queries):
        """Evaluate only the exact causal receptive field of each query."""
        n = context.n
        required = F.one_hot(queries,num_classes=n).bool()
        layers = list(self.prior.model.decoder_layers)
        visits = []
        idx = context.idx[0]
        for _ in reversed(layers):
            batch,node = torch.where(required)
            neighbors = idx[node]
            visible = processed[batch[:,None],neighbors]
            visits.append((batch,node,neighbors,visible))
            required = required.clone()
            required[batch[:,None].expand_as(neighbors)[visible],neighbors[visible]] = True
        initial = h0.expand(len(queries),-1,-1)
        current = initial
        for decoder, (batch,node,neighbors,visible) in zip(layers,reversed(visits)):
            outputs = []
            for ix in torch.arange(len(node),device=node.device).split(384):
                def step(h, root, embedded, *, rows=batch[ix], sites=node[ix], hood=neighbors[ix],
                         seen=visible[ix], layer=decoder):
                    edges = context.e[0,sites]
                    token = embedded[rows[:,None],hood]
                    backward = torch.cat((edges,token,h[rows[:,None],hood]),dim=-1)
                    forward = torch.cat((edges,torch.zeros_like(token),root[rows[:,None],hood]),dim=-1)
                    valid = context.mask[0,sites]
                    message = torch.where(seen[...,None],backward,forward) * valid[:,None,None]
                    return layer(h[rows,sites][None],message[None],valid[None])[0]
                args = (current,initial,embeddings)
                outputs.append(checkpoint(step,*args,use_reentrant=False,preserve_rng_state=False)
                               if current.requires_grad else step(*args))
            current = torch.zeros_like(current).index_put((batch,node),torch.cat(outputs))
        batch = torch.arange(len(queries),device=queries.device)
        query_h = current[batch,queries]
        return self.prior.model.W_out(query_h).index_select(-1,self.prior.token_ids).float(), query_h

    def forward_exact_prefixes_differentiable(
            self, context, tokens_batch: torch.Tensor,
            processed_batch: torch.Tensor,
            delta_h_struct: torch.Tensor | None = None, *,
            queries: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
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
        if queries is not None:
            if queries.shape != (batch_size,):
                raise ValueError("one queried position is required per prefix")
            h0 = context.h if delta_h_struct is None else context.h + (delta_h_struct[None] if delta_h_struct.ndim==2 else delta_h_struct).to(context.h)
            embeddings = self.prior.model.W_s(self.prior.token_ids[safe_tokens])
            return self._decode_queries(context,h0,processed,embeddings,queries)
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
        rows_per_chunk = 384
        for layer in self.prior.model.decoder_layers:
            if h.requires_grad and n > rows_per_chunk:
                # Rebuild local messages on backward instead of keeping
                # all [N, neighbors, channels] decoder activations live.
                outputs = []
                for start in range(0,n,rows_per_chunk):
                    part = slice(start,start+rows_per_chunk)

                    def step(nodes, edge_seq, forward_msg, *, section=part, decoder=layer):
                        back = _cat_neighbors_nodes(nodes, edge_seq[:,section], idx[:,section])
                        messages = backward[:,section]*back + forward[:,section]*forward_msg[:,section]
                        return decoder(nodes[:,section],messages,mask[:,section])

                    outputs.append(checkpoint(step,h,es,h_exv,use_reentrant=False,preserve_rng_state=False))
                h = torch.cat(outputs,dim=1)
            else:
                # Hidden neighbors contribute only through the sequence-free branch.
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
        state.changed |= positions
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



class PriorsBundle:
    def __init__(self, protein, rna):
        self.protein = FrozenMPNNWrapper(protein)
        self.rna = FrozenMPNNWrapper(rna)

    @classmethod
    def load(cls, device, priors_dir=None):
        import sys
        from pathlib import Path
        pdir = Path(priors_dir) if priors_dir is not None else Path(__file__).resolve().parents[1] / "weights" / "priors"
        if str(pdir) not in sys.path:
            sys.path.insert(0, str(pdir))
        from prif_pkg.priors.load import load_priors
        cfg = {
            "protein": {
                "checkpoint": str(pdir / "protein/v_48_020.pt"),
                "checkpoint_alphabet": "ACDEFGHIKLMNPQRSTVWYX",
                "num_edges": 48,
                "source_file": str(pdir / "protein/vendor_mpnn.py"),
            },
            "rna": {
                "checkpoint": str(pdir / "rna/best.pt"),
                "config": str(pdir / "rna/configs/na_mpnn_fixbb.json"),
                "training_root": str(pdir / "rna/training_code"),
                "official_root": str(pdir / "rna/training_code/third_party_na_mpnn"),
            },
            "scoring": {
                "seed": 20261018,
                "order_mode": "random_fixed",
                "candidate_batch": 32,
                "score_mode": "full_sequence_delta",
            },
        }
        return cls(*load_priors(cfg, device=str(device)))
