from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .physics import ACTIVE_GATE, features


@dataclass
class Prepared:
    wrappers: tuple
    contexts: tuple
    fields: tuple
    task: object
    tokens: tuple
    visible: tuple
    rna_damping: torch.Tensor


@dataclass
class BeliefState:
    logits: tuple
    belief: tuple
    shift: tuple


def prepare(model, priors, structure, task, contexts=None, fields=None) -> Prepared:
    wrappers = priors.protein, priors.rna
    if contexts is None:
        contexts = tuple(w.encode(p, structure.id) for w, p in zip(wrappers, (structure.protein, structure.rna)))
    fields = model.fields(structure) if fields is None else fields
    fixed = tuple(~mask for mask in task.design)
    tokens = tuple(torch.where(seen, target, 0) for target, seen in zip(structure.targets, fixed))
    rna_damping = (task.design[1].sum() / 12.0).clamp(0.35, 1.0)
    return Prepared(wrappers, contexts, fields, task, tokens, fixed, rna_damping)


def decode(prepared: Prepared, side: int, tokens: torch.Tensor, visible: torch.Tensor, delta=None) -> torch.Tensor:
    wrapper, ctx = prepared.wrappers[side], prepared.contexts[side]
    return wrapper.forward_exact_prefixes_differentiable(ctx, tokens[None], visible[None], delta)[0][0]


def pin(tokens: torch.Tensor, visible: torch.Tensor, probabilities: torch.Tensor) -> torch.Tensor:
    return torch.where(
        visible[..., None],
        F.one_hot(tokens, probabilities.shape[-1]).to(probabilities.dtype),
        probabilities,
    )


def initialize(model, prepared: Prepared, tokens=None, visible=None, *,
               iterations: int | None = None, observer=None) -> BeliefState:
    """Global damped soft mean-field co-refinement across both polymers prior to commitment."""
    tokens = prepared.tokens if tokens is None else tokens
    visible = prepared.visible if visible is None else visible
    prior = tuple(decode(prepared, i, tokens[i], visible[i]) for i in (0, 1))
    belief = tuple(pin(t, v, l.softmax(-1)) for t, v, l in zip(tokens, visible, prior))
    shift = tuple(torch.zeros_like(ctx.h[0]) for ctx in prepared.contexts)
    support = tuple(
        torch.where((f.gate > ACTIVE_GATE) & prepared.task.design[i])[0]
        for i, f in enumerate(prepared.fields)
    )
    rounds = model.options.rounds if iterations is None else iterations

    def update(side: int, context_belief: tuple[torch.Tensor, torch.Tensor], step: int):
        ids = support[side]
        dh, dl = model.terms(
            prepared.fields, side, ids, prepared.contexts[side].h[0], prior[side], context_belief,
            partner_h=prepared.contexts[1 - side].h[0],
        )
        if side == 1:
            dh, dl = dh * prepared.rna_damping, dl * prepared.rna_damping
        h = shift[side].index_copy(0, ids, dh)
        l = decode(prepared, side, tokens[side], visible[side], h).index_add(0, ids, dl)
        temp = 1.0 + 0.2 * max(rounds - step, 0) / max(rounds, 1)
        proposal = l.div(temp).softmax(-1)
        alpha = model.options.damping if step > 0 else 1.0
        q = pin(tokens[side], visible[side], (1.0 - alpha) * context_belief[side] + alpha * proposal)
        return l, q, h

    lp, qp, hp = update(0, belief, 0)
    lr, qr, hr = update(1, (qp, belief[1]), 0)
    state = BeliefState((lp, lr), (qp, qr), (hp, hr))
    if observer:
        observer(state)
    for step in range(1, rounds + 1):
        next_values = [update(side, tuple(q.detach() for q in state.belief), step) for side in (0, 1)]
        state = BeliefState(*(tuple(values) for values in zip(*next_values)))
        if observer:
            observer(state)
    return state


def site_logits(model, prepared: Prepared, side: int, idx: int, base: torch.Tensor,
                belief: tuple[torch.Tensor, torch.Tensor], steps: int, **prefix) -> torch.Tensor:
    if prepared.fields[side].gate[idx] <= ACTIVE_GATE:
        return base
    ids = torch.tensor([idx], device=base.device)
    return batch_site_logits(model, prepared, side, ids, base[None], belief, steps, **prefix)[0]


def batch_site_logits(model, prepared: Prepared, side: int, ids: torch.Tensor,
                      base: torch.Tensor, belief: tuple[torch.Tensor, torch.Tensor],
                      steps: int, *, tokens=None, visible=None, shift=None,
                      feature_override: torch.Tensor | None = None) -> torch.Tensor:
    """Local self-consistent fixed-point refinement under exact causal prefix state.

    feature_override replaces the freshly computed interaction features and is the
    mechanism for counterfactual decision-time interventions: every other input
    (causal prefix, beliefs, shifts, partner context, iteration count) is kept
    bit-identical to the real decision, so output differences isolate the feature
    contribution at the actual moment of commitment."""
    field, partner = prepared.fields[side], prepared.fields[1 - side]
    q = base.softmax(-1)
    output = base
    current_prior = base
    data = features(field, partner, belief[side], belief[1 - side], ids) if feature_override is None else feature_override
    p_ctx = model.partner_context(side, field, partner, ids, prepared.contexts[1 - side].h[0], belief[1 - side])
    adapter = model.adapters[side]
    update_node = steps > 0 and tokens is not None
    # steps=0 means exactly zero local refinement: the uncorrected causal prior is
    # returned. A clamped minimum of one iteration would still apply the direct
    # candidate-logit correction, so zero-step ablations could not be interpreted
    # as removing local correction.
    for _ in range(steps):
        dh, dl = adapter(
            data, field.conformer_ok[ids], prepared.contexts[side].h[0][ids],
            current_prior, q, field.gate[ids], field.geometry[ids], field.exposed[ids],
            partner_ctx=p_ctx, candidate_only=not update_node,
        )
        damp = prepared.rna_damping if side == 1 else 1.0
        if update_node:
            rows = torch.arange(len(ids), device=ids.device)
            delta = shift[None].expand(len(ids), -1, -1).clone()
            delta = delta.index_put((rows, ids), dh * damp)
            current_prior, _ = prepared.wrappers[side].forward_exact_prefixes_differentiable(
                prepared.contexts[side], tokens, visible, delta, queries=ids
            )
        output = current_prior + dl * damp
        q = torch.lerp(q, output.softmax(-1), model.options.damping)
    return output


def _one_site(model, prepared: Prepared, state: BeliefState, side: int, idx: int,
              tokens: tuple[torch.Tensor, torch.Tensor], visible: tuple[torch.Tensor, torch.Tensor],
              steps: int, prior=None) -> torch.Tensor:
    base = decode(prepared, side, tokens[side], visible[side], state.shift[side])[idx] if prior is None else prior
    if prepared.fields[side].gate[idx] <= ACTIVE_GATE:
        return base
    belief = tuple(pin(t, v, p) for t, v, p in zip(tokens, visible, state.belief))
    return site_logits(
        model, prepared, side, idx, base, belief, steps,
        tokens=tokens[side][None], visible=visible[side][None], shift=state.shift[side],
    )


def _rollout(model, prepared: Prepared, state: BeliefState, limit: int | None = None,
             temperature: float = 0.0, seed: int = 0):
    tokens = tuple(t.clone() for t in prepared.tokens)
    visible = tuple(v.clone() for v in prepared.visible)
    trace = []
    generator = torch.Generator(device=tokens[0].device).manual_seed(seed)
    rollouts = tuple(
        w.start_rollout(ctx, t, v, rank, design_mask=design, delta_h_struct=shift)
        for w, ctx, t, v, rank, design, shift in zip(
            prepared.wrappers, prepared.contexts, tokens, visible,
            prepared.task.ranks, prepared.task.design, state.shift,
        )
    )
    for side, i in prepared.task.order[:limit]:
        wrapper, rollout = prepared.wrappers[side], rollouts[side]
        prior = wrapper.advance_site(rollout, i)
        logits = _one_site(model, prepared, state, side, i, tokens, visible, model.options.site_steps, prior)
        value = (
            logits.argmax() if temperature == 0
            else (logits / temperature).softmax(-1).multinomial(1, generator=generator)[0]
        )
        tokens[side][i] = value
        visible[side][i] = True
        wrapper.commit_site(rollout, i, value)
        trace.append((side, i, logits, prior))
    return tokens, visible, trace


@torch.no_grad()
def design_complex(model, priors, structure, task, temperature: float = 0.0, seed: int = 0, *,
                   contexts=None, fields=None, diagnostics: dict | None = None):
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    prepared = prepare(model, priors, structure, task, contexts, fields)
    state = initialize(model, prepared)
    tokens, _, trace = _rollout(model, prepared, state, temperature=temperature, seed=seed)
    if diagnostics is not None:
        for side, name in enumerate(("protein", "rna")):
            field = prepared.fields[side]
            active = (field.gate > ACTIVE_GATE) & task.design[side]
            shifts = state.shift[side][active]
            active_indices = set(torch.where(active)[0].tolist())
            candidates = [
                (logits - base).abs().amax()
                for part, index, logits, base in trace
                if part == side and index in active_indices
            ]
            diagnostics[name] = {
                "support": int(active.sum()),
                "mean_gate": float(field.gate[active].mean()) if active.any() else 0.0,
                "mean_exposure": float(field.exposed[active].mean()) if active.any() else 0.0,
                "mean_shift_norm": float(shifts.norm(dim=-1).mean()) if shifts.numel() else 0.0,
                "mean_max_abs_delta_logit": float(torch.stack(candidates).mean()) if candidates else 0.0,
            }
    return tokens


@torch.no_grad()
def direct_prior(priors, structure, task, contexts):
    wrappers = priors.protein, priors.rna
    tokens = tuple(t.masked_fill(m, 0) for t, m in zip(structure.targets, task.design))
    rollouts = [
        w.start_rollout(c, t, ~m, r, design_mask=m)
        for w, c, t, m, r in zip(wrappers, contexts, tokens, task.design, task.ranks)
    ]
    for side, idx in task.order:
        w = wrappers[side]
        state = rollouts[side]
        value = w.advance_site(state, idx).argmax()
        tokens[side][idx] = value
        w.commit_site(state, idx, value)
    return tokens
