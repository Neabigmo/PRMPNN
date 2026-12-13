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


def prepare(model, priors, structure, task, contexts=None, fields=None):
    wrappers = priors.protein, priors.rna
    if contexts is None:
        contexts = tuple(w.encode(p, structure.id) for w, p in zip(wrappers, (structure.protein, structure.rna)))
    fields = model.fields(structure) if fields is None else fields
    fixed = tuple(~mask for mask in task.design)
    tokens = tuple(torch.where(seen, target, 0) for target, seen in zip(structure.targets, fixed))
    return Prepared(wrappers, contexts, fields, task, tokens, fixed, (task.design[1].sum()/12.).clamp(.35,1.))


def decode(prepared, side, tokens, visible, delta=None):
    wrapper, ctx = prepared.wrappers[side], prepared.contexts[side]
    return wrapper.forward_exact_prefixes_differentiable(ctx, tokens[None], visible[None], delta)[0][0]


def pin(tokens, visible, probabilities):
    return torch.where(visible[..., None], F.one_hot(tokens, probabilities.shape[-1]).to(probabilities.dtype), probabilities)


def initialize(model, prepared, tokens=None, visible=None, *, iterations=None, observer=None):
    tokens = prepared.tokens if tokens is None else tokens
    visible = prepared.visible if visible is None else visible
    prior = tuple(decode(prepared, i, tokens[i], visible[i]) for i in (0, 1))
    belief = tuple(pin(t, v, l.softmax(-1)) for t, v, l in zip(tokens, visible, prior))
    shift = tuple(torch.zeros_like(ctx.h[0]) for ctx in prepared.contexts)
    support = tuple(torch.where((f.gate > ACTIVE_GATE) & prepared.task.design[i])[0] for i, f in enumerate(prepared.fields))
    rounds = model.options.rounds if iterations is None else iterations

    def update(side, context_belief, step):
        ids = support[side]
        dh, dl = model.terms(prepared.fields, side, ids, prepared.contexts[side].h[0], prior[side], context_belief)
        if side == 1:
            dh, dl = dh*prepared.rna_damping, dl*prepared.rna_damping
        h = shift[side].index_copy(0, ids, dh)
        l = decode(prepared, side, tokens[side], visible[side], h).index_add(0, ids, dl)
        temp = 1.0 + .2 * max(rounds - step, 0) / max(rounds, 1)
        proposal = l.div(temp).softmax(-1)
        alpha = model.options.damping if step > 0 else 1.0
        q = pin(tokens[side], visible[side], (1 - alpha) * context_belief[side] + alpha * proposal)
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


def site_logits(model, prepared, side, idx, base, belief, steps, **prefix):
    if prepared.fields[side].gate[idx] <= ACTIVE_GATE:
        return base
    ids = torch.tensor([idx], device=base.device)
    return batch_site_logits(model,prepared,side,ids,base[None],belief,steps,**prefix)[0]


def batch_site_logits(model,prepared,side,ids,base,belief,steps,*,tokens=None,visible=None,shift=None):
    field,partner=prepared.fields[side],prepared.fields[1-side]
    q=base.softmax(-1)
    output=base
    current_prior=base
    data=features(field,partner,belief[side],belief[1-side],ids)
    adapter=model.adapters[side]
    update_node=steps>0 and tokens is not None
    for _ in range(max(1,steps)):
        dh,dl=adapter(data,field.conformer_ok[ids],prepared.contexts[side].h[0][ids],
                      current_prior,q,field.gate[ids],field.geometry[ids],field.exposed[ids],
                      candidate_only=not update_node)
        damp=prepared.rna_damping if side==1 else 1.
        if update_node:
            rows=torch.arange(len(ids),device=ids.device)
            delta=shift[None].expand(len(ids),-1,-1).clone()
            delta=delta.index_put((rows,ids),dh*damp)
            current_prior,_=prepared.wrappers[side].forward_exact_prefixes_differentiable(
                prepared.contexts[side],tokens,visible,delta,queries=ids)
        output=current_prior+dl*damp
        q=torch.lerp(q,output.softmax(-1),model.options.damping)
    return output


def _one_site(model, prepared, state, side, idx, tokens, visible, steps, prior=None):
    base = decode(prepared,side,tokens[side],visible[side],state.shift[side])[idx] if prior is None else prior
    if prepared.fields[side].gate[idx] <= ACTIVE_GATE:
        return base
    belief = tuple(pin(t,v,p) for t,v,p in zip(tokens,visible,state.belief))
    return site_logits(model,prepared,side,idx,base,belief,steps,
                       tokens=tokens[side][None],visible=visible[side][None],shift=state.shift[side])


def _rollout(model, prepared, state, limit=None, temperature=0.0, seed=0):
    tokens = tuple(t.clone() for t in prepared.tokens)
    visible = tuple(v.clone() for v in prepared.visible)
    trace = []
    generator = torch.Generator(device=tokens[0].device).manual_seed(seed)
    rollouts = tuple(w.start_rollout(ctx, t, v, rank, design_mask=design, delta_h_struct=shift)
                     for w, ctx, t, v, rank, design, shift in zip(
                         prepared.wrappers, prepared.contexts, tokens, visible,
                         prepared.task.ranks, prepared.task.design, state.shift))
    for side, i in prepared.task.order[:limit]:
        wrapper, rollout = prepared.wrappers[side], rollouts[side]
        prior = wrapper.advance_site(rollout,i)
        logits = _one_site(model, prepared, state, side, i, tokens, visible, model.options.site_steps, prior)
        value = logits.argmax() if temperature == 0 else ((logits / temperature).softmax(-1)).multinomial(1, generator=generator)[0]
        tokens[side][i] = value
        visible[side][i] = True
        wrapper.commit_site(rollout,i,value)
        trace.append((side, i, logits, prior))
    return tokens, visible, trace


def _evaluate_configuration(model,prepared,state,tokens,hide,prior_logits):
    visible = tuple(torch.ones_like(t,dtype=torch.bool) for t in tokens)
    for side,index in hide:
        visible[side][index] = False
    # Completed tokens participate only in the explicit physical field.
    # Each base logit comes from the original legal causal prefix.
    belief = tuple(pin(t,v,p) for t,v,p in zip(tokens,visible,state.belief))
    return tuple(site_logits(model,prepared,side,idx,prior_logits[side,idx],belief,1).log_softmax(-1)
                 for side,idx in hide)


def _refine(model, prepared, state, tokens, trace):
    r = prepared.fields[1]
    ids = prepared.task.design[1]
    device = tokens[0].device
    pair_score = torch.tensor([[-1.,-1.,-1.,1.],[-1.,-1.,1.,-1.],
                                [-1.,1.,-1.,.35],[1.,-1.,.35,-1.]], device=device)
    pairs = [(i, int(r.pair[i])) for i in torch.where(ids & (r.pair_weight > .4) & (r.gate > ACTIVE_GATE))[0].tolist()
             if i < int(r.pair[i]) and bool(ids[r.pair[i]]) and int(r.pair[r.pair[i]]) == i]
    partners = {i for pair in pairs for i in pair}
    hot = []
    prior_logits = {}
    for side,idx,logits,base in trace:
        prior_logits[side,idx] = base
        if prepared.fields[side].gate[idx] > ACTIVE_GATE and (side != 1 or idx not in partners):
            margin = logits.topk(2).values.diff().abs().item()
            hot.append((margin,side,idx))
    singles = [(side,idx) for _,side,idx in sorted(hot)[:8]]
    blocks = [((1,i),(1,j)) for i,j in pairs] + [(site,) for site in singles]
    accepted = pair_changes = 0
    for _ in range(model.options.refine_sweeps):
        for block in blocks:
            scores = _evaluate_configuration(model,prepared,state,tokens,block,prior_logits)
            previous = tuple(int(tokens[side][idx]) for side,idx in block)
            if len(block) == 2:
                joint = scores[0][:,None] + scores[1] + .5 * r.pair_weight[block[0][1]] * pair_score
                selected = divmod(int(joint.argmax()),4)
            else:
                joint = scores[0]
                selected = (int(joint.argmax()),)
            if joint[selected] - joint[previous] > .05:
                for (side,idx),value in zip(block,selected):
                    tokens[side][idx] = value
                accepted += 1
                pair_changes += len(block)==2
    return accepted, pair_changes, len(pairs)*model.options.refine_sweeps


@torch.no_grad()
def design_complex(model, priors, structure, task, temperature=0.0, seed=0, *,
                   contexts=None, fields=None, diagnostics=None, initial_out=None):
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    prepared = prepare(model, priors, structure, task, contexts, fields)
    state = initialize(model, prepared)
    tokens, _, trace = _rollout(model, prepared, state, temperature=temperature, seed=seed)
    if initial_out is not None:
        initial_out.extend(t.clone() for t in tokens)
    accepted, pair_changes, pair_attempts = (
        _refine(model,prepared,state,tokens,trace) if model.options.refine_sweeps else (0,0,0))
    if diagnostics is not None:
        diagnostics.update(accepted_blocks=accepted,pair_changes=pair_changes,pair_attempts=pair_attempts)
        for side,name in enumerate(("protein","rna")):
            field=prepared.fields[side]
            active=(field.gate > ACTIVE_GATE)&task.design[side]
            shifts=state.shift[side][active]
            active_indices=set(torch.where(active)[0].tolist())
            candidates=[(logits-base).abs().amax() for part,index,logits,base in trace
                        if part==side and index in active_indices]
            diagnostics[name]={"support":int(active.sum()),
                               "mean_gate":float(field.gate[active].mean()) if active.any() else 0.,
                               "mean_exposure":float(field.exposed[active].mean()) if active.any() else 0.,
                               "mean_shift_norm":float(shifts.norm(dim=-1).mean()) if shifts.numel() else 0.,
                               "mean_max_abs_delta_logit":float(torch.stack(candidates).mean()) if candidates else 0.}
    return tokens


@torch.no_grad()
def direct_prior(priors, structure, task, contexts):
    wrappers = priors.protein, priors.rna
    tokens = tuple(t.masked_fill(m, 0) for t, m in zip(structure.targets, task.design))
    rollouts = [w.start_rollout(c, t, ~m, r, design_mask=m)
                for w,c,t,m,r in zip(wrappers, contexts, tokens, task.design, task.ranks)]
    for side, idx in task.order:
        w = wrappers[side]
        state = rollouts[side]
        value = w.advance_site(state,idx).argmax()
        tokens[side][idx] = value
        w.commit_site(state,idx,value)
    return tokens
