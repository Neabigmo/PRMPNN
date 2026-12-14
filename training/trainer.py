"""Online prefix sampling and multiround supervised optimization."""
import torch
import torch.nn.functional as F

from data_pipeline.tasks import task_for
from prmpnn.inference import batch_site_logits, decode, initialize, pin, prepare
from prmpnn.physics import ACTIVE_GATE
from .losses import round_term, supervised


def draw_task(structure, rng):
    for _ in range(12):
        scope = rng.choice(("global", "interface_region"))
        name = rng.choice(("joint", "joint", "joint", "protein_only", "rna_only"))
        policy = rng.choice(("joint_random", "alternating", "rna_first", "protein_first"))
        task = task_for(structure, scope, name, policy, rng.randrange(2**32))
        if task is not None:
            return task
    raise ValueError(f"empty usable tasks: {structure.id}")


def _query_sites(prepared, rng):
    protection = []
    gates = [(f.gate > ACTIVE_GATE).tolist() for f in prepared.fields]
    eligible = []
    for rank,(side,idx) in enumerate(prepared.task.order):
        (eligible if gates[side][idx] else protection).append((rank,side,idx))
    chosen = []
    for group,limit in ((eligible,16),(protection,4)):
        # Keep both polymers represented when the sampled task designs both.
        sides = [[entry for entry in group if entry[1]==side] for side in (0,1)]
        both = [rng.choice(entries) for entries in sides if entries]
        pool = [entry for entry in group if entry not in both]
        chosen.extend(both + rng.sample(pool,min(len(pool),limit-len(both))))
    return sorted(chosen)


def _prefix_loss(model, prepared, state, generated, targets, queries):
    values = []
    for side in (0,1):
        group = [(rank,idx) for rank,selected,idx in queries if selected==side]
        if not group:
            continue
        device = generated[side].device
        rank,index = torch.tensor(group,device=device).T
        mask = tuple(fixed[None] | (design[None] & (ranks[None] < rank[:,None]))
                     for fixed,design,ranks in zip(prepared.visible,prepared.task.design,prepared.task.ranks))
        wrapper, ctx = prepared.wrappers[side], prepared.contexts[side]
        tokens = generated[side][None].expand(len(index),-1)
        adapted,_ = wrapper.forward_exact_prefixes_differentiable(ctx,tokens,mask[side],state.shift[side],queries=index)
        with torch.no_grad():
            original,_ = wrapper.forward_exact_prefixes_differentiable(ctx,tokens,mask[side],queries=index)
        active = prepared.fields[side].gate[index] > ACTIVE_GATE
        selected = active.nonzero().flatten()
        results = adapted
        if selected.numel():
            belief = tuple(pin(t,v[selected],q.detach()) for t,v,q in zip(generated,mask,state.belief))
            output = batch_site_logits(model,prepared,side,index[selected],adapted[selected],belief,model.options.site_steps,
                                       tokens=tokens[selected],visible=mask[side][selected],shift=state.shift[side])
            results = adapted.index_copy(0,selected,output)
        values.append(supervised(results,original,targets[side][index],
                                 torch.ones_like(active),active))
    return sum(values) / max(len(values),1)


def optimization_step(model, priors, structure, task, contexts, optimizer, rng, fields=None, *,
                      grad_scale: float = 1.0, zero_grad: bool = True, step: bool = True,
                      grad_clips: tuple[float, float] = (1.4, 1.0)):
    prepared = prepare(model,priors,structure,task,contexts,fields)
    queries = _query_sites(prepared,rng)
    if zero_grad:
        optimizer.zero_grad(set_to_none=True)
    states = []
    losses = []
    shifts = []
    total_states = model.options.rounds + 1
    with torch.no_grad():
        baseline = tuple(decode(prepared,i,prepared.tokens[i],prepared.visible[i]) for i in (0,1))

    def observe(state):
        depth = len(states)+1
        previous = states[-1] if states else None
        auxiliary = .65 if model.options.rounds else .30
        loss = (auxiliary*2*depth/(total_states*(total_states+1))) * round_term(
            state,previous,baseline,structure.targets,task.design,prepared.fields)
        if depth == total_states and queries:
            with torch.no_grad():
                generated = []
                native_noise = rng.random()<.20
                for side in (0,1):
                    logits = state.logits[side]
                    predicted = logits.argmax(-1)
                    if native_noise:
                        noise = F.softmax(baseline[side],dim=-1).multinomial(1).squeeze(-1)
                        predicted = torch.where(torch.rand_like(predicted,dtype=torch.float32)<.20,
                                                noise,structure.targets[side])
                    generated.append(torch.where(prepared.visible[side],prepared.tokens[side],predicted))
            loss = loss + _prefix_loss(model,prepared,state,generated,structure.targets,queries)
        check_loss(loss,structure.id)
        if loss.requires_grad:
            (loss * grad_scale).backward()
        losses.append(loss.detach())
        shifts.append(float(sum(x.norm() for x in state.shift).detach()))
        states.append(tuple(x.detach() for x in state.logits))

    initialize(model,prepared,observer=observe)
    gradients = [0.0, 0.0]
    if step:
        gradients = [float(torch.nn.utils.clip_grad_norm_(adapter.parameters(),limit,error_if_nonfinite=True).detach())
                     for adapter,limit in zip(model.adapters,grad_clips)]
        optimizer.step()
    return float(sum(losses)), gradients, shifts


def check_loss(loss, cid):
    if not torch.isfinite(loss):
        raise FloatingPointError(f"nonfinite loss for {cid}")
