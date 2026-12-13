import torch
import torch.nn.functional as F

from prmpnn.physics import ACTIVE_GATE


def supervised(logits, before, targets, design, active):
    if not design.any():
        return logits.sum() * 0
    logits, before, targets, active = logits[design], before[design], targets[design], active[design]
    correct = logits.gather(1, targets[:, None]).squeeze(1)
    alternatives = logits.masked_fill(F.one_hot(targets, logits.shape[-1]).bool(), -torch.inf)
    competition = alternatives.logsumexp(-1)
    prior_correct = before.argmax(-1) == targets
    margin = F.softplus((competition - correct + .25) / .7)
    kl = F.kl_div(logits.log_softmax(-1), before.softmax(-1), reduction="none").sum(-1)
    rank_loss = (margin * active * (1 + .4 * prior_correct)).sum() / active.sum().clamp_min(1)
    preserve = prior_correct & active
    cascade = ~active
    kl_preserve = (kl*preserve).sum()/preserve.sum().clamp_min(1)
    kl_cascade = (kl*cascade).sum()/cascade.sum().clamp_min(1)
    delta_sq = ((logits-before).square().mean(-1)*active).sum()/active.sum().clamp_min(1)
    return rank_loss + .55*kl_preserve + 1.10*kl_cascade + .01*delta_sq



def round_term(state, previous, baseline, targets, design, fields):
    per_side = []
    for side in (0, 1):
        logits = state.logits[side]
        value = supervised(logits,baseline[side],targets[side],design[side],fields[side].gate > ACTIVE_GATE)
        if previous is not None and design[side].any():
            mask=design[side]
            y=targets[side][mask,None]
            old=previous[side][mask].log_softmax(-1).gather(1,y)
            cur=logits[mask].log_softmax(-1).gather(1,y)
            value=value + .2*(old-cur).relu().mean()
        per_side.append(value)
    return sum(per_side)


def round_loss(states, baseline, targets, design, fields):
    terms = []
    previous = None
    for depth,state in enumerate(states,1):
        terms.append(depth*round_term(state,previous,baseline,targets,design,fields))
        previous=tuple(logits.detach() for logits in state.logits)
    return sum(terms)/(len(terms)*(len(terms)+1)/2)
