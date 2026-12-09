import torch

from prmpnn_benchmark.inference import generate_autoregressive


class _Output:
    def __init__(self, tokens, vocab):
        self.logits = torch.nn.functional.one_hot(tokens, vocab).float()
        self.h_decode = tokens[:, None].float()
        self.h_struct = tokens[:, None].float()


class _Wrapper:
    def __init__(self, vocab):
        self.vocab = vocab
        self.visible_calls = []
    def forward_teacher_forced(self, context, tokens, visible, ranks, design_mask=None):
        self.visible_calls.append(visible.clone())
        return _Output(tokens, self.vocab)

    def start_rollout(self, context, tokens, visible, ranks, design_mask=None):
        return _Rollout(self, tokens.clone(), visible.clone(), ranks.clone())

    def advance_rollout(self, rollout, rank):
        return rollout.refresh()

    def commit_rollout(self, rollout, commit, tokens):
        rollout.tokens = tokens.clone()
        rollout.visible |= commit
        rollout.dirty = True


class _Rollout:
    def __init__(self, wrapper, tokens, visible, ranks):
        self.wrapper = wrapper
        self.tokens = tokens
        self.visible = visible
        self.ranks = ranks
        self.cached = _Output(tokens, wrapper.vocab)
        self.dirty = False

    def refresh(self):
        self.cached = self.wrapper.forward_teacher_forced(
            None, self.tokens, self.visible, self.ranks)
        self.dirty = False
        return self.cached

    def output(self):
        return self.refresh() if self.dirty else self.cached


class _Model:
    def __call__(self, **kwargs):
        p = kwargs["protein_prior_logits"].clone()
        r = kwargs["rna_prior_logits"].clone()
        # Deterministic next tokens independent of native future targets.
        p[:, 2] = 10
        r[:, 3] = 10
        return {"protein_logits": p, "rna_logits": r}


class _DesignAwareModel(_Model):
    requires_design_masks = True

    def __init__(self):
        self.design_masks = []

    def __call__(self, **kwargs):
        self.design_masks.append((kwargs["protein_design"].clone(),
                                  kwargs["rna_design"].clone()))
        return super().__call__(**kwargs)


def _batch(p_target, r_target, *, protein_design=None, rna_design=None,
           protein_rank=None, rna_rank=None):
    protein_design = torch.tensor(
        [False, True] if protein_design is None else protein_design)
    rna_design = torch.tensor(
        [True] if rna_design is None else rna_design)
    protein_rank = torch.tensor(
        [-1, 1] if protein_rank is None else protein_rank)
    rna_rank = torch.tensor(
        [0] if rna_rank is None else rna_rank)
    return {
        "protein_wrapper": _Wrapper(20), "rna_wrapper": _Wrapper(4),
        "protein_context": object(), "rna_context": object(),
        "protein_target": torch.tensor(p_target), "rna_target": torch.tensor(r_target),
        "protein_design": protein_design, "rna_design": rna_design,
        "protein_rank": protein_rank, "rna_rank": rna_rank,
        "protein_visible": ~protein_design,
        "rna_visible": ~rna_design, "graph": object(),
    }


def test_generation_follows_global_order_and_preserves_fixed_tokens():
    out = generate_autoregressive(_Model(), _batch([7, 19], [1]))
    assert out.protein_sequence.tolist() == [7, 2]
    assert out.rna_sequence.tolist() == [3]
    assert [(x["side"], x["position"]) for x in out.trace] == [("rna", 0), ("protein", 1)]
    assert out.protein_step_logits[1].argmax() == 2
    assert out.rna_step_logits[0].argmax() == 3
    assert out.protein_prior_step_logits[1].argmax() == 0
    assert out.rna_prior_step_logits[0].argmax() == 0
    assert torch.isnan(out.protein_prior_step_logits[0]).all()


def test_generation_is_invariant_to_native_future_design_tokens():
    a = generate_autoregressive(_Model(), _batch([7, 19], [1]))
    b = generate_autoregressive(_Model(), _batch([7, 4], [2]))
    assert torch.equal(a.protein_sequence, b.protein_sequence)
    assert torch.equal(a.rna_sequence, b.rna_sequence)


def test_generation_exposes_completed_same_side_tokens_to_the_prior():
    batch = _batch([7, 19, 5], [1], protein_design=[False, True, True],
                   protein_rank=[-1, 1, 2])
    generate_autoregressive(_Model(), batch)
    protein_visible = batch["protein_wrapper"].visible_calls
    rna_visible = batch["rna_wrapper"].visible_calls
    # A side prior is refreshed only when that side's prefix changes.  The
    # first Protein refresh is before any generated Protein token; the second
    # is after the rank-1 Protein token and therefore exposes it.
    assert [mask.tolist() for mask in protein_visible] == [
        [True, False, False], [True, True, False]]
    # The RNA site is generated first and must be visible on its one next
    # refresh; no redundant later refresh is required.
    assert [mask.tolist() for mask in rna_visible] == [[False], [True]]


def test_generic_generation_forwards_immutable_design_masks():
    model = _DesignAwareModel()
    batch = _batch([7, 19], [1])
    generate_autoregressive(model, batch)
    assert len(model.design_masks) == 2
    assert all(torch.equal(p, batch["protein_design"]) and
               torch.equal(r, batch["rna_design"])
               for p, r in model.design_masks)
