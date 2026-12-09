"""Unit tests for PRMPNN-vNext physical field, latent prior injection, and leakage contracts."""
from __future__ import annotations

from types import SimpleNamespace
import torch

from prmpnn_benchmark.deep_phys_adapter import (
    DeepPhysBilateralAdapter,
    generate_deep_phys_autoregressive,
)
from prmpnn_benchmark.geometry import rigid_transform
from prmpnn_benchmark.inference import generate_autoregressive
from prmpnn_benchmark.physical_field import (
    ConformerLibrary,
    compute_causal_candidate_physics,
    encode_interface_env,
)
from prmpnn_benchmark.prior import FrozenMPNNWrapper


class _DirectPrior:
    def __call__(self, **inputs):
        return {
            "protein_logits": inputs["protein_prior_logits"],
            "rna_logits": inputs["rna_prior_logits"],
        }


class _TinyDec(torch.nn.Module):
    def __init__(self, hidden: int, msg_dim: int) -> None:
        super().__init__()
        self.w_self = torch.nn.Linear(hidden, hidden)
        self.w_msg = torch.nn.Linear(msg_dim, hidden)

    def forward(self, h, msg, mask):
        if msg.ndim == 4:
            msg = msg.mean(dim=2)
        return torch.tanh(self.w_self(h) + self.w_msg(msg)) * mask[..., None]


def _make_mock_wrapper(vocab: int, n: int, hidden: int = 16, seed: int = 7):
    torch.manual_seed(seed)
    edge_dim = 6
    model = torch.nn.Module()
    model.W_s = torch.nn.Embedding(vocab, hidden)
    model.decoder_layers = torch.nn.ModuleList([
        _TinyDec(hidden, edge_dim + 2 * hidden),
        _TinyDec(hidden, edge_dim + 2 * hidden),
    ])
    model.W_out = torch.nn.Linear(hidden, vocab)
    for p in model.parameters():
        p.requires_grad_(False)
    prior = SimpleNamespace(
        model=model, alphabet_size=vocab, token_ids=torch.arange(vocab), device=torch.device("cpu")
    )
    idx = torch.stack([(torch.arange(n) + 1) % n, (torch.arange(n) + 2) % n], dim=-1)[None]
    ctx = SimpleNamespace(
        h=torch.randn(1, n, hidden),
        e=torch.randn(1, n, 2, edge_dim),
        idx=idx,
        mask=torch.ones(1, n),
        order=torch.arange(n)[None],
        n=n,
        device=torch.device("cpu"),
    )
    return FrozenMPNNWrapper(prior), ctx


def _dummy_library() -> ConformerLibrary:
    torch.manual_seed(3)
    p_coords = torch.randn(20, 4, 5, 3) * 1.5
    p_mask = torch.ones(20, 5, dtype=torch.bool)
    p_props = torch.zeros(20, 5, 4)
    p_props[8, 0] = torch.tensor([1.0, 1.0, 0.0, 0.0])   # K: +1 donor
    p_props[2, 0] = torch.tensor([-0.5, 0.0, 1.0, 0.0])  # D: -0.5 acceptor
    r_coords = torch.randn(4, 2, 6, 3) * 1.5
    r_mask = torch.ones(4, 6, dtype=torch.bool)
    r_props = torch.zeros(4, 6, 4)
    r_props[2, 0] = torch.tensor([0.0, 0.0, 1.0, 1.0])   # G: acceptor
    r_props[0, 0] = torch.tensor([0.0, 1.0, 0.0, 1.0])   # A: donor
    return ConformerLibrary(p_coords, p_mask, p_props, r_coords, r_mask, r_props)


def _rich_synthetic_complex():
    protein = {
        "coords": torch.zeros(4, 16, 3),
        "atom_mask": torch.zeros(4, 16, dtype=torch.bool),
        "residue_idx": torch.arange(4),
        "chain_labels": torch.zeros(4, dtype=torch.long),
    }
    rna = {
        "coords": torch.zeros(3, 16, 3),
        "atom_mask": torch.zeros(3, 16, dtype=torch.bool),
        "residue_idx": torch.arange(3),
        "chain_labels": torch.zeros(3, dtype=torch.long),
    }
    for i in range(4):
        x = 3.8 * i
        for slot, pt in ((0, (x - 1.1, 0.2, 0.0)), (1, (x, 0.0, 0.0)),
                         (2, (x + 1.1, 0.3, 0.1)), (3, (x + 1.5, 1.2, 0.0))):
            protein["coords"][i, slot] = torch.tensor(pt)
            protein["atom_mask"][i, slot] = True
    for j in range(3):
        x = 1.0 + 4.0 * j
        for slot, pt in ((4, (x - 0.8, 3.2, -0.5)), (5, (x - 0.5, 3.5, 0.6)),
                         (6, (x - 1.0, 3.8, 0.0)), (9, (x + 0.6, 4.2, 0.2)),
                         (10, (x + 0.4, 4.8, 0.0)), (13, (x + 0.2, 3.7, 0.4)),
                         (14, (x + 0.1, 3.1, 0.8)), (15, (x, 4.1, 0.0))):
            rna["coords"][j, slot] = torch.tensor(pt)
            rna["atom_mask"][j, slot] = True
    return protein, rna


def test_differentiable_prefix_matches_rollout_and_propagates_grad():
    wrapper, ctx = _make_mock_wrapper(vocab=4, n=5, hidden=16)
    target = torch.tensor([2, 1, 3, 0, 2])
    fixed = torch.tensor([True, False, False, False, False])
    design = ~fixed
    ranks = torch.tensor([-1, 0, 1, 2, 3])
    dh = torch.randn(5, 16) * 0.2
    dh_param = dh.clone().requires_grad_(True)

    state = wrapper.start_rollout(ctx, target, fixed, ranks, design, delta_h_struct=dh)
    proc_list, tok_list, pos_list, rollout_logits = [], [], [], []
    for r in range(4):
        pos = int(torch.where(ranks == r)[0][0])
        proc_list.append(state.processed.clone())
        # Intentionally corrupt unprocessed tokens in tok_list to verify zero leakage!
        corrupted = state.tokens.clone()
        corrupted[~state.processed] = (corrupted[~state.processed] + 2) % 4
        tok_list.append(corrupted)
        pos_list.append(pos)
        out = wrapper.advance_rollout(state, r)
        rollout_logits.append(out.logits[pos].clone())
        nxt = state.tokens.clone()
        nxt[pos] = out.logits[pos].argmax(-1)
        commit = torch.zeros(5, dtype=torch.bool)
        commit[pos] = True
        wrapper.commit_rollout(state, commit, nxt)

    batch_logits, _ = wrapper.forward_exact_prefixes_differentiable(
        ctx, torch.stack(tok_list), torch.stack(proc_list), delta_h_struct=dh_param
    )
    for b, pos in enumerate(pos_list):
        assert torch.allclose(batch_logits[b, pos], rollout_logits[b], atol=1e-6)
    loss = batch_logits[:, :, 0].sum()
    loss.backward()
    assert dh_param.grad is not None and torch.isfinite(dh_param.grad).all()
    assert dh_param.grad.abs().sum() > 0


def test_rigid_transform_invariance_and_causal_leakage_contracts():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_library()
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    t = torch.tensor([11.3, -7.2, 4.8])
    p_rot = rigid_transform(protein, q, t)
    r_rot = rigid_transform(rna, q, t)

    p_env1, r_env1, _, _ = encode_interface_env(protein, rna)
    p_env2, r_env2, _, _ = encode_interface_env(p_rot, r_rot)
    assert torch.allclose(p_env1, p_env2, atol=1e-4)
    assert torch.allclose(r_env1, r_env2, atol=1e-4)

    # Causal partner token test: partner j=0 decoded (rank 0 < target rank 2),
    # partner j=1 & j=2 future undecoded (ranks 3, 4 > target rank 2)
    p_ranks = torch.tensor([1, 2, 5, 6])
    r_ranks = torch.tensor([0, 3, 4])
    r_fixed = torch.zeros(3, dtype=torch.bool)
    r_design = torch.ones(3, dtype=torch.bool)
    r_vis = torch.ones(3, dtype=torch.bool)
    r_tok_a = torch.tensor([2, 0, 1])
    r_tok_b = torch.tensor([2, 3, 2])  # Mutate ONLY future ranks 3 and 4!
    r_tok_c = torch.tensor([0, 0, 1])  # Mutate earlier rank 0!

    fa, _ = compute_causal_candidate_physics(
        protein, rna, "protein", lib,
        target_rank=p_ranks, partner_tokens=r_tok_a,
        partner_fixed=r_fixed, partner_design=r_design,
        partner_visible=r_vis, partner_rank=r_ranks,
    )
    fb, _ = compute_causal_candidate_physics(
        protein, rna, "protein", lib,
        target_rank=p_ranks, partner_tokens=r_tok_b,
        partner_fixed=r_fixed, partner_design=r_design,
        partner_visible=r_vis, partner_rank=r_ranks,
    )
    fc, _ = compute_causal_candidate_physics(
        protein, rna, "protein", lib,
        target_rank=p_ranks, partner_tokens=r_tok_c,
        partner_fixed=r_fixed, partner_design=r_design,
        partner_visible=r_vis, partner_rank=r_ranks,
    )
    # Sites 0, 1 (ranks 1, 2) MUST be bitwise invariant to future ranks 3, 4!
    assert torch.equal(fa[:2], fb[:2])
    # Sites 0, 1 (ranks 1, 2 > rank 0) MUST respond to earlier decoded rank 0!
    assert not torch.allclose(fa[:2], fc[:2])

    # Rigid invariance of candidate physics
    fa_rot, _ = compute_causal_candidate_physics(
        p_rot, r_rot, "protein", lib,
        target_rank=p_ranks, partner_tokens=r_tok_a,
        partner_fixed=r_fixed, partner_design=r_design,
        partner_visible=r_vis, partner_rank=r_ranks,
    )
    assert torch.allclose(fa, fa_rot, atol=1e-4)


def test_zero_init_deep_phys_matches_direct_prior_rollout():
    protein, rna = _rich_synthetic_complex()
    lib = _dummy_library()
    pw, p_ctx = _make_mock_wrapper(vocab=20, n=4, hidden=16, seed=11)
    rw, r_ctx = _make_mock_wrapper(vocab=4, n=3, hidden=16, seed=19)
    model = DeepPhysBilateralAdapter(lib, hidden_dim=16)

    batch = {
        "protein_wrapper": pw, "rna_wrapper": rw,
        "protein_context": p_ctx, "rna_context": r_ctx,
        "protein_target": torch.tensor([3, 8, 1, 14]),
        "rna_target": torch.tensor([2, 0, 3]),
        "protein_design": torch.ones(4, dtype=torch.bool),
        "rna_design": torch.ones(3, dtype=torch.bool),
        "protein_visible": torch.zeros(4, dtype=torch.bool),
        "rna_visible": torch.zeros(3, dtype=torch.bool),
        "protein_rank": torch.tensor([0, 2, 4, 6]),
        "rna_rank": torch.tensor([1, 3, 5]),
        "graph": SimpleNamespace(),
    }
    ref = generate_autoregressive(_DirectPrior(), batch, temperature=0.0)
    got = generate_deep_phys_autoregressive(
        model, batch, protein_poly=protein, rna_poly=rna, temperature=0.0
    )
    assert torch.equal(ref.protein_sequence, got.protein_sequence)
    assert torch.equal(ref.rna_sequence, got.rna_sequence)
    assert torch.allclose(ref.protein_step_logits, got.protein_step_logits, atol=1e-6)
    assert torch.allclose(ref.rna_step_logits, got.rna_step_logits, atol=1e-6)
