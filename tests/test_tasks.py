from __future__ import annotations

import pytest
import torch

from prmpnn_benchmark.tasks import (
    TaskSpec,
    make_design_masks,
    make_global_decode_ranks,
    make_paired_hierarchical_decode_ranks,
    partner_visibility,
    make_trajectory_visibility,
)


def test_paired_hierarchical_ranks_share_rank_only_across_contact() -> None:
    pd = torch.tensor([True, True, True])
    rd = torch.tensor([True, True])
    ps = torch.tensor([0, 0, 1])
    rs = torch.tensor([0, 0])
    edges = torch.tensor([[0, 1], [1, 0]])
    pr, rr = make_paired_hierarchical_decode_ranks(pd, rd, ps, rs, edges, seed=7)
    assert pr[0] == rr[1]
    assert pr[1] == rr[0]
    assert pr[0] != pr[1]
    assert pr[2] > max(int(pr[0]), int(pr[1]))


def test_paired_hierarchical_ranks_preserve_safe_one_to_many_contact_hubs() -> None:
    pd = torch.tensor([True, True])
    rd = torch.tensor([True, True])
    ps = torch.tensor([0, 1])
    rs = torch.tensor([0, 0])
    edges = torch.tensor([[0, 0], [0, 1]])
    pr, rr = make_paired_hierarchical_decode_ranks(pd, rd, ps, rs, edges, seed=3)
    assert pr[0] == rr[0]
    assert rr[1] > pr[0]
    assert pr[1] > rr[1]


@pytest.mark.parametrize("condition", ["geometry_only", "partial_partner", "known_partner"])
def test_joint_task_accepts_declared_partner_information_states(condition: str) -> None:
    TaskSpec(task_type="joint", partner_condition=condition,
             atom_policy="safe_only", mask_mode="global",
             decode_policy="protein_first")


def test_unimplemented_full_atom_policy_fails_closed() -> None:
    with pytest.raises(ValueError, match="invalid atom_policy"):
        TaskSpec(task_type="protein_only", partner_condition="known_partner",
                 atom_policy="known_partner_full_context", mask_mode="global",
                 decode_policy="protein_first")


def test_mask_generation_is_deterministic_and_side_correct() -> None:
    a = make_design_masks(10, 8, "protein_only", "scattered", seed=7)
    b = make_design_masks(10, 8, "protein_only", "scattered", seed=7)
    assert torch.equal(a[0], b[0])
    assert torch.equal(a[1], b[1])
    assert a[0].any()
    assert not a[1].any()


def test_contiguous_mask_never_crosses_concatenated_chain_boundary() -> None:
    protein_chains = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1])
    rna_chains = torch.tensor([0, 0, 1, 1, 1, 1])
    for seed in range(50):
        p, r = make_design_masks(8, 6, "joint", "contiguous", seed,
                                 protein_chains, rna_chains)
        assert len(torch.unique(protein_chains[p])) == 1
        assert len(torch.unique(rna_chains[r])) == 1


def test_interface_region_uses_exact_audited_masks() -> None:
    p_interface = torch.tensor([False, True, True, False])
    r_interface = torch.tensor([True, False, True])
    p, r = make_design_masks(4, 3, "joint", "interface_region", 9,
                             protein_interface_mask=p_interface,
                             rna_interface_mask=r_interface)
    assert torch.equal(p, p_interface)
    assert torch.equal(r, r_interface)


def test_interface_region_requires_masks() -> None:
    with pytest.raises(ValueError, match="requires audited interface masks"):
        make_design_masks(4, 3, "joint", "interface_region", 9)


def test_interface_block_is_chain_local_and_not_the_full_region() -> None:
    p_interface = torch.tensor([False, True, True, True, False, True])
    r_interface = torch.tensor([True, True, False, True, True])
    p_chains = torch.tensor([0, 0, 0, 0, 1, 1])
    r_chains = torch.tensor([0, 0, 1, 1, 1])
    p, r = make_design_masks(6, 5, "joint", "interface_block", 13,
                             p_chains, r_chains, p_interface, r_interface)
    assert p.any() and r.any()
    assert not torch.equal(p, p_interface)
    assert len(torch.unique(p_chains[p])) == 1
    assert len(torch.unique(r_chains[r])) == 1
    p_positions = torch.where(p)[0]
    r_positions = torch.where(r)[0]
    assert len(p_positions) == 1 or torch.all(p_positions[1:] == p_positions[:-1] + 1)
    assert len(r_positions) == 1 or torch.all(r_positions[1:] == r_positions[:-1] + 1)


@pytest.mark.parametrize("policy", ["protein_first", "rna_first", "joint_random", "alternating"])
def test_global_decode_ranks_are_unique(policy: str) -> None:
    pd = torch.tensor([True, False, True, True])
    rd = torch.tensor([True, True, False])
    pr, rr = make_global_decode_ranks(pd, rd, policy, seed=11)
    values = torch.cat([pr[pd], rr[rd]])
    assert sorted(values.tolist()) == list(range(len(values)))
    assert torch.equal(pr[~pd], torch.full_like(pr[~pd], -1))
    assert torch.equal(rr[~rd], torch.full_like(rr[~rd], -1))


def test_reverse_decode_reverses_each_polymer_without_changing_side_priority() -> None:
    pd = torch.ones(3, dtype=torch.bool)
    rd = torch.ones(2, dtype=torch.bool)
    pf, rf = make_global_decode_ranks(pd, rd, "protein_first", seed=1)
    pr, rr = make_global_decode_ranks(pd, rd, "protein_first_reverse", seed=1)
    assert pf.tolist() == [0, 1, 2] and rf.tolist() == [3, 4]
    assert pr.tolist() == [2, 1, 0] and rr.tolist() == [4, 3]


def test_partner_visibility_obeys_fixed_and_strictly_earlier_rank() -> None:
    target_rank = torch.tensor([0, 3])
    partner_rank = torch.tensor([1, 2, -1])
    partner_fixed = torch.tensor([False, False, True])
    visible = partner_visibility(target_rank, partner_rank, partner_fixed)
    assert visible.tolist() == [[False, False, True], [True, True, True]]


def test_shell_completion_does_not_silently_fall_back_to_global() -> None:
    with pytest.raises(ValueError, match="active RNA side"):
        make_design_masks(3, 2, "joint", "shell_completion", 7,
                          protein_shell=torch.tensor([0, 1, 2]),
                          rna_shell=torch.tensor([0, 0]))


def test_interface_block_keeps_non_design_native_sequence_fixed_visible():
    design = torch.tensor([True, True, False, False])
    shell = torch.tensor([0, 0, 1, 4])
    visible = make_trajectory_visibility("interface_block", design, shell)
    assert visible.tolist() == [False, False, True, True]


def test_shell_completion_sees_only_completed_interface_and_earlier_shells():
    design = torch.tensor([False, False, True, False, False])
    shell = torch.tensor([0, 1, 2, 3, 4])
    visible = make_trajectory_visibility("shell_completion", design, shell)
    assert visible.tolist() == [True, True, False, False, False]


def test_shell_completion_inactive_partner_has_no_accidental_native_visibility():
    visible = make_trajectory_visibility(
        "shell_completion", torch.zeros(3, dtype=torch.bool),
        torch.tensor([0, 1, 2]))
    assert not visible.any()

