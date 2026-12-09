import torch

from prmpnn_benchmark.v3_inference import (beam_search_interface_causal,
                                           generate_interface_first)


def test_joint_pair_expansion_can_rescue_compatible_tokens() -> None:
    # Unary optima are (protein=0, RNA=0), but the pair factor makes (1,1)
    # globally optimal. A one-sided top-k expansion cannot discover it.
    def step(p, r, pf, rf, pr, rr):
        j = torch.zeros(1, 20, 4)
        j[0, 1, 1] = 12.0
        return {
            "protein_logits": torch.tensor([[3.0, 2.0] + [-20.0] * 18]),
            "rna_logits": torch.tensor([[3.0, 2.0, -20.0, -20.0]]),
            "pair_edge_index": torch.tensor([[0], [0]]),
            "j_raw": j,
        }
    candidates = beam_search_interface_causal(
        step, torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long),
        torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
        torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool),
        beam_size=1, candidates_per_site=1, pair_weight=1.0)
    assert int(candidates[0].protein_tokens[0]) == 1
    assert int(candidates[0].rna_tokens[0]) == 1


def test_iterative_refinement_revisits_both_polymers() -> None:
    def step(p, r, pf, rf, pr, rr):
        return {"protein_logits": torch.nn.functional.one_hot(
                    torch.tensor([2]), 20).float() * 5,
                "rna_logits": torch.nn.functional.one_hot(
                    torch.tensor([3]), 4).float() * 5,
                "pair_edge_index": torch.tensor([[0], [0]]),
                "j_raw": torch.zeros(1, 20, 4)}
    result = generate_interface_first(
        step, torch.tensor([0]), torch.tensor([0]),
        torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
        torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long),
        refinement_sweeps=1)
    refined = [row for row in result.trace if row["stage"] == "refinement_1"]
    assert {row["side"] for row in refined} == {"protein", "rna"}


def test_interface_tokens_are_frozen_during_shell_completion():
    calls = []

    def step(p, r, pf, rf):
        calls.append((p.clone(), r.clone(), pf.clone(), rf.clone()))
        p_logits = torch.zeros(3, 20); r_logits = torch.zeros(2, 4)
        p_logits[:, 2] = 3; r_logits[:, 1] = 3
        pair = torch.zeros(1, 20, 4); pair[0, 5, 3] = 20
        return {"protein_logits": p_logits, "rna_logits": r_logits,
                "pair_edge_index": torch.tensor([[0], [0]]), "j_raw": pair}

    result = generate_interface_first(
        step, torch.tensor([9, 9, 9]), torch.tensor([2, 2]),
        torch.ones(3, dtype=torch.bool), torch.ones(2, dtype=torch.bool),
        torch.tensor([0, 1, 4]), torch.tensor([0, 2]),
        beam_size=20, candidates_per_site=20)
    assert result.protein_sequence[0] == 5
    assert result.rna_sequence[0] == 3
    assert any(call[0][0] == 5 and call[1][0] == 3 for call in calls)
    assert any(bool(call[2][0]) and bool(call[3][0]) for call in calls)


def test_interface_beam_recomputes_later_logits_from_partial_partner_history():
    seen = []

    def step(p, r, pf, rf):
        seen.append((p.clone(), r.clone(), pf.clone(), rf.clone()))
        p_logits = torch.zeros(1, 20)
        r_logits = torch.zeros(1, 4)
        # The second side can only prefer amino acid 7 after base 3 has been
        # selected, which a one-shot initial beam cannot observe.
        r_logits[0, 3] = 4
        p_logits[0, 7] = 4 if bool(r[0] == 3) else -4
        return {"protein_logits": p_logits, "rna_logits": r_logits,
                "pair_edge_index": torch.empty((2, 0), dtype=torch.long),
                "j_raw": torch.empty((0, 20, 4))}

    result = generate_interface_first(
        step, torch.tensor([0]), torch.tensor([0]),
        torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
        torch.tensor([0]), torch.tensor([0]), beam_size=2, candidates_per_site=2,
        pair_weight=0.0)
    assert result.protein_sequence.tolist() == [7]
    assert result.rna_sequence.tolist() == [3]
    assert any(bool(r[0] == 3) and bool(rf[0]) for _, r, _, rf in seen)


def test_interface_generation_passes_the_actual_interleaved_global_rank_to_step():
    observed = []

    def step(p, r, pf, rf, pr, rr):
        observed.append((pr.clone(), rr.clone()))
        return {
            "protein_logits": torch.zeros(2, 20),
            "rna_logits": torch.zeros(2, 4),
            "pair_edge_index": torch.tensor([[0, 1], [0, 1]]),
            "j_aggregate": torch.zeros(2, 20, 4),
            "protein_partner_distribution": torch.full((2, 20), 1 / 20),
            "rna_partner_distribution": torch.full((2, 4), 1 / 4),
        }

    generate_interface_first(
        step, torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long),
        torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long),
        beam_size=1, candidates_per_site=1)
    pr, rr = observed[0]
    assert sorted(torch.cat([pr, rr]).tolist()) == [0, 1, 2, 3]
    assert pr.tolist() != [0, 1] or rr.tolist() != [2, 3]


def test_multiple_interface_candidates_are_completed_before_final_selection():
    def step(p, r, pf, rf, pr, rr):
        p_logits = torch.zeros(2, 20)
        r_logits = torch.zeros(1, 4)
        p_logits[0, :2] = torch.tensor([2.0, 1.9])
        # Candidate 1 receives a much better shell completion.
        p_logits[1, 5] = 8.0 if p[0] == 1 else 0.0
        return {"protein_logits": p_logits, "rna_logits": r_logits,
                "pair_edge_index": torch.empty((2, 0), dtype=torch.long),
                "j_aggregate": torch.empty((0, 20, 4))}

    result = generate_interface_first(
        step, torch.zeros(2, dtype=torch.long), torch.zeros(1, dtype=torch.long),
        torch.ones(2, dtype=torch.bool), torch.zeros(1, dtype=torch.bool),
        torch.tensor([0, 1]), torch.tensor([4]),
        beam_size=2, candidates_per_site=2, completion_candidates=2)
    assert result.protein_sequence[0] == 1
    assert result.protein_sequence[1] == 5
    assert result.trace[0]["n_interface_candidates_completed"] == 2


def test_interface_and_shell_scores_share_one_additive_scale():
    def step(p, r, pf, rf, pr, rr):
        p_logits = torch.zeros(2, 20)
        r_logits = torch.zeros(1, 4)
        return {"protein_logits": p_logits, "rna_logits": r_logits,
                "pair_edge_index": torch.empty((2, 0), dtype=torch.long),
                "j_aggregate": torch.empty((0, 20, 4))}

    result = generate_interface_first(
        step, torch.zeros(2, dtype=torch.long), torch.zeros(1, dtype=torch.long),
        torch.ones(2, dtype=torch.bool), torch.zeros(1, dtype=torch.bool),
        torch.tensor([0, 1]), torch.tensor([4]), beam_size=1,
        candidates_per_site=1, completion_candidates=1)
    expected = -2 * torch.log(torch.tensor(20.0))
    assert abs(result.trace[0]["completed_sequence_score"] - float(expected)) < 1e-5


def test_interface_beam_uses_expected_pair_replacement_not_duplicate_pair_score():
    def step(p, r, pf, rf, pr, rr):
        p_logits = torch.zeros(1, 20)
        r_logits = torch.zeros(1, 4)
        j = torch.zeros(1, 20, 4)
        j[0, 7, 3] = 4.0
        # Protein logit already contains E_q[J] = 1 for a uniform RNA proposal.
        p_logits[0, 7] = 1.0
        return {
            "protein_logits": p_logits, "rna_logits": r_logits,
            "pair_edge_index": torch.tensor([[0], [0]]),
            "j_aggregate": j,
            "protein_partner_distribution": torch.full((1, 20), 1 / 20),
            "rna_partner_distribution": torch.full((1, 4), 1 / 4),
        }

    result = beam_search_interface_causal(
        step, torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long),
        torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
        torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool),
        beam_size=20, candidates_per_site=20)
    # The completed factor contributes 4 total, not the 1 expected contribution
    # in logits plus another full 4.
    assert result[0].score <= 2.01
