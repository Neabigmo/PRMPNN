import torch

from prmpnn_benchmark.compact_edge import CompactDirectionalHead
from prmpnn_benchmark.geometry import CrossGraph, FEATURE_DIM
from prmpnn_benchmark.reciprocal_chemistry import ReciprocalChemistryAdapter
from prmpnn_benchmark.normalized_geometry import NormalizedGeometryHead
from scripts.train_edge_residual import _component_holdout, _side_loss, _promotable


def _call(head, token, visible, distance=6.0):
    return head(
        torch.zeros(1, 20), torch.zeros(1, 4), torch.zeros(1, 4),
        torch.tensor([token]), torch.tensor([False]), torch.tensor([visible]),
        torch.tensor([3]), torch.tensor([2]), torch.tensor([0]),
        torch.tensor([0]), torch.zeros(1, FEATURE_DIM),
        torch.tensor([distance]))


def test_identity_zero_without_edges_and_future_tokens_hidden():
    head = CompactDirectionalHead(20, 4, 12, 2)
    with torch.no_grad():
        head.identity.weight[0, 0] = 1
        head.identity.weight[0, 5] = -1
    prior, covered = _call(head, 0, False)
    other, _ = _call(head, 1, False)
    assert covered.item() and torch.equal(prior, other)
    visible, _ = _call(head, 0, True)
    different, _ = _call(head, 1, True)
    assert not torch.equal(visible, different)
    distant, distant_covered = _call(head, 0, True, 13)
    assert not distant_covered.item()
    assert torch.equal(distant, torch.zeros_like(distant))


def test_compact_head_starts_at_prior_and_optimizes_both_directions():
    head = CompactDirectionalHead(20, 4, 12, 2)
    delta, evidence = _call(head, 0, True)
    assert evidence.item() and torch.equal(delta, torch.zeros_like(delta))
    loss = torch.nn.functional.cross_entropy(delta, torch.tensor([2]))
    loss.backward()
    assert head.geometry.weight.grad.abs().sum() > 0
    assert head.identity.weight.grad.abs().sum() > 0


def test_train_component_holdout_excludes_entire_component(tmp_path):
    manifest = tmp_path / "component_manifest.csv"
    manifest.write_text(
        "component_id,complex_id,split\n"
        "1,a,train\n1,b,train\n2,c,train\n3,d,train\n9,x,val\n")
    rows = [{"complex_id": key} for key in "abcd"]
    fit, held, components = _component_holdout(rows, manifest, 1, 13)
    fit_ids = {item["complex_id"] for item in fit}
    held_id = held[0]["complex_id"]
    assert len(held) == 1 and len(components) == 1
    assert held_id not in fit_ids
    if held_id in {"a", "b"}:
        assert {"a", "b"}.isdisjoint(fit_ids)


def test_covered_loss_ignores_unreachable_prior_errors():
    prior = torch.tensor([[0., 1.], [1., 0.]])
    delta = torch.tensor([[0.5, -0.5], [0., 0.]], requires_grad=True)
    out = {"protein_logits": prior + delta, "protein_delta": delta,
           "protein_evidence_mask": torch.tensor([True, False])}
    batch = {"protein_design": torch.ones(2, dtype=torch.bool),
             "protein_prior_logits": prior, "protein_target": torch.tensor([0, 1])}
    original = _side_loss(out, batch, "protein", 2., 0.01, scope="covered")
    batch["protein_target"][1] = 0
    unchanged = _side_loss(out, batch, "protein", 2., 0.01, scope="covered")
    assert torch.equal(original["loss"], unchanged["loss"])
    original["loss"].backward()
    assert torch.equal(delta.grad[1], torch.zeros_like(delta.grad[1]))


def test_bilateral_checkpoint_promotion_rejects_one_sided_gain():
    report = {"protein": {"macro_delta_pp": 0.5, "repairs": 12,
                           "regressions": 5, "n_conditions": 40},
              "rna": {"macro_delta_pp": -0.2, "repairs": 1,
                      "regressions": 3, "n_conditions": 40},
              "failures": []}
    assert not _promotable(report)
    report["rna"].update(macro_delta_pp=0.3, repairs=4)
    assert _promotable(report)
    report["failures"].append("undefined")
    assert not _promotable(report)


def test_reciprocal_candidate_energy_is_causal_and_shared():
    model = ReciprocalChemistryAdapter(4, 4, FEATURE_DIM)
    graph = CrossGraph(torch.tensor([[0], [0]]), torch.zeros(1, FEATURE_DIM),
                       torch.tensor([6.]), torch.ones(1, dtype=torch.bool),
                       torch.ones(1, dtype=torch.bool), 1, 1)
    kwargs = dict(
        protein_prior_logits=torch.zeros(1, 20),
        rna_prior_logits=torch.zeros(1, 4),
        protein_decode=torch.zeros(1, 4), rna_decode=torch.zeros(1, 4),
        protein_struct=torch.zeros(1, 4), rna_struct=torch.zeros(1, 4),
        protein_tokens=torch.tensor([0]), rna_tokens=torch.tensor([0]),
        protein_visible=torch.tensor([False]), rna_visible=torch.tensor([False]),
        protein_rank=torch.tensor([0]), rna_rank=torch.tensor([1]), graph=graph)
    original = model(**kwargs)
    assert not original["protein_delta"].any()
    assert not original["rna_delta"].any()
    with torch.no_grad():
        model.pair_kernel[4, 2, 0] = 1.
    future = model(**kwargs)
    changed_future = model(**{**kwargs, "rna_tokens": torch.tensor([3])})
    assert torch.equal(future["protein_logits"], changed_future["protein_logits"])
    known = {**kwargs, "rna_visible": torch.tensor([True]),
             "rna_fixed": torch.tensor([True])}
    a = model(**known)
    u = model(**{**known, "rna_tokens": torch.tensor([3])})
    assert not torch.equal(a["protein_logits"], u["protein_logits"])
    model.zero_grad()
    a["protein_logits"][0, 0].backward()
    assert model.pair_kernel.grad.abs().sum() > 0


def test_deployable_probe_uses_only_geometry_not_future_identity():
    head = NormalizedGeometryHead(20, 8., 2.)
    checkpoint = {
        "id_features": False, "bound": 2.,
        "mean": torch.zeros(31), "std": torch.ones(31),
        "weight": torch.zeros(20, 31), "bias": torch.zeros(20)}
    checkpoint["weight"][0, 20] = 0.2  # first radial feature
    head.load_probe(checkpoint)
    a, covered = _call(head, 0, False)
    future_changed, _ = _call(head, 3, False)
    known_first, _ = _call(head, 0, True)
    known_changed, _ = _call(head, 3, True)
    assert covered.item() and a[0, 0] > 0
    assert torch.equal(a, future_changed)
    # This diagnostic head cannot learn partner-specific chemistry, even
    # when the partner token is legally fixed and visible.
    assert torch.equal(known_first, known_changed)
    full_atoms = torch.zeros(1, FEATURE_DIM)
    full_atoms[0, -1] = 1.
    changed_full, _ = head(
        torch.zeros(1, 20), torch.zeros(1, 4), torch.zeros(1, 4),
        torch.tensor([0]), torch.tensor([True]), torch.tensor([True]),
        torch.tensor([3]), torch.tensor([2]), torch.tensor([0]),
        torch.tensor([0]), full_atoms, torch.tensor([6.]))
    assert torch.equal(known_first, changed_full)
    distant, evidence = _call(head, 0, True, 13.)
    assert not evidence.item() and not distant.any()
