import torch
from types import SimpleNamespace

from prmpnn_benchmark.bilateral_pair_v1 import BilateralPairV1
from prmpnn_benchmark.geometry import build_safe_graph
from scripts.train_bilateral_pair_v1 import _compact


def _inputs(synthetic_complex):
    p, r = synthetic_complex
    pd = torch.ones(len(p["coords"]), dtype=torch.bool)
    rd = torch.ones(len(r["coords"]), dtype=torch.bool)
    graph = build_safe_graph(
        p, r, pd, rd, include_pair_candidate_geometry=True)
    assert len(graph.distances) > 0
    return {
        "protein_prior_logits": torch.randn(len(pd), 20),
        "rna_prior_logits": torch.randn(len(rd), 4),
        "protein_structure_only_logits": torch.randn(len(pd), 20),
        "rna_structure_only_logits": torch.randn(len(rd), 4),
        "protein_tokens": torch.tensor([0, 1, 2, 3]),
        "rna_tokens": torch.tensor([0, 1, 2]),
        "protein_visible": torch.tensor([True, False, False, False]),
        "rna_visible": torch.zeros(len(rd), dtype=torch.bool),
        "protein_fixed": torch.zeros(len(pd), dtype=torch.bool),
        "rna_fixed": torch.zeros(len(rd), dtype=torch.bool),
        "protein_design": pd, "rna_design": rd,
        "protein_rank": torch.tensor([0, 2, 4, 6]),
        "rna_rank": torch.tensor([1, 3, 5]),
        "graph": graph,
    }


def test_fresh_pair_is_bilateral_and_prior_exact_at_initialization(synthetic_complex):
    torch.manual_seed(11)
    model = BilateralPairV1()
    inputs = _inputs(synthetic_complex)
    outputs = model(**inputs)
    assert torch.equal(outputs["protein_logits"], inputs["protein_prior_logits"])
    assert torch.equal(outputs["rna_logits"], inputs["rna_prior_logits"])
    (outputs["protein_logits"].square().sum() +
     outputs["rna_logits"].square().sum()).backward()
    assert model.pair_network[-1].weight.grad.abs().sum() > 0


def test_future_partner_native_tokens_do_not_enter_either_direction(synthetic_complex):
    torch.manual_seed(12)
    inputs = _inputs(synthetic_complex)
    model = BilateralPairV1()
    with torch.no_grad():
        model.pair_network[-1].weight.normal_(0, 0.1)
    initial = model(**inputs)
    changed = dict(inputs)
    changed["rna_tokens"] = inputs["rna_tokens"].clone()
    changed["rna_tokens"][:] = torch.tensor([3, 2, 1])
    changed["protein_tokens"] = inputs["protein_tokens"].clone()
    changed["protein_tokens"][1:] = torch.tensor([18, 17, 16])
    future = model(**changed)
    torch.testing.assert_close(initial["protein_logits"][0],
                               future["protein_logits"][0])
    torch.testing.assert_close(initial["rna_logits"][0],
                               future["rna_logits"][0])
    # The preceding Protein rank-0 token is a legal RNA rank-1 partner.
    changed["protein_tokens"][0] = 19
    history = model(**changed)
    assert not torch.equal(history["rna_logits"][0],
                           future["rna_logits"][0])
    # Turning off partner identity leaves the structural proposal in place.
    neutral = model(**changed, ablate_partner_identity=True)
    neutral_future = model(**inputs, ablate_partner_identity=True)
    torch.testing.assert_close(neutral["rna_logits"][0],
                               neutral_future["rna_logits"][0])


def test_fixed_partner_identity_is_legal_but_future_full_atoms_are_not(synthetic_complex):
    torch.manual_seed(13)
    model = BilateralPairV1()
    with torch.no_grad():
        model.pair_network[-1].weight.normal_(0, 0.1)
    inputs = _inputs(synthetic_complex)
    fixed = dict(inputs, rna_fixed=torch.ones_like(inputs["rna_fixed"]),
                 rna_visible=torch.ones_like(inputs["rna_visible"]),
                 rna_design=torch.zeros_like(inputs["rna_design"]))
    altered = dict(fixed, rna_tokens=(inputs["rna_tokens"] + 1) % 4)
    assert not torch.equal(model(**fixed)["protein_logits"][0],
                           model(**altered)["protein_logits"][0])
    # No pairs means there is no model correction, even with partner identity.
    empty = dict(fixed, graph=inputs["graph"].subset(
        torch.zeros(len(inputs["graph"].distances), dtype=torch.bool)))
    result = model(**empty)
    assert torch.equal(result["protein_logits"], inputs["protein_prior_logits"])
    assert torch.equal(result["rna_logits"], inputs["rna_prior_logits"])


def test_completed_trajectory_cache_replays_causal_prefix(synthetic_complex):
    torch.manual_seed(14)
    model = BilateralPairV1()
    with torch.no_grad():
        model.pair_network[-1].weight.normal_(0, 0.1)
    inputs = _inputs(synthetic_complex)
    batch = dict(inputs, protein_target=inputs["protein_tokens"].clone(),
                 rna_target=inputs["rna_tokens"].clone())
    batch["protein_visible"] = torch.zeros_like(inputs["protein_design"])
    baseline = SimpleNamespace(
        protein_sequence=inputs["protein_tokens"].clone(),
        rna_sequence=inputs["rna_tokens"].clone(),
        protein_prior_step_logits=inputs["protein_prior_logits"].clone(),
        rna_prior_step_logits=inputs["rna_prior_logits"].clone())
    record = _compact(batch, baseline, "component", "joint", "complex")
    assert record["protein_visible"].all() and record["rna_visible"].all()
    assert not record["protein_fixed"].any()
    assert not record["rna_fixed"].any()
    full = model(**record)
    for rank in range(7):
        prefix = dict(record)
        for side, vocab in (("protein", 20), ("rna", 4)):
            old = record[f"{side}_rank"] < rank
            prefix[f"{side}_visible"] = old
            tokens = record[f"{side}_tokens"].clone()
            tokens[~old] = (tokens[~old] + 1) % vocab
            prefix[f"{side}_tokens"] = tokens
        step = model(**prefix)
        if rank % 2 == 0:
            pos = rank // 2
            torch.testing.assert_close(
                step["protein_logits"][pos], full["protein_logits"][pos])
        else:
            pos = rank // 2
            torch.testing.assert_close(
                step["rna_logits"][pos], full["rna_logits"][pos])
