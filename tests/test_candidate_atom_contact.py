import torch

from prmpnn_benchmark.candidate_atom_contact import (
    KnownProteinCandidateHead, PairedProteinCandidateHead,
    fixed_protein_contact_features,
    fixed_protein_identity_context)
from prmpnn_benchmark.geometry import CrossGraph, FEATURE_DIM


def _case():
    coords = torch.zeros((1, 16, 3))
    coords[0, 10] = torch.tensor([-1., 1., 0.])
    coords[0, 13] = torch.tensor([-1., -1., 0.])
    mask = torch.zeros((1, 16), dtype=torch.bool)
    mask[0, [10, 13, 15]] = True
    rna = {"coords": coords, "atom_mask": mask}
    protein = [{"xyz": torch.tensor([[5.5, 0., 0.]]),
                "element": torch.tensor([1]), "valid": True}]
    graph = CrossGraph(torch.tensor([[0], [0]]),
                       torch.zeros((1, FEATURE_DIM)),
                       torch.tensor([6.]), torch.ones(1, dtype=torch.bool),
                       torch.ones(1, dtype=torch.bool), 1, 1)
    templates = {a: (torch.tensor([[3., 0., 0.], [3., 1., 0.]]),
                     torch.tensor([0, 1])) for a in range(4)}
    return rna, protein, graph, templates


def test_fixed_partner_atoms_affect_candidate_scores_and_unknown_atoms_do_not():
    rna, protein, graph, templates = _case()
    known = fixed_protein_contact_features(
        rna, protein, graph, torch.tensor([True]), templates)
    assert known.shape == (1, 4, 24) and known.abs().sum() > 0
    changed = [{**protein[0], "xyz": torch.tensor([[9., 0., 0.]])}]
    moved = fixed_protein_contact_features(
        rna, changed, graph, torch.tensor([True]), templates)
    assert not torch.equal(known, moved)
    unknown = fixed_protein_contact_features(
        rna, protein, graph, torch.tensor([False]), templates)
    assert not unknown.any()


def test_fixed_partner_contact_features_are_rigid_transform_invariant():
    rna, protein, graph, templates = _case()
    expected = fixed_protein_contact_features(
        rna, protein, graph, torch.tensor([True]), templates)
    rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    translation = torch.tensor([5., -3., 2.])
    rotated = {"coords": rna["coords"] @ rotation.T + translation,
               "atom_mask": rna["atom_mask"]}
    new_atoms = [{**protein[0],
                  "xyz": protein[0]["xyz"] @ rotation.T + translation}]
    actual = fixed_protein_contact_features(
        rotated, new_atoms, graph, torch.tensor([True]), templates)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


def test_fixed_protein_chemistry_changes_candidate_specific_contact_features():
    rna, protein, graph, templates = _case()
    serine = [{**protein[0], "element": torch.tensor([2]),
               "names": ["OG"], "token": 15}]
    alanine = [{**protein[0], "element": torch.tensor([2]),
                "names": ["O"], "token": 0}]
    s = fixed_protein_contact_features(
        rna, serine, graph, torch.tensor([True]), templates,
        partner_atom_policy="roles")
    a = fixed_protein_contact_features(
        rna, alanine, graph, torch.tensor([True]), templates,
        partner_atom_policy="roles")
    assert not torch.equal(s, a)
    # The identical coordinates of an unknown partner remain inaccessible.
    hidden = fixed_protein_contact_features(
        rna, serine, graph, torch.tensor([False]), templates,
        partner_atom_policy="roles")
    assert not hidden.any()


def test_candidate_head_starts_at_prior_and_masks_unknown_partner_identity():
    rna, protein, graph, templates = _case()
    contact = fixed_protein_contact_features(
        rna, protein, graph, torch.tensor([True]), templates)
    a = fixed_protein_identity_context(
        torch.tensor([0]), graph, torch.tensor([True]))
    c = fixed_protein_identity_context(
        torch.tensor([1]), graph, torch.tensor([True]))
    hidden_a = fixed_protein_identity_context(
        torch.tensor([0]), graph, torch.tensor([False]))
    hidden_c = fixed_protein_identity_context(
        torch.tensor([1]), graph, torch.tensor([False]))
    assert not torch.equal(a, c)
    assert torch.equal(hidden_a, hidden_c)
    head = KnownProteinCandidateHead()
    prior = torch.tensor([[0.1, -0.1, 0.2, 0.]])
    evidence = torch.tensor([True])
    assert torch.equal(head(prior, contact, a, evidence), prior)
    with torch.no_grad():
        head.network[-1].weight.fill_(0.1)
    first = head(prior, contact, a, evidence)
    second = head(prior, contact, c, evidence)
    assert not torch.equal(first, second)
    assert torch.equal(head(prior, contact, a, torch.tensor([False])), prior)
    first.sum().backward()
    assert head.network[-1].weight.grad.abs().sum() > 0


def test_atom_contact_keeps_the_identity_of_its_actual_partner():
    rna, protein, graph, templates = _case()
    fixed = torch.tensor([True])
    first = [{**protein[0], "token": 0}]
    swapped = [{**protein[0], "token": 1}]
    uncoupled_first = fixed_protein_contact_features(
        rna, first, graph, fixed, templates,
        partner_atom_policy="element")
    uncoupled_swapped = fixed_protein_contact_features(
        rna, swapped, graph, fixed, templates,
        partner_atom_policy="element")
    assert torch.equal(uncoupled_first, uncoupled_swapped)
    paired_first = fixed_protein_contact_features(
        rna, first, graph, fixed, templates,
        partner_atom_policy="element", couple_partner_identity=True)
    paired_swapped = fixed_protein_contact_features(
        rna, swapped, graph, fixed, templates,
        partner_atom_policy="element", couple_partner_identity=True)
    assert paired_first.shape == (graph.n_rna, 4, 24, 20)
    assert not torch.equal(paired_first, paired_swapped)
    torch.testing.assert_close(paired_first.sum(-1), uncoupled_first)
    assert not fixed_protein_contact_features(
        rna, first, graph, torch.tensor([False]), templates,
        couple_partner_identity=True).any()


def test_paired_head_consumes_correspondence_and_starts_at_prior():
    rna, protein, graph, templates = _case()
    first = [{**protein[0], "token": 0}]
    second = [{**protein[0], "token": 1}]
    a = fixed_protein_contact_features(
        rna, first, graph, torch.tensor([True]), templates,
        couple_partner_identity=True)
    b = fixed_protein_contact_features(
        rna, second, graph, torch.tensor([True]), templates,
        couple_partner_identity=True)
    identity = fixed_protein_identity_context(
        torch.tensor([0]), graph, torch.tensor([True]))
    head = PairedProteinCandidateHead()
    prior = torch.tensor([[0.1, -0.1, 0.2, 0.]])
    assert torch.equal(head(prior, a, identity, torch.tensor([True])), prior)
    with torch.no_grad():
        head.network[-1].weight.fill_(0.1)
    assert not torch.equal(
        head(prior, a, identity, torch.tensor([True])),
        head(prior, b, identity, torch.tensor([True])))
    assert torch.equal(
        head(prior, a, identity, torch.tensor([False])), prior)
    head(prior, a, identity, torch.tensor([True])).sum().backward()
    assert head.network[-1].weight.grad.abs().sum() > 0
