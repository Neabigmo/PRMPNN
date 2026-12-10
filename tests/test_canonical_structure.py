import numpy as np
import torch

from evaluation.canonical_structure import (
    apply_canonical_protein_mapping,
    build_canonical_protein_mapping,
)


def _payload():
    coords = torch.zeros((5, 16, 3))
    coords[:, 1] = torch.tensor([
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
        [10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [12.0, 0.0, 0.0],
    ])
    return {"sample": {
        "p_seq": torch.tensor([0, 1, 2, 3, 4]),
        "protein": {
            "coords": coords,
            "atom_mask": torch.ones((5, 16), dtype=torch.bool),
            "chain_labels": torch.tensor([0, 0, 1, 1, 1]),
        },
    }}


def test_mapping_drops_extra_chain_and_preserves_ligand_context():
    payload = _payload()
    # Parser order is intentionally different and contains an extra chain X.
    source_coords = torch.zeros((7, 4, 3))
    source_coords[:, 1] = torch.tensor([
        [99.0, 0.0, 0.0], [100.0, 0.0, 0.0],
        [10.0, 0.0, 0.0], [11.0, 0.0, 0.0], [12.0, 0.0, 0.0],
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
    ])
    parsed = {
        "X": source_coords,
        "mask": torch.ones(7, dtype=torch.int32),
        "R_idx": torch.arange(7),
        "chain_labels": torch.tensor([0, 0, 1, 1, 1, 2, 2], dtype=torch.int32),
        "chain_letters": np.array(["X", "X", "B", "B", "B", "A", "A"]),
        "S": torch.tensor([19, 19, 2, 3, 4, 0, 1], dtype=torch.int32),
        "xyz_37": torch.zeros((7, 37, 3)),
        "xyz_37_m": torch.ones((7, 37), dtype=torch.int32),
        "Y": torch.tensor([[7.0, 8.0, 9.0]]),
        "Y_t": torch.tensor([4], dtype=torch.int32),
        "Y_m": torch.tensor([1], dtype=torch.int32),
        "chain_list": ["X", "B", "A"],
    }
    mapping = build_canonical_protein_mapping(payload, parsed)
    assert [a.source_chain for a in mapping.assignments] == ["A", "B"]
    filtered = apply_canonical_protein_mapping(parsed, mapping)
    assert filtered["S"].tolist() == [0, 1, 2, 3, 4]
    assert filtered["Y"].tolist() == [[7.0, 8.0, 9.0]]
    assert filtered["chain_labels"].tolist() == [0, 0, 1, 1, 1]


def test_mapping_rejects_sequence_mismatch():
    payload = _payload()
    source_coords = payload["sample"]["protein"]["coords"][:, :4].clone()
    source_coords[4, 1, 0] += 0.1
    parsed = {
        "X": source_coords,
        "chain_letters": np.array(["A", "A", "B", "B", "B"]),
        "S": torch.tensor([0, 1, 2, 3, 9], dtype=torch.int32),
    }
    try:
        build_canonical_protein_mapping(payload, parsed)
    except ValueError as exc:
        assert "sequence mismatch" in str(exc)
    else:
        raise AssertionError("sequence mismatch must fail closed")


def test_mapping_inserts_parser_omitted_residue_from_payload():
    payload = _payload()
    source_coords = torch.zeros((4, 4, 3))
    source_coords[:, 1] = torch.tensor([
        [0.0, 0.0, 0.0], [10.0, 0.0, 0.0],
        [11.0, 0.0, 0.0], [12.0, 0.0, 0.0],
    ])
    parsed = {
        "X": source_coords,
        "S": torch.tensor([0, 2, 3, 4], dtype=torch.int32),
        "chain_letters": np.array(["A", "B", "B", "B"]),
    }
    mapping = build_canonical_protein_mapping(payload, parsed)
    assert mapping.source_index_map.tolist() == [0, -1, 1, 2, 3]
    filtered = apply_canonical_protein_mapping(parsed, mapping, payload)
    assert filtered["X"].shape[0] == 5
    assert filtered["S"].tolist() == [0, 1, 2, 3, 4]
