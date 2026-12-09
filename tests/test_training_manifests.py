from pathlib import Path

from prmpnn_benchmark.training_manifests import validate_manifest_rows


def test_manifest_rows_require_one_source_and_split_per_complex():
    rows = [
        {"complex_id": "A", "split": "train", "structure_path": "/x/A.pdb"},
        {"complex_id": "B", "split": "val", "structure_path": "/x/B.pdb"},
    ]
    assert validate_manifest_rows(rows) == {"train": 1, "val": 1, "test": 0}


def test_manifest_rejects_duplicate_or_unknown_split():
    rows = [{"complex_id": "A", "split": "train", "structure_path": "/x/A.pdb"},
            {"complex_id": "A", "split": "val", "structure_path": "/x/A.pdb"}]
    try:
        validate_manifest_rows(rows)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate manifest row was accepted")


def test_manifest_rejects_missing_source():
    try:
        validate_manifest_rows([{"complex_id": "A", "split": "train", "structure_path": ""}])
    except ValueError as exc:
        assert "structure_path" in str(exc)
    else:
        raise AssertionError("missing source path was accepted")
