from __future__ import annotations

import pytest

from prmpnn_benchmark.audit import audit_split_membership
from prmpnn_benchmark.registry import active_baselines, deprecated_baselines


def test_split_audit_detects_cross_split_duplicate() -> None:
    report = audit_split_membership({"train":["A","B"], "val":["C"], "test":["B"]})
    assert report["counts"] == {"train":2, "val":1, "test":1}
    assert report["cross_split_duplicates"] == {"B":["test","train"]}


def test_split_audit_requires_all_three_splits() -> None:
    with pytest.raises(ValueError):
        audit_split_membership({"train":[], "val":[]})


def test_unclear_retrained_baselines_are_never_active() -> None:
    active_ids = {x["baseline_id"] for x in active_baselines()}
    deprecated_ids = {x["baseline_id"] for x in deprecated_baselines()}
    assert "ligandmpnn_retrained_same_data" not in active_ids
    assert "na_mpnn_retrained_same_data" not in active_ids
    assert deprecated_ids == {"ligandmpnn_retrained_same_data", "na_mpnn_retrained_same_data"}
    assert all(x["status"] == "EXCLUDED_USER_POLICY" for x in deprecated_baselines())

