from __future__ import annotations

from collections import Counter
from collections.abc import Iterable


def validate_manifest_rows(rows: Iterable[dict]) -> dict[str, int]:
    seen: set[str] = set()
    counts = Counter({"train": 0, "val": 0, "test": 0})
    for row in rows:
        complex_id = str(row.get("complex_id", ""))
        split = str(row.get("split", ""))
        source = str(row.get("structure_path", ""))
        if not complex_id or complex_id in seen:
            raise ValueError(f"duplicate or empty complex_id: {complex_id}")
        if split not in counts:
            raise ValueError(f"unknown split: {split}")
        if not source:
            raise ValueError(f"missing structure_path for {complex_id}")
        seen.add(complex_id)
        counts[split] += 1
    return dict(counts)
