from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prmpnn_benchmark.training_manifests import validate_manifest_rows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


if __name__ == "__main__":
    root = Path("/root/autodl-tmp/pri/experiments/PRMPNN")
    split = json.loads((root / "data/split/splits.json").read_text())
    rows = []
    for split_name, ids in split.items():
        for complex_id in ids:
            payload_path = root / "data/complexes" / split_name / f"{complex_id}.pt"
            payload = torch.load(payload_path, map_location="cpu", weights_only=False)
            structure = Path(payload["provenance"]["source"])
            if not structure.is_file():
                raise FileNotFoundError(structure)
            rows.append({"complex_id": complex_id, "split": split_name,
                         "structure_path": str(structure),
                         "payload_path": str(payload_path),
                         "structure_sha256": sha256(structure)})
    validate_manifest_rows(rows)
    out = root / "baselines/common"
    out.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        target = out / f"{split_name}.jsonl"
        with target.open("w") as handle:
            for row in rows:
                if row["split"] == split_name:
                    handle.write(json.dumps(row, sort_keys=True) + "\n")
    provenance = {
        "project": "PRMPNN",
        "split_manifest": str(root / "data/split/splits.json"),
        "split_manifest_sha256": sha256(root / "data/split/splits.json"),
        "counts": validate_manifest_rows(rows),
        "source": "canonical payload provenance source PDB; no historical retrained baseline assets used",
        "created_by": "prepare_upstream_manifests.py",
    }
    (out / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))
