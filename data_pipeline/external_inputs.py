"""Read the independent assembly list, separate from development and Test-205."""
import json
from pathlib import Path

import torch

from .structures import from_payload
from .fairness_audit import assert_backbone_only


def external_inputs(root):
    root = Path(root)
    path = root/"data/external/manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    ids = [row["complex_id"] for row in rows]
    history = json.loads((root/"data/splits/splits.json").read_text())
    reference = {cid.split("-")[0] for split in history.values() for cid in split}
    if not ids or len(ids) != len(set(ids)) or any(cid.split("-")[0] in reference for cid in ids):
        raise ValueError("External IDs empty, repeated or overlapping development data")
    groups = {r["complex_id"]:r["component"] for r in rows}
    inputs = {}
    for cid in ids:
        if Path(cid).name != cid:
            raise ValueError("Invalid assembly ID")
        data = torch.load(root/"cache/external_inputs"/(cid+".pt"), weights_only=True, map_location="cpu")
        item = from_payload(data)
        assert_backbone_only(item)
        if item.id != cid:
            raise ValueError("Unexpected assembly")
        for chain, target, mask in zip((item.protein,item.rna), item.targets, item.interface):
            chain.validate()
            if mask.shape != target.shape or chain.n != len(target):
                raise ValueError("Inconsistent label dimensions")
        inputs[cid] = (item, data["labels"]["base_readout_4A"])
    return ids, groups, inputs

