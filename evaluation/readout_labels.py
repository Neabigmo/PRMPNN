"""Rebuild native base-contact labels for scoring only."""
import argparse
import json
from pathlib import Path

import torch

from data_pipeline.splits import SplitManifests
from prmpnn.chemistry import RNA_SAFE_NAMES


def native_mask(atoms):
    points = [torch.as_tensor(res["xyz"], dtype=torch.float32).reshape(-1, 3)
              for res in atoms["protein"] if len(res["xyz"])]
    mask = torch.zeros(len(atoms["rna"]), dtype=torch.bool)
    if not points:
        return mask
    protein = torch.cat(points)
    for i, residue in enumerate(atoms["rna"]):
        selected = [j for j, atom in enumerate(residue["names"])
                    if atom not in RNA_SAFE_NAMES and atom != "OP3"]
        if selected:
            coords = torch.as_tensor(residue["xyz"], dtype=torch.float32).reshape(-1, 3)
            mask[i] = torch.cdist(coords[selected], protein).min() <= 4.0
    return mask


def load_labels(manifests, split):
    ids = manifests.rows(split)
    path = manifests.root / "cache/scoring" / f"{split}_base_readout_4A.json"
    supplied=manifests.manifest/f"{split}_base_readout_4A.json"
    if supplied.exists():
        path=supplied
    if path.exists():
        data = json.loads(path.read_text())
        if set(data) != set(ids):
            raise ValueError("base-readout scoring cache differs from the split manifest")
        return {cid: torch.tensor(data[cid], dtype=torch.bool) for cid in ids}
    data = {}
    for cid in ids:
        payload = torch.load(manifests.path(split, cid), map_location="cpu", weights_only=False)
        data[cid] = native_mask(payload["atoms"]).tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    import os
    temporary = path.with_suffix(f".{os.getpid()}.partial")
    temporary.write_text(json.dumps(data, separators=(",", ":")))
    temporary.replace(path)
    return {cid: torch.tensor(mask, dtype=torch.bool) for cid, mask in data.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    found = load_labels(SplitManifests(args.root, args.checkpoint), args.split)
    print(f"{args.split}: {len(found)} complexes, {sum(int(x.sum()) for x in found.values())} base-contact sites")
