"""Fail-closed parser/payload mapping preflight for upstream baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from canonical_structure import build_canonical_protein_mapping, mapping_audit_record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--output", default="baselines/ligandmpnn/preflight_mapping.jsonl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "third_party/LigandMPNN"))
    from data_utils import element_list, parse_PDB
    from ligand_parser import parse_ligand_structure

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out.open("w") as handle:
        ordinal = 0
        for split in args.splits:
            manifest = root / args.manifest_dir / f"{split}.jsonl"
            for line in manifest.open():
                row = json.loads(line)
                if ordinal % args.shard_count != args.shard_index:
                    ordinal += 1
                    continue
                ordinal += 1
                payload = torch.load(row["payload_path"], map_location="cpu", weights_only=False)
                parsed, parser_info = parse_ligand_structure(
                    parse_PDB, row["structure_path"], payload, device, element_list)
                mapping = build_canonical_protein_mapping(payload, parsed)
                record = {"split": split, "parser": parser_info,
                          **mapping_audit_record(row["complex_id"], mapping)}
                handle.write(json.dumps(record) + "\n")
                count += 1
                if count % 25 == 0:
                    handle.flush()
                    print(json.dumps({"processed": count, "last": row["complex_id"]}), flush=True)
    print(json.dumps({"processed": count, "output": str(out)}), flush=True)


if __name__ == "__main__":
    main()
