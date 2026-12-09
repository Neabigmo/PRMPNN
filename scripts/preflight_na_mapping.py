"""Fail-closed NA-MPNN parser/payload preflight over train and val."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", default="baselines/common")
    parser.add_argument("--output", default="baselines/na_mpnn/preflight_mapping.part0.jsonl")
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "third_party/NA-MPNN"))
    sys.path.insert(0, str(root / "scripts"))
    import cifutils, na_data_utils, pdbutils
    na_data_utils.cifutils, na_data_utils.pdbutils = cifutils, pdbutils
    from train_na_mpnn import CanonicalDataset

    source = CanonicalDataset(na_data_utils)
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    ordinal = 0
    processed = 0
    with output.open("w") as handle:
        for split in args.splits:
            manifest = root / args.manifest_dir / f"{split}.jsonl"
            for line in manifest.open():
                row = json.loads(line)
                if ordinal % args.shard_count != args.shard_index:
                    ordinal += 1
                    continue
                ordinal += 1
                loaded, length = source.load(row)
                record = {"split": split, "complex_id": row["complex_id"],
                          "macromolecule_residues": int(length),
                          **source.mapping_records[row["complex_id"]]}
                handle.write(json.dumps(record, sort_keys=True) + "\n")
                processed += 1
                if processed % 25 == 0:
                    handle.flush()
                    print(json.dumps({"processed": processed, "last": row["complex_id"]}), flush=True)
    print(json.dumps({"processed": processed, "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
