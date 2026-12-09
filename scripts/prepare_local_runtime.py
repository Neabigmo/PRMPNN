"""Create local Train/Val manifests without opening the Test manifest."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "baselines" / "common"
TARGET = ROOT / "baselines" / "common_local"
PAYLOAD_ROOT = ROOT / "data" / "complexes"


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    missing: list[str] = []
    for split in ("train", "val"):
        source = SOURCE / f"{split}.jsonl"
        target = TARGET / f"{split}.jsonl"
        rows = []
        with source.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split") != split:
                    raise RuntimeError(f"unexpected split in {source}: {row.get('split')}")
                payload = PAYLOAD_ROOT / split / f"{row['complex_id']}.pt"
                row["payload_path"] = str(payload)
                rows.append(row)
                if not payload.is_file():
                    missing.append(str(payload))
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        counts[split] = len(rows)
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} payloads; first={missing[0]}")
    print(json.dumps({"counts": counts, "test_opened": False}, sort_keys=True))


if __name__ == "__main__":
    main()
