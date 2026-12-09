from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prmpnn_benchmark.strict_split import build_strict_split


if __name__ == "__main__":
    report = build_strict_split(
        Path("/root/autodl-tmp/pri/data/complexes"),
        Path("/root/autodl-tmp/pri/data/splits.json"),
        Path("artifacts/audit_v1_2/complex_manifest.csv"),
        Path("data/split"),
    )
    print(report)
