"""Independent delivery verification for the formal rerun.

This is the final gate before any success marker: it re-checks the complete
expected output manifest and the provenance chain from first principles, so a
pipeline that "ran green" with missing, empty, stale or foreign artifacts still
fails here. Exit code 0 means every check passed; any failure exits 1 with the
full list of violations.

Checks:
  1. The sealed checkpoint exists and validation_seal.json matches its bytes.
  2. training_summary.json carries the same checkpoint sha256.
  3. TEST_SUMMARY.json: provenance matches, carries records, covers the test
     population, and its summary has the protocol conditions.
  4. Every experiment file exists, is non-empty, and its checkpoint_sha256
     matches the seal (data_efficiency semantics: reference benchmark origin).
  5. baselines/external.json: provenance plus an explicit pairing-verification
     declaration; scalar_legacy evidence is reported visibly.
  6. FINAL_REPORT.md exists and is non-trivial.
  7. No declared output is a leftover whose content predates the run start
     (optional --not-before timestamp).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


EXPERIMENTS = (
    "ablation_study.json", "alternating_hybrid.json", "iteration_dynamics.json",
    "biophysics_localization.json", "robustness_pareto_decoys.json",
    "data_efficiency.json", "af3_cofolding.json", "case_studies.json",
)

EXPECTED_JOINT = "interface_region|joint|joint_random"


def verify(root, *, not_before=None):
    root = Path(root)
    failures = []
    warnings = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    def load(rel, required=True):
        path = root / rel
        if not path.exists():
            if required:
                failures.append(f"missing required file: {rel}")
            return None, path
        if path.stat().st_size == 0:
            failures.append(f"empty required file: {rel}")
            return None, path
        if not_before is not None and path.stat().st_mtime < not_before:
            failures.append(f"stale file predating the run: {rel}")
        try:
            return json.loads(path.read_text(encoding="utf-8")), path
        except Exception as exc:
            failures.append(f"unreadable json {rel}: {exc}")
            return None, path

    # 1. seal vs checkpoint bytes
    seal, _ = load("weights/prmpnn/validation_seal.json")
    ckpt = root / "weights/prmpnn/prmpnn.pt"
    check(ckpt.exists(), "missing sealed checkpoint weights/prmpnn/prmpnn.pt")
    sha = None
    if seal and ckpt.exists():
        sha = sha256(ckpt)
        check(seal.get("sha256") == sha, "validation seal does not match checkpoint bytes")
    # 2. training summary
    tsum, _ = load("weights/prmpnn/training_summary.json")
    if tsum and sha:
        check(tsum.get("checkpoint_sha256") == sha, "training summary sha mismatch")
    if sha is None:
        failures.append("cannot establish reference provenance; remaining checks skipped")
        return failures, warnings

    # 3. test summary
    test, _ = load("results/benchmark/TEST_SUMMARY.json")
    if test:
        check(test.get("checkpoint_sha256") == sha, "TEST_SUMMARY provenance mismatch")
        check(isinstance(test.get("records"), list) and len(test["records"]) > 0,
              "TEST_SUMMARY carries no records")
        check(test.get("source_count") == 205, f"test population is {test.get('source_count')}, expected 205")
        if test.get("summary"):
            joint = [k for k in test["summary"] if k.startswith(EXPECTED_JOINT)]
            check(len(joint) == 2, f"expected both joint_random side conditions, found {len(joint)}")

    # 4. experiments
    for name in EXPERIMENTS:
        payload, _ = load(f"results/experiments/{name}")
        if payload is not None:
            check(payload.get("checkpoint_sha256") == sha,
                  f"{name} provenance mismatch or missing")

    # 5. baselines
    ext, _ = load("results/baselines/external.json")
    if ext is not None:
        check(ext.get("benchmark_checkpoint_sha256") == sha, "baseline alignment provenance mismatch")
        mode = ext.get("pairing_verification")
        check(mode in ("content_fingerprint", "scalar_legacy"),
              "baseline file lacks a pairing-verification declaration")
        if mode == "scalar_legacy":
            warnings.append("baselines carry scalar-only legacy pairing evidence")
        check(set(ext.get("paired_records", {})) ==
              {"NA-MPNN_official", "NA-MPNN_retrained", "LigandMPNN_official", "LigandMPNN_retrained"},
              "expected exactly four baseline methods")

    # 6. final report
    report = root / "results/benchmark/FINAL_REPORT.md"
    if not report.exists():
        failures.append("missing FINAL_REPORT.md")
    elif report.stat().st_size < 4000:
        failures.append("FINAL_REPORT.md is suspiciously small")

    # 7. temporal cohort is optional but must be consistent when present
    cohort, cohort_path = load("results/benchmark/EXTERNAL_SUMMARY.json", required=False)
    if cohort is not None:
        check(cohort.get("checkpoint_sha256") == sha, "external cohort provenance mismatch")

    return failures, warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--not-before", type=float, default=None,
                        help="unix timestamp; files older than this count as stale leftovers")
    args = parser.parse_args()
    failures, warnings = verify(args.root, not_before=args.not_before)
    for w in warnings:
        print(f"WARNING: {w}")
    if failures:
        print(f"DELIVERY VERIFICATION FAILED ({len(failures)} violations):")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("DELIVERY VERIFICATION PASSED")


if __name__ == "__main__":
    main()
