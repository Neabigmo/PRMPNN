"""Independent delivery verification for the formal rerun.

This is the final gate before any success marker: it re-checks the complete
expected output manifest and the provenance chain from first principles, so a
pipeline that "ran green" with missing, empty, stale, hollow or foreign
artifacts still fails here. Exit code 0 means every check passed; any failure
exits 1 with the full list of violations.

Design notes hardened after the local re-review:
  - A file containing `{}` or otherwise structurally hollow JSON is a failure,
    not a pass: presence of a key set is checked explicitly with types, never
    by truthiness of the whole payload.
  - Staleness screening applies uniformly to every declared file, including
    the binary checkpoint, templates and the report — not only JSON inputs.
  - The temporal-holdout cohort is required, not optional: it is the only
    genuinely blind evidence in the delivery.
  - With `--ledger`, every output hash recorded by the orchestrator is compared
    against the final bytes on disk, so post-run substitution is detected.

Checks:
  1. The sealed checkpoint exists and validation_seal.json matches its bytes.
  2. conformers.pt exists and is non-trivial; training_summary.json carries the
     same checkpoint sha256.
  3. TEST_SUMMARY.json: provenance matches, split is test, carries a non-empty
     records list, covers the test population, and its summary has the joint
     protocol conditions.
  4. Every experiment file exists, is non-empty, carries the seal sha256, and
     declares the test split.
  5. baselines/external.json: provenance plus an explicit pairing-verification
     declaration; scalar_legacy evidence is reported visibly.
  6. EXTERNAL_SUMMARY.json: provenance and the external split.
  7. FINAL_REPORT.md exists, is non-trivial, and carries its required sections.
  8. Uniform staleness screening with --not-before.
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

REPORT_SECTIONS = ("## 1", "## 2", "## 3")


def verify(root, *, not_before=None, ledger=None, waivers=()):
    root = Path(root)
    failures = []
    warnings = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    # Uniform staleness screening: every declared file is registered here, no
    # matter which check consumes it.
    declared = []

    def register(path):
        declared.append(path)
        if not_before is not None and path.exists() and path.stat().st_mtime < not_before:
            failures.append(f"stale file predating the run: {path.relative_to(root)}")

    def load(rel, required=True):
        """Read a JSON input. Returns (payload, present). A structurally hollow
        payload ({}, empty list) of a required file is a violation, not a pass."""
        path = root / rel
        register(path)
        if not path.exists():
            if required:
                failures.append(f"missing required file: {rel}")
            return None, False
        if path.stat().st_size == 0:
            failures.append(f"empty required file: {rel}")
            return None, False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            failures.append(f"unreadable json {rel}: {exc}")
            return None, False
        if required and not payload:
            failures.append(f"structurally hollow required file: {rel}")
            return None, False
        return payload, True

    # 1. seal vs checkpoint bytes
    ckpt = root / "weights/prmpnn/prmpnn.pt"
    register(ckpt)
    check(ckpt.exists(), "missing sealed checkpoint weights/prmpnn/prmpnn.pt")
    seal, seal_ok = load("weights/prmpnn/validation_seal.json")
    sha = None
    if seal and ckpt.exists():
        sha = sha256(ckpt)
        check(seal.get("sha256") == sha, "validation seal does not match checkpoint bytes")

    # 2. templates and training summary
    tmpl = root / "weights/prmpnn/conformers.pt"
    register(tmpl)
    if not tmpl.exists():
        failures.append("missing conformers.pt template library")
    elif tmpl.stat().st_size < 1000:
        failures.append("conformers.pt is suspiciously small")
    tsum, _ = load("weights/prmpnn/training_summary.json")
    if tsum and sha:
        check(tsum.get("checkpoint_sha256") == sha, "training summary sha mismatch")
    if sha is None:
        failures.append("cannot establish reference provenance; remaining checks skipped")
        return failures, warnings

    # 3. test summary: provenance, split, population, records, protocol keys
    test, _ = load("results/benchmark/TEST_SUMMARY.json")
    if test:
        check(test.get("checkpoint_sha256") == sha, "TEST_SUMMARY provenance mismatch")
        check(test.get("split") == "test", f"TEST_SUMMARY split is {test.get('split')!r}, expected 'test'")
        records = test.get("records")
        check(isinstance(records, list) and len(records) > 0,
              "TEST_SUMMARY carries no records")
        check(test.get("source_count") == 205, f"test population is {test.get('source_count')}, expected 205")
        summ = test.get("summary")
        check(isinstance(summ, dict) and len(summ) > 0, "TEST_SUMMARY has no summary statistics")
        if isinstance(summ, dict) and summ:
            joint = [k for k in summ if k.startswith(EXPECTED_JOINT)]
            check(len(joint) == 2, f"expected both joint_random side conditions, found {len(joint)}")

    # 4. experiments: presence, provenance, split
    for name in EXPERIMENTS:
        if name in waivers:
            warnings.append(f"EXPLICIT WAIVER: {name} absent from delivery by declared waiver")
            continue
        payload, present = load(f"results/experiments/{name}")
        if payload is not None:
            check(payload.get("checkpoint_sha256") == sha,
                  f"{name} provenance mismatch or missing")
            check(payload.get("split") == "test",
                  f"{name} declares split {payload.get('split')!r} instead of test")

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
        for method, rows in ext.get("paired_records", {}).items():
            check(isinstance(rows, list) and len(rows) > 0,
                  f"baseline {method} carries no paired records")

    # 6. temporal-holdout cohort: required, it is the only blind evidence
    cohort, cohort_present = load("results/benchmark/EXTERNAL_SUMMARY.json")
    if cohort is not None:
        check(cohort.get("checkpoint_sha256") == sha, "external cohort provenance mismatch")
        check(cohort.get("split") == "external",
              f"external cohort declares split {cohort.get('split')!r}")
        check(isinstance(cohort.get("records"), list) and len(cohort["records"]) > 0,
              "external cohort carries no records")

    # 7. final report: size and section structure, not bytes alone
    report = root / "results/benchmark/FINAL_REPORT.md"
    register(report)
    if not report.exists():
        failures.append("missing FINAL_REPORT.md")
    else:
        text = report.read_text(encoding="utf-8", errors="replace")
        if len(text) < 4000:
            failures.append("FINAL_REPORT.md is suspiciously small")
        missing_sections = [s for s in REPORT_SECTIONS if s not in text]
        if missing_sections:
            failures.append(f"FINAL_REPORT.md lacks required sections: {missing_sections}")

    # 8. ledger cross-check: hashes recorded at production time vs final bytes
    if ledger is not None:
        ledger_path = Path(ledger)
        if not ledger_path.exists():
            failures.append(f"declared ledger not found: {ledger}")
        else:
            recorded = {}
            for line in ledger_path.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("event") == "step_end" and event.get("output_sha256"):
                    recorded.update(event["output_sha256"])
            if not recorded:
                failures.append("ledger records no output hashes to cross-check")
            for rel, expect in recorded.items():
                path = root / rel
                if not path.exists():
                    failures.append(f"ledger-recorded output missing at delivery: {rel}")
                elif sha256(path) != expect:
                    failures.append(f"delivered bytes differ from production-time hash: {rel}")

    return failures, warnings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--not-before", type=float, default=None,
                        help="unix timestamp; files older than this count as stale leftovers")
    parser.add_argument("--ledger", type=Path, default=None,
                        help="orchestrator ledger; production-time hashes are cross-checked "
                             "against the delivered bytes")
    parser.add_argument("--waive", nargs="+", default=(), metavar="FILE.json",
                        help="explicitly declared absent artifacts; each waiver is printed as a "
                             "visible warning, never silent")
    args = parser.parse_args()
    failures, warnings = verify(args.root, not_before=args.not_before, ledger=args.ledger,
                                waivers=tuple(args.waive))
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
