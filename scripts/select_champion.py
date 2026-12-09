"""Pre-registered champion selection between DeepPhys v4.1 and v4.2 on Val-205 ONLY.

Implements exactly the rule frozen in ``docs/FINAL_TEST_PREREGISTER_20261202.md``
BEFORE any Test access.  Never touches the Test split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Pre-registered RNA panel keys: (eval_file_kind, condition_key)
_IFACE = "interface_region"
PANEL_CONDITIONS = [
    f"{_IFACE}|joint|alternating/rna",
    f"{_IFACE}|joint|rna_first/rna",
    f"{_IFACE}|joint|joint_random/rna",
    f"{_IFACE}|rna_only|rna_first/rna",
]
GLOBAL_KEY = "global|rna_only|rna_first/rna"
CATASTROPHE_PP = -0.75


def _panel_entries(val_dir: Path, tag: str, date_tag: str) -> dict:
    """Return {panel_entry_name: iface5A_macro_pp} for one candidate's Val-205 evals."""
    out = {}
    for tier, pol in (("tierA", "safe"), ("tierB", "full")):
        ifile = val_dir / f"val205_{tag}_{tier}_{pol}_interface_region_3seed_{date_tag}.json"
        gfile = val_dir / f"val205_{tag}_{tier}_{pol}_global_{date_tag}.json"
        isum = json.loads(ifile.read_text())["summary"]
        gsum = json.loads(gfile.read_text())["summary"]
        for cond in PANEL_CONDITIONS:
            out[f"{tier}:{cond}:iface5A"] = float(isum[cond]["iface5A_macro_pp"])
        out[f"{tier}:{GLOBAL_KEY}:iface5A"] = float(gsum[GLOBAL_KEY]["iface5A_macro_pp"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v41-val-dir", default="artifacts/eval/deep_phys_v41_val205")
    parser.add_argument("--v42-val-dir", default="artifacts/eval/deep_phys_v42_val205")
    parser.add_argument("--v41-tag", default="v41")
    parser.add_argument("--v42-tag", default="v42")
    parser.add_argument("--v41-date", default="20261201")
    parser.add_argument("--v42-date", default="20261202")
    parser.add_argument("--v41-ckpt", default="artifacts/audit/deep_phys_v41_full249_train_only_20261201.pt")
    parser.add_argument("--v42-ckpt", default="artifacts/audit/deep_phys_v42_full249_train_only_20261202.pt")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    v41_panel = _panel_entries(root / args.v41_val_dir, args.v41_tag, args.v41_date)
    v42_panel = _panel_entries(root / args.v42_val_dir, args.v42_tag, args.v42_date)

    v41_score = sum(v41_panel.values()) / len(v41_panel)
    v42_score = sum(v42_panel.values()) / len(v42_panel)
    v41_cat = [k for k, v in v41_panel.items() if v < CATASTROPHE_PP]
    v42_cat = [k for k, v in v42_panel.items() if v < CATASTROPHE_PP]

    if bool(v41_cat) != bool(v42_cat):
        winner = "v42" if v41_cat else "v41"
        reason = "other candidate catastrophic on >=1 panel entry"
    elif v41_cat and v42_cat:
        winner = "v42" if v42_score >= v41_score else "v41"
        reason = "both catastrophic -> higher panel score wins"
    elif abs(v42_score - v41_score) < 1e-9:
        winner = "v41"
        reason = "exact tie -> incumbent v4.1"
    else:
        winner = "v42" if v42_score > v41_score else "v41"
        reason = "higher pre-registered RNA panel score"

    ckpt_rel = args.v42_ckpt if winner == "v42" else args.v41_ckpt
    ckpt_path = root / ckpt_rel
    decision = {
        "preregistered_rule": "docs/FINAL_TEST_PREREGISTER_20261202.md section 2",
        "catastrophe_threshold_pp": CATASTROPHE_PP,
        "v41_panel": v41_panel,
        "v42_panel": v42_panel,
        "v41_panel_score": round(v41_score, 4),
        "v42_panel_score": round(v42_score, 4),
        "v41_catastrophic_entries": v41_cat,
        "v42_catastrophic_entries": v42_cat,
        "winner": winner,
        "reason": reason,
        "champion_checkpoint": ckpt_rel,
        "champion_checkpoint_sha256": _sha256(ckpt_path),
        "test_accessed": False,
    }
    out = root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(decision, indent=2))
    print(json.dumps({"CHAMPION": winner, "reason": reason,
                      "v41_score": round(v41_score, 4), "v42_score": round(v42_score, 4),
                      "checkpoint": ckpt_rel}, indent=2), flush=True)


if __name__ == "__main__":
    main()
