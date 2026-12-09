from __future__ import annotations

import pytest

from prmpnn_benchmark.records import validate_prediction_record


def _record() -> dict:
    return {
        "run_id":"r", "complex_id":"c", "chain_id":"0", "side":"protein",
        "residue_index_internal":0, "residue_number_original":"unknown", "insertion_code":None,
        "native_token":1, "prior_logits":[0.0] * 20, "adapted_logits":[0.0] * 20,
        "prior_log_probs":[0.0] * 20, "adapted_log_probs":[0.0] * 20,
        "sampled_token":None, "valid_mask":True, "design_mask":True,
        "visible_mask":False, "interface_eval_mask":True, "decode_rank":0,
        "partner_visible_count":0, "atom_policy":"safe_only", "seed":0,
        "candidate_id":"0",
    }


def test_prediction_schema_accepts_side_specific_vocab() -> None:
    validate_prediction_record(_record())
    rna = _record(); rna["side"] = "rna"
    for key in ("prior_logits", "adapted_logits", "prior_log_probs", "adapted_log_probs"):
        rna[key] = [0.0] * 4
    validate_prediction_record(rna)


def test_prediction_schema_rejects_wrong_vocab_or_missing_field() -> None:
    bad = _record(); bad["prior_logits"] = [0.0] * 4
    with pytest.raises(ValueError): validate_prediction_record(bad)
    bad = _record(); del bad["decode_rank"]
    with pytest.raises(ValueError): validate_prediction_record(bad)

