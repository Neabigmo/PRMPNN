from __future__ import annotations


REQUIRED_PREDICTION_FIELDS = {
    "run_id", "complex_id", "chain_id", "side", "residue_index_internal",
    "residue_number_original", "insertion_code", "native_token", "prior_logits",
    "adapted_logits", "prior_log_probs", "adapted_log_probs", "sampled_token",
    "valid_mask", "design_mask", "visible_mask", "interface_eval_mask",
    "decode_rank", "partner_visible_count", "atom_policy", "seed", "candidate_id",
}


def validate_prediction_record(record: dict) -> None:
    missing = REQUIRED_PREDICTION_FIELDS - set(record)
    if missing:
        raise ValueError(f"prediction record missing fields: {sorted(missing)}")
    side = record["side"]
    if side not in {"protein", "rna"}:
        raise ValueError("invalid prediction side")
    vocabulary = 20 if side == "protein" else 4
    for field in ("prior_logits", "adapted_logits", "prior_log_probs", "adapted_log_probs"):
        if len(record[field]) != vocabulary:
            raise ValueError(f"{field} has wrong vocabulary width for {side}")
    if record["decode_rank"] < -1 or record["partner_visible_count"] < 0:
        raise ValueError("invalid rank or visibility count")

