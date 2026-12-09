from __future__ import annotations


_DEPRECATED = (
    "ligandmpnn_retrained_same_data",
    "na_mpnn_retrained_same_data",
)


def active_baselines() -> list[dict[str, str]]:
    return [
        {"baseline_id": "proteinmpnn_official", "model_name": "ProteinMPNN official",
         "status": "ACTIVE", "task_capabilities": "protein_only"},
        {"baseline_id": "rna_only_mpnn_prior", "model_name": "RNA-only MPNN prior",
         "status": "ACTIVE", "task_capabilities": "rna_only"},
        {"baseline_id": "direct_dual_prior", "model_name": "Direct dual prior",
         "status": "ACTIVE", "task_capabilities": "protein_only|rna_only|joint"},
        {"baseline_id": "dual_prior_mlp", "model_name": "Dual prior + MLP",
         "status": "ACTIVE", "task_capabilities": "protein_only|rna_only|joint"},
    ]


def deprecated_baselines() -> list[dict[str, str]]:
    reason = "User policy: previous retrained evaluation protocol is unclear; never use in benchmark"
    return [{"baseline_id": baseline_id, "model_name": baseline_id,
             "status": "EXCLUDED_USER_POLICY", "reason": reason}
            for baseline_id in _DEPRECATED]

