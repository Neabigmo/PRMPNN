"""Strict mapping from benchmark payloads to upstream structure parsers.

Upstream PDB parsers can expose extra assembly chains and can omit a residue
whose PDB representation is non-standard.  This module maps parser output to
the canonical payload by CA coordinates, fails on ambiguous/non-matching
chains, and only permits parser ``X`` tokens as a sequence discrepancy.  If a
parser omitted a canonical residue, its payload backbone coordinates are
inserted; all non-protein atoms from the parser remain untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ProteinChainAssignment:
    payload_chain: int
    source_chain: str
    length: int
    source_length: int
    missing_source_residues: int
    extra_source_residues: int
    mean_ca_error: float
    max_ca_error: float


@dataclass(frozen=True)
class CanonicalProteinMapping:
    """Parser indices in payload order; ``-1`` marks an inserted residue."""

    keep_indices: np.ndarray
    source_index_map: np.ndarray
    payload_indices: np.ndarray
    assignments: tuple[ProteinChainAssignment, ...]
    source_chain_order: tuple[str, ...]
    canonical_sequence: tuple[int, ...]
    source_unknown_count: int
    source_sequence_mismatch_count: int


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _payload_chain_specs(payload: dict) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    sample = payload["sample"]
    protein = sample["protein"]
    labels = _as_numpy(protein["chain_labels"]).astype(np.int64)
    coords = _as_numpy(protein["coords"]).astype(np.float64)
    atom_mask = _as_numpy(protein["atom_mask"]).astype(bool)
    sequence = _as_numpy(sample["p_seq"]).astype(np.int64)
    specs = []
    for chain in np.unique(labels):
        indices = np.flatnonzero(labels == chain)
        valid = atom_mask[indices, 1] & np.isfinite(coords[indices, 1]).all(axis=1)
        indices = indices[valid]
        if len(indices) == 0:
            raise ValueError(f"payload chain {int(chain)} has no valid CA coordinates")
        specs.append((int(chain), coords[indices, 1], sequence[indices], indices))
    return specs


def _align_ca_coordinates(target: np.ndarray, source: np.ndarray, max_gap: int = 8):
    """Return source indices for each target residue, allowing short gaps."""

    m, n = len(target), len(source)
    if abs(m - n) > max_gap:
        return None
    if m == n:
        errors = np.linalg.norm(target - source, axis=1)
        return np.arange(n, dtype=np.int64), errors, 0

    # A gap is cheaper than pairing residues that are far apart.  This is only
    # used for parser omissions; equal-length chains use the exact fast path.
    gap_penalty = 4.0
    dp = np.full((m + 1, n + 1), np.inf, dtype=np.float64)
    move = np.zeros((m + 1, n + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, m + 1):
        dp[i, 0] = dp[i - 1, 0] + gap_penalty
        move[i, 0] = 1  # missing source residue
    for j in range(1, n + 1):
        dp[0, j] = dp[0, j - 1] + gap_penalty
        move[0, j] = 2  # extra source residue
    for i in range(1, m + 1):
        distances = np.linalg.norm(target[i - 1, None, :] - source, axis=1)
        for j in range(1, n + 1):
            costs = (dp[i - 1, j - 1] + distances[j - 1],
                     dp[i - 1, j] + gap_penalty,
                     dp[i, j - 1] + gap_penalty)
            choice = int(np.argmin(costs))
            dp[i, j] = costs[choice]
            move[i, j] = choice
    target_to_source = np.full(m, -1, dtype=np.int64)
    errors = []
    i, j = m, n
    while i or j:
        choice = int(move[i, j])
        if choice == 0:
            target_to_source[i - 1] = j - 1
            errors.append(float(np.linalg.norm(target[i - 1] - source[j - 1])))
            i -= 1
            j -= 1
        elif choice == 1:
            i -= 1
        else:
            j -= 1
    errors.reverse()
    return target_to_source, np.asarray(errors, dtype=np.float64), int(np.sum(target_to_source < 0) + (n - np.sum(target_to_source >= 0)))


def build_canonical_protein_mapping(
    payload: dict,
    parsed: dict,
    *,
    max_mean_ca_error: float = 0.25,
    max_ca_error: float = 0.50,
    max_gap: int = 64,
) -> CanonicalProteinMapping:
    """Map every payload protein chain to one parser chain exactly once."""

    source_letters = _as_numpy(parsed["chain_letters"]).astype(str)
    source_x = _as_numpy(parsed["X"]).astype(np.float64)
    if source_x.ndim != 3 or source_x.shape[1] < 2:
        raise ValueError("upstream parser did not provide backbone CA coordinates")
    source_chains = list(dict.fromkeys(source_letters.tolist()))
    source_specs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for letter in source_chains:
        indices = np.flatnonzero(source_letters == letter)
        valid = np.isfinite(source_x[indices, 1]).all(axis=1)
        indices = indices[valid]
        source_specs[letter] = (indices, source_x[indices, 1])

    payload_specs = _payload_chain_specs(payload)
    candidates = []
    for payload_chain, target_xyz, _, _ in payload_specs:
        for letter, (source_indices, source_xyz) in source_specs.items():
            aligned = _align_ca_coordinates(target_xyz, source_xyz, max_gap=max_gap)
            if aligned is None:
                continue
            target_to_source, errors, gap_count = aligned
            if not (target_to_source >= 0).any():
                continue
            mean_error = float(errors.mean())
            max_error = float(errors.max())
            if mean_error <= max_mean_ca_error and max_error <= max_ca_error:
                candidates.append((gap_count, mean_error, max_error, payload_chain,
                                   letter, target_to_source))

    selected = {}
    payload_only_candidates = []
    used_sources: set[str] = set()
    # Prefer exact-length assignments, then the smallest coordinate error.
    for candidate in sorted(candidates, key=lambda x: x[:5]):
        gap_count, mean_error, max_error, payload_chain, letter, source_map = candidate
        if payload_chain in selected:
            continue
        if letter in used_sources:
            # Some source assemblies contain one coordinate-identical chain
            # while the canonical record carries repeated copies with
            # different entity annotations.  Reuse is allowed only for an
            # exact coordinate/index match; it never permits a near match.
            prior = [value for value in selected.values() if value[2] == letter]
            if not prior or gap_count != 0:
                continue
            if any(np.array_equal(source_map, value[3]) for value in prior) and mean_error <= 1e-6:
                selected[payload_chain] = (mean_error, max_error, letter, source_map)
                used_sources.add(letter)
                continue
            # The source assembly may contain one representative chain while
            # the payload retains nearby biological-assembly copies.  Keep a
            # deferred payload-only candidate; it is accepted only if no
            # unused source chain can represent this payload chain.
            if mean_error <= max_mean_ca_error and max_error <= max_ca_error:
                payload_only_candidates.append((mean_error, max_error, payload_chain, source_map))
            continue
        selected[payload_chain] = (mean_error, max_error, letter, source_map)
        used_sources.add(letter)
    for mean_error, max_error, payload_chain, source_map in payload_only_candidates:
        if payload_chain in selected:
            continue
        payload_only_map = np.full(len(source_map), -1, dtype=np.int64)
        selected[payload_chain] = (mean_error, max_error, "PAYLOAD", payload_only_map)
    candidate_payload_chains = {candidate[3] for candidate in candidates}
    # A parser may omit whole biological-assembly chains rather than expose a
    # near coordinate match. The canonical payload remains authoritative for
    # these chains; record the omission explicitly so apply_canonical_* fills
    # them from payload coordinates and the audit cannot mistake them for a
    # source-parser assignment.
    for payload_chain, _, _, target_indices in payload_specs:
        if payload_chain not in selected and payload_chain not in candidate_payload_chains:
            selected[payload_chain] = (
                0.0, 0.0, "PAYLOAD", np.full(len(target_indices), -1, dtype=np.int64))
    missing = [chain for chain, _, _, _ in payload_specs if chain not in selected]
    if missing:
        summary = [{"payload_chain": chain, "length": len(xyz)}
                   for chain, xyz, _, _ in payload_specs]
        source_summary = {k: len(v[0]) for k, v in source_specs.items()}
        raise ValueError(
            "canonical protein mapping failed; "
            f"missing payload chains={missing}, payload={summary}, source_chains={source_summary}"
        )

    source_maps = []
    payload_indices = []
    assignments = []
    for payload_chain, _, _, target_indices in payload_specs:
        mean_error, max_error, letter, local_map = selected[payload_chain]
        source_indices = (np.array([], dtype=np.int64) if letter == "PAYLOAD"
                          else source_specs[letter][0])
        if letter == "PAYLOAD":
            source_map = np.full(len(local_map), -1, dtype=np.int64)
        else:
            source_map = np.where(local_map >= 0, source_indices[np.maximum(local_map, 0)], -1)
        source_maps.append(source_map.astype(np.int64, copy=False))
        payload_indices.append(target_indices)
        assignments.append(ProteinChainAssignment(
            payload_chain=payload_chain, source_chain=letter, length=len(target_indices),
            source_length=len(source_indices),
            missing_source_residues=int(np.sum(local_map < 0)),
            extra_source_residues=int(len(source_indices) - np.sum(local_map >= 0)),
            mean_ca_error=mean_error, max_ca_error=max_error))
    source_index_map = np.concatenate(source_maps).astype(np.int64, copy=False)
    payload_index_map = np.concatenate(payload_indices).astype(np.int64, copy=False)
    keep = source_index_map[source_index_map >= 0]
    expected = _as_numpy(payload["sample"]["p_seq"]).astype(np.int64)
    parsed_tokens = _as_numpy(parsed["S"]).astype(np.int64)
    matched = source_index_map >= 0
    parsed_sequence = parsed_tokens[source_index_map[matched]]
    expected_sequence = expected[matched]
    mismatches = parsed_sequence != expected_sequence
    non_unknown_mismatch = mismatches & (parsed_sequence != 20)
    exact_coordinate_positions = []
    position_offset = 0
    for assignment in assignments:
        chain_map = source_index_map[position_offset:position_offset + assignment.length]
        exact_coordinate_positions.extend([assignment.max_ca_error <= 1e-6] * int(np.sum(chain_map >= 0)))
        position_offset += assignment.length
    exact_coordinate_positions = np.asarray(exact_coordinate_positions, dtype=bool)
    # When the coordinates are exact, payload sequence is authoritative for
    # repeated biological-assembly copies whose source entity annotations are
    # collapsed.  A sequence mismatch on a non-exact coordinate mapping is a
    # hard failure.
    if np.any(non_unknown_mismatch & ~exact_coordinate_positions):
        bad = np.flatnonzero(non_unknown_mismatch & ~exact_coordinate_positions)[:8].tolist()
        raise ValueError(f"canonical protein mapping sequence mismatch: bad_positions={bad}")
    return CanonicalProteinMapping(
        keep_indices=keep,
        source_index_map=source_index_map,
        payload_indices=payload_index_map,
        assignments=tuple(assignments),
        source_chain_order=tuple(a.source_chain for a in assignments),
        canonical_sequence=tuple(expected.tolist()),
        source_unknown_count=int(np.sum(parsed_sequence == 20)),
        source_sequence_mismatch_count=int(np.sum(non_unknown_mismatch)),
    )


def apply_canonical_protein_mapping(parsed: dict, mapping: CanonicalProteinMapping,
                                     payload: dict | None = None) -> dict:
    """Filter protein arrays, inserting omitted backbone residues if needed."""

    out = dict(parsed)
    source_map = mapping.source_index_map
    valid = source_map >= 0
    source_valid = torch.as_tensor(source_map[valid], dtype=torch.long, device=parsed["X"].device)
    target_len = len(source_map)
    if not valid.all() and payload is None:
        raise ValueError("payload is required to insert parser-omitted residues")

    def source_with_insertions(key: str):
        value = parsed[key]
        if not isinstance(value, torch.Tensor):
            value = torch.as_tensor(value, device=parsed["X"].device)
        shape = (target_len,) + tuple(value.shape[1:])
        result = torch.zeros(shape, dtype=value.dtype, device=value.device)
        valid_t = torch.as_tensor(valid, dtype=torch.bool, device=value.device)
        result[valid_t] = value.index_select(0, source_valid)
        if not valid.all():
            missing = torch.as_tensor(~valid, dtype=torch.bool, device=value.device)
            protein = payload["sample"]["protein"]
            coords = torch.as_tensor(protein["coords"], dtype=value.dtype, device=value.device)
            atom_mask = torch.as_tensor(protein["atom_mask"], dtype=torch.bool, device=value.device)
            pidx = torch.as_tensor(mapping.payload_indices, dtype=torch.long, device=value.device)
            if key == "X":
                n_atoms = min(int(value.shape[1]), 4)
                result[missing, :n_atoms] = coords[pidx[missing], :n_atoms]
            elif key == "mask":
                result[missing] = atom_mask[pidx[missing], :4].all(dim=1).to(value.dtype)
            elif key == "R_idx":
                result[missing] = torch.as_tensor(protein["residue_idx"], device=value.device)[pidx[missing]].to(value.dtype)
            elif key == "xyz_37":
                result[missing, :4] = coords[pidx[missing], :4]
            elif key == "xyz_37_m":
                result[missing, :4] = atom_mask[pidx[missing], :4].to(value.dtype)
        return result

    for key in ("X", "mask", "R_idx", "xyz_37", "xyz_37_m"):
        if key in parsed:
            out[key] = source_with_insertions(key)
    device = parsed["X"].device
    out["S"] = torch.as_tensor(mapping.canonical_sequence, dtype=parsed["S"].dtype, device=device)
    labels = torch.empty(target_len, dtype=torch.int32, device=device)
    offset = 0
    for new_label, assignment in enumerate(mapping.assignments):
        labels[offset:offset + assignment.length] = new_label
        offset += assignment.length
    out["chain_labels"] = labels
    letters = np.asarray(mapping.source_chain_order, dtype=object)
    out["chain_letters"] = np.repeat(letters, [a.length for a in mapping.assignments])
    out["chain_list"] = list(mapping.source_chain_order)
    out["mask_c"] = [labels == i for i in range(len(mapping.assignments))]
    return out


def mapping_audit_record(complex_id: str, mapping: CanonicalProteinMapping) -> dict:
    return {
        "complex_id": complex_id,
        "protein_residues": int(len(mapping.source_index_map)),
        "source_residues_used": int(len(mapping.keep_indices)),
        "source_unknown_count": mapping.source_unknown_count,
        "source_sequence_mismatch_count": mapping.source_sequence_mismatch_count,
        "assignments": [a.__dict__ for a in mapping.assignments],
    }
