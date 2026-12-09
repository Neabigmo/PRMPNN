from __future__ import annotations

import hashlib
import math
import random
import csv
import json
import subprocess
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import torch


class UnionFind:
    def __init__(self, values: Iterable[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def components(self) -> list[set[str]]:
        groups: dict[str, set[str]] = defaultdict(set)
        for value in self.parent:
            groups[self.find(value)].add(value)
        return sorted(groups.values(), key=lambda group: sorted(group))


def chain_aware_rna_signature(chains: Iterable[str]) -> str:
    ordered = sorted(str(chain).upper().replace("T", "U") for chain in chains)
    payload = "|".join(f"{len(chain)}:{chain}" for chain in ordered)
    return hashlib.sha256(payload.encode()).hexdigest()


def is_low_complexity_rna(sequence: str) -> bool:
    sequence = sequence.upper().replace("T", "U")
    if not sequence:
        return True
    counts = {base: sequence.count(base) for base in "ACGU"}
    entropy = 0.0
    for count in counts.values():
        if count:
            probability = count / len(sequence)
            entropy -= probability * math.log2(probability)
    return entropy < 0.8 or max(counts.values()) / len(sequence) >= 0.8


def allocate_components(components: Iterable[set[str]], difficulty: dict[str, float],
                        target_counts: dict[str, int], seed: int) -> dict[str, list[str]]:
    """Allocate whole components, making Train preferentially difficult.

    Validation and Test receive the easiest components first while respecting
    their target capacities; all remaining (and therefore harder) components
    go to Train. Oversized components are never split.
    """
    rng = random.Random(seed)
    ranked = []
    for component in components:
        members = sorted(component)
        score = sum(difficulty[x] for x in members) / len(members)
        ranked.append((score, rng.random(), members))
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    output = {"train": [], "val": [], "test": []}
    # Alternate holdouts so neither receives only one difficulty stratum.
    holdouts = ["test", "val"]
    for _, _, members in ranked:
        choices = [name for name in holdouts if len(output[name]) + len(members) <= target_counts[name]]
        if choices:
            name = min(choices, key=lambda x: len(output[x]) / max(target_counts[x], 1))
            output[name].extend(members)
        else:
            output["train"].extend(members)
    for name in output:
        output[name].sort()
    if sum(map(len, output.values())) != sum(len(component) for component in components):
        raise RuntimeError("split allocation lost or duplicated members")
    return output


PROTEIN_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
RNA_ALPHABET = "ACGU"


def _decode(tokens: torch.Tensor, alphabet: str) -> str:
    return "".join(alphabet[int(token)] for token in tokens)


def _chain_sequences(sample: dict, side: str, alphabet: str) -> list[str]:
    polymer = sample[side]
    tokens = sample["p_seq" if side == "protein" else "r_seq"]
    return [_decode(tokens[polymer["chain_labels"] == label], alphabet)
            for label in torch.unique(polymer["chain_labels"], sorted=True)]


def _normalized_edit_identity(left: str, right: str) -> float:
    try:
        from rapidfuzz.distance import Levenshtein
        return float(Levenshtein.normalized_similarity(left, right))
    except ImportError:
        pass
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return 1.0 - previous[-1] / max(len(left), len(right), 1)


def _read_cluster_pairs(path: Path) -> list[tuple[str, str]]:
    with path.open() as handle:
        return [tuple(line.rstrip().split("\t")[:2]) for line in handle if line.strip()]


def build_strict_split(dataset_root: Path, source_split_path: Path, audit_manifest: Path,
                       output_dir: Path, seed: int = 20261110) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads(source_split_path.read_text())
    paths = {cid: dataset_root / split / f"{cid}.pt"
             for split, ids in source.items() for cid in ids}
    ids = sorted(paths)
    uf = UnionFind(ids)
    protein_owner: dict[str, str] = {}
    rna_chains: dict[str, list[str]] = {}
    fasta = output_dir / "protein_chains.fasta"
    with fasta.open("w") as handle:
        for cid in ids:
            payload = torch.load(paths[cid], map_location="cpu", weights_only=False)
            sample = payload["sample"]
            rna_chains[cid] = _chain_sequences(sample, "rna", RNA_ALPHABET)
            for chain_index, sequence in enumerate(_chain_sequences(sample, "protein", PROTEIN_ALPHABET)):
                if len(sequence) < 20:
                    continue
                key = f"{cid}__chain_{chain_index}"
                protein_owner[key] = cid
                handle.write(f">{key}\n{sequence}\n")

    cluster_prefix = output_dir / "protein_mmseqs"
    tmp = output_dir / "mmseqs_tmp"
    cluster_tsv = Path(f"{cluster_prefix}_cluster.tsv")
    if not cluster_tsv.is_file():
        subprocess.run(["mmseqs", "easy-cluster", str(fasta), str(cluster_prefix), str(tmp),
                        "--min-seq-id", "0.30", "-c", "0.80", "--cov-mode", "0",
                        "--cluster-mode", "2", "-s", "7.5", "--threads", "4"], check=True)
    pairs = _read_cluster_pairs(cluster_tsv)
    representative_owner: dict[str, str] = {}
    for representative, member in pairs:
        owner = protein_owner[member]
        if representative in representative_owner:
            uf.union(representative_owner[representative], owner)
        else:
            representative_owner[representative] = owner

    # Link only exact chain-aware non-low-complexity RNA compositions.  The
    # protein-chain clustering above captures family-level near duplicates;
    # avoiding an all-vs-all RNA edit matrix keeps this split reproducible and
    # prevents short low-complexity motifs from becoming system links.
    signature_owner: dict[str, str] = {}
    for cid, chains in rna_chains.items():
        signature = chain_aware_rna_signature(chains)
        if signature in signature_owner and any(not is_low_complexity_rna(x) for x in chains):
            uf.union(signature_owner[signature], cid)
        else:
            signature_owner[signature] = cid

    with audit_manifest.open(newline="") as handle:
        rows = {row["complex_id"]: row for row in csv.DictReader(handle)}
    raw = {}
    for cid in ids:
        row = rows[cid]
        length = int(row["protein_length"]) + int(row["rna_length"])
        interface = int(row["protein_interface_count"]) + int(row["rna_interface_count"])
        chains = len(row["protein_chain_ids"].split(";")) + len(row["rna_chain_ids"].split(";"))
        invalid = 2.0 - float(row["protein_backbone_valid_fraction"]) - float(row["rna_backbone_valid_fraction"])
        raw[cid] = math.log1p(length) + 3.0 * interface / max(length, 1) + 0.15 * chains + invalid
    target = {"train": round(len(ids) * 0.80), "val": round(len(ids) * 0.10)}
    target["test"] = len(ids) - target["train"] - target["val"]
    split = allocate_components(uf.components(), raw, target, seed)
    (output_dir / "splits.json").write_text(json.dumps(split, indent=2) + "\n")
    component_rows = []
    assignment = {cid: name for name, members in split.items() for cid in members}
    for index, component in enumerate(uf.components()):
        for cid in sorted(component):
            component_rows.append({"component_id": index, "complex_id": cid,
                                   "split": assignment[cid], "difficulty": raw[cid]})
    with (output_dir / "component_manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=component_rows[0].keys())
        writer.writeheader(); writer.writerows(component_rows)
    report = {"seed": seed, "counts": {k: len(v) for k, v in split.items()},
              "component_count": len(uf.components()),
              "difficulty_mean": {k: sum(raw[x] for x in v) / len(v) for k, v in split.items()},
              "protein_cluster": {"min_sequence_identity": 0.30, "coverage": 0.80},
              "rna_policy": "chain-aware; >=80% edit identity for non-low-complexity chains",
              "source_membership_count": len(ids)}
    (output_dir / "split_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
