from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = PROJECT_ROOT / "third_party_na_mpnn"


def add_official_source_to_path() -> None:
    """Make the audited upstream source importable without modifying it."""
    source = str(OFFICIAL_ROOT)
    if source not in sys.path:
        sys.path.insert(0, source)


def official_modules():
    add_official_source_to_path()
    import na_data_utils  # type: ignore
    import na_model_utils  # type: ignore

    return na_data_utils, na_model_utils


def make_official_dataset_metadata(config: dict[str, Any]):
    na_data_utils, _ = official_modules()
    return na_data_utils.PDBDataset(
        cif_parser=None,
        pdb_parser=None,
        atom_list_to_save=config["atom_list_to_save"],
        parse_protein=config.get("parse_protein", 0),
        parse_dna=config.get("parse_dna", 0),
        parse_rna=config.get("parse_rna", 1),
        parse_rna_as_dna=config.get("parse_rna_as_dna", 0),
        na_shared_tokens=config.get("na_shared_tokens", 1),
        crop_large_structures=0,
        batch_tokens=config.get("batch_tokens", 6000),
        na_ref_atom=config["model"].get("na_ref_atom", "C1'"),
        parse_ppms=0,
    )


def load_json(path: Path | str) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def choose_device(config: dict[str, Any]) -> torch.device:
    requested = str(config.get("device", "auto")).lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def jsonable_config(config: dict[str, Any]) -> dict[str, Any]:
    """Make a detached JSON-safe copy for checkpoints and run records."""
    return json.loads(json.dumps(config))
