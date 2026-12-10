"""Official LigandMPNN parser with a fail-closed malformed-PDB fallback."""

from __future__ import annotations

import numpy as np
import torch


def parse_ligand_structure(parse_pdb, structure_path: str, payload: dict,
                           device: torch.device, element_list: list[str]):
    """Return parser fields and a mode record.

    The fallback is only reached when the official parser raises.  It uses
    canonical payload protein coordinates and ProDy's atom table for all
    non-protein, non-water context; it never invents protein sequence labels.
    """
    try:
        parsed, *_ = parse_pdb(structure_path, device=device, parse_all_atoms=False)
        return parsed, {"mode": "official_parse_PDB"}
    except Exception as exc:
        from prody import parsePDB

        atoms = parsePDB(structure_path)
        if atoms is None:
            raise RuntimeError(f"ProDy could not parse fallback source: {structure_path}") from exc
        other = atoms.select("not protein and not water")
        if other is None or len(other) == 0:
            y = np.zeros((1, 3), dtype=np.float32)
            y_t = np.zeros((1,), dtype=np.int32)
            y_m = np.zeros((1,), dtype=np.int32)
        else:
            y = np.asarray(other.getCoords(), dtype=np.float32)
            symbols = [str(x).upper() for x in other.getElements()]
            element_to_int = dict(zip([x.upper() for x in element_list], range(1, len(element_list) + 1)))
            y_t = np.asarray([element_to_int.get(symbol, 0) for symbol in symbols], dtype=np.int32)
            keep = (y_t != 1) & (y_t != 0)
            y, y_t = y[keep], y_t[keep]
            y_m = np.ones((len(y),), dtype=np.int32)
            if len(y) == 0:
                y = np.zeros((1, 3), dtype=np.float32)
                y_t = np.zeros((1,), dtype=np.int32)
                y_m = np.zeros((1,), dtype=np.int32)

        sample = payload["sample"]
        protein = sample["protein"]
        coords = torch.as_tensor(protein["coords"], dtype=torch.float32, device=device)
        atom_mask = torch.as_tensor(protein["atom_mask"], dtype=torch.int32, device=device)
        labels = torch.as_tensor(protein["chain_labels"], dtype=torch.int32, device=device)
        residue_idx = torch.as_tensor(protein["residue_idx"], dtype=torch.int32, device=device)
        sequence = torch.as_tensor(sample["p_seq"], dtype=torch.int32, device=device)
        x = coords[:, :4]
        mask = atom_mask[:, :4].prod(dim=1)
        xyz_37 = torch.zeros((len(coords), 37, 3), dtype=torch.float32, device=device)
        xyz_37_m = torch.zeros((len(coords), 37), dtype=torch.int32, device=device)
        xyz_37[:, :4] = x
        xyz_37_m[:, :4] = atom_mask[:, :4]
        chain_letters = np.asarray([str(int(x)) for x in labels.detach().cpu().tolist()])
        return {
            "X": x, "mask": mask, "Y": torch.as_tensor(y, device=device),
            "Y_t": torch.as_tensor(y_t, dtype=torch.int32, device=device),
            "Y_m": torch.as_tensor(y_m, dtype=torch.int32, device=device),
            "R_idx": residue_idx, "chain_labels": labels,
            "chain_letters": chain_letters, "chain_list": sorted(set(chain_letters.tolist())),
            "mask_c": [], "S": sequence, "xyz_37": xyz_37, "xyz_37_m": xyz_37_m,
        }, {"mode": "payload_backbone_prody_context_fallback", "official_error": repr(exc)}
