from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import torch

from .common import OFFICIAL_ROOT, official_modules


class ChunkedFeaturesMixin:
    """Memory-bounded wrapper preserving the official NA-MPNN RBF formula.

    The upstream implementation materializes the complete [B,L,K,A,A,16]
    RBF tensor in one broadcast. On the available 8 GB GPU that allocation is
    not possible for the supplied long RNAs. This wrapper computes the exact
    same tensor in residue chunks and concatenates it before the official edge
    projection; it does not change atoms, neighbors, distances, or weights.
    """

    def forward(self, feature_dict):
        X = feature_dict["X"]
        mask = feature_dict["mask"]
        R_idx = feature_dict["R_idx"]
        chain_labels = feature_dict["chain_labels"]
        X_m = feature_dict["X_m"]
        protein_mask = feature_dict["protein_mask"]
        dna_mask = feature_dict["dna_mask"]
        rna_mask = feature_dict["rna_mask"]
        R_polymer_type = feature_dict["R_polymer_type"]
        base = self

        if base.training and (base.protein_augment_eps > 0 or base.dna_augment_eps > 0 or base.rna_augment_eps > 0):
            augment_eps = protein_mask * base.protein_augment_eps + dna_mask * base.dna_augment_eps + rna_mask * base.rna_augment_eps
            X = X + X_m[:, :, :, None] * augment_eps[:, :, None, None] * torch.randn_like(X)

        Ca = X[:, :, base.CA_idx, :]
        N = X[:, :, base.N_idx, :]
        C = X[:, :, base.C_idx, :]
        Cb = base.get_Cb(N, Ca, C, w_a=-0.58273431, w_b=0.56802827, w_c=-0.54067466)
        na_ref_atom = X[:, :, base.na_ref_atom_idx, :]
        if base.include_pred_na_N:
            O4prime = X[:, :, base.O4prime_idx, :]
            C1prime = X[:, :, base.C1prime_idx, :]
            C2prime = X[:, :, base.C2prime_idx, :]
            N_na = base.get_Cb(O4prime, C1prime, C2prime, w_a=-0.56967352, w_b=0.51055973, w_c=-0.53122153)
            augmented_X = (X, Cb[:, :, None, :], N_na[:, :, None, :])
            augmented_X_m = (X_m, protein_mask[:, :, None], (rna_mask + dna_mask)[:, :, None])
        else:
            augmented_X = (X, Cb[:, :, None, :])
            augmented_X_m = (X_m, protein_mask[:, :, None])
        augmented_X = torch.cat(augmented_X, -2)
        augmented_X_m = torch.cat(augmented_X_m, -1)

        _, E_idx = base._dist(Ca + na_ref_atom, mask)
        X_flat = augmented_X.reshape((augmented_X.shape[0], augmented_X.shape[1], -1))
        offset = R_idx[:, :, None] - R_idx[:, None, :]
        offset = torch.gather(offset, 2, E_idx)  # [B,L,K]
        d_chains = ((chain_labels[:, :, None] - chain_labels[:, None, :]) == 0).long()
        E_chains = torch.gather(d_chains, 2, E_idx)
        edge_chunks = []
        for start in range(0, X.shape[1], self.chunk_size):
            end = min(start + self.chunk_size, X.shape[1])
            idx_chunk = E_idx[:, start:end]
            # This is the upstream gather_nodes operation applied only to the
            # current query-residue chunk.
            neighbors_flat = idx_chunk.reshape((idx_chunk.shape[0], -1)).unsqueeze(-1).expand(-1, -1, X_flat.size(2))
            X_g = torch.gather(X_flat, 1, neighbors_flat)
            X_g = X_g.view(list(idx_chunk.shape) + list(augmented_X.shape[-2:]))
            D = torch.sqrt(torch.sum((augmented_X[:, start:end, None, :, None, :] - X_g[:, :, :, None, :, :]) ** 2, -1) + 1e-6)
            RBF_all = base._rbf(D)
            X_m_gathered = torch.gather(
                augmented_X_m.reshape((augmented_X_m.shape[0], augmented_X_m.shape[1], -1)),
                1,
                idx_chunk.reshape((idx_chunk.shape[0], -1)).unsqueeze(-1).expand(-1, -1, augmented_X_m.shape[-1]),
            ).view(list(idx_chunk.shape) + [augmented_X_m.shape[-1]])
            RBF_all = RBF_all * augmented_X_m[:, start:end, None, :, None, None] * X_m_gathered[:, :, :, None, :, None]
            RBF_all = RBF_all.view([X.shape[0], end - start, idx_chunk.shape[2], -1])
            E_positional = base.embeddings(offset[:, start:end].long(), E_chains[:, start:end])
            E_chunk = base.edge_embedding(torch.cat((E_positional, RBF_all), -1))
            edge_chunks.append(base.norm_edges(E_chunk))
        E = torch.cat(edge_chunks, dim=1)
        R_polymer_type_one_hot = torch.nn.functional.one_hot(R_polymer_type, num_classes=base.num_polytypes).float()
        V = base.norm_nodes(base.node_embedding(R_polymer_type_one_hot))
        return V, E, E_idx


def _replace_with_chunked_features(model, official_module, metadata, config):
    base = model.features
    if not hasattr(base, "_get_all_rbf"):
        return model
    feature_cls = type(base)
    kwargs = {
        "edge_features": base.edge_features,
        "node_features": base.node_features,
        "num_positional_embeddings": base.num_positional_embeddings,
        "num_rbf": base.num_rbf,
        "top_k": base.top_k,
        "atom_dict": metadata.atom_dict,
        "polytype_to_int": metadata.polytype_to_int,
        "protein_augment_eps": base.protein_augment_eps,
        "dna_augment_eps": base.dna_augment_eps,
        "rna_augment_eps": base.rna_augment_eps,
        "na_ref_atom": config["model"]["na_ref_atom"],
        "include_pred_na_N": base.include_pred_na_N,
    }
    if "device" in feature_cls.__init__.__code__.co_varnames:
        kwargs["device"] = None
    chunked_cls = type(
        f"Chunked{feature_cls.__name__}",
        (ChunkedFeaturesMixin, feature_cls),
        {},
    )
    replacement = chunked_cls(**kwargs)
    replacement.load_state_dict(base.state_dict())
    replacement.chunk_size = int(config.get("feature_rbf_chunk_size", 128))
    model.features = replacement
    return model


def build_training_model(metadata: Any, config: dict[str, Any], device: torch.device):
    _, na_model_utils = official_modules()
    model_config = config["model"]
    model = na_model_utils.ProteinMPNN(
        node_features=model_config["hidden_dim"],
        edge_features=model_config["hidden_dim"],
        hidden_dim=model_config["hidden_dim"],
        num_encoder_layers=model_config["encoder_layers"],
        num_decoder_layers=model_config["decoder_layers"],
        atom_dict=metadata.atom_dict,
        restype_to_int=metadata.restype_to_int,
        polytype_to_int=metadata.polytype_to_int,
        vocab=model_config["vocab_size"],
        num_letters=model_config["num_letters"],
        k_neighbors=model_config["neighbors"],
        protein_augment_eps=0.0,
        dna_augment_eps=0.0,
        rna_augment_eps=model_config["rna_backbone_noise"],
        dropout=model_config["dropout"],
        decode_protein_first=int(config.get("decode_protein_first", 0)),
        na_ref_atom=model_config["na_ref_atom"],
        include_pred_na_N=model_config["include_pred_na_N"],
        device=device,
    )
    model = _replace_with_chunked_features(model, na_model_utils, metadata, config)
    return model.to(device)


def _load_official_inference_module():
    path = OFFICIAL_ROOT / "inference" / "model_utils.py"
    spec = importlib.util.spec_from_file_location("official_na_mpnn_inference_model_utils", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official inference source: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_inference_model(metadata: Any, config: dict[str, Any], device: torch.device):
    inference_utils = _load_official_inference_module()
    model_config = config["model"]
    model = inference_utils.ProteinMPNN(
        node_features=model_config["hidden_dim"],
        edge_features=model_config["hidden_dim"],
        hidden_dim=model_config["hidden_dim"],
        num_encoder_layers=model_config["encoder_layers"],
        num_decoder_layers=model_config["decoder_layers"],
        atom_dict=metadata.atom_dict,
        restype_to_int=metadata.restype_to_int,
        polytype_to_int=metadata.polytype_to_int,
        vocab=model_config["vocab_size"],
        num_letters=model_config["num_letters"],
        k_neighbors=model_config["neighbors"],
        augment_eps=0.0,
        dropout=model_config["dropout"],
        model_type="na_mpnn",
    )
    model = _replace_with_chunked_features(model, inference_utils, metadata, config)
    return model.to(device)


def load_checkpoint(model: torch.nn.Module, checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    return checkpoint
