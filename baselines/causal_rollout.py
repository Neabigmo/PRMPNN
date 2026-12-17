"""Fixed-weight, prefix-only decoders for the external baselines."""
import torch

def _na_mpnn_freerunning_greedy(
    model,
    feature: dict,
    p_len: int,
    r_len: int,
    p_design: torch.Tensor,
    r_design: torch.Tensor,
    p_rank: torch.Tensor,
    r_rank: torch.Tensor,
    bench_to_na: torch.Tensor,
    na_to_bench: torch.Tensor,
    rna_na_cols: torch.Tensor,
    mask_partner: torch.Tensor | None = None,
    protein_rollout: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact step-by-step causal free-running greedy rollout for NA-MPNN."""
    from na_model_utils import cat_neighbors_nodes, gather_nodes

    device = feature["S"].device
    S_true = feature["S"].clone()
    if mask_partner is not None and mask_partner.any():
        S_true[0, mask_partner] = model.mask_token

    full_mask = feature["mask"].float()  # [1, L]
    B, L = S_true.shape
    assert B == 1 and L == p_len + r_len

    design_all = torch.cat([p_design.bool().to(device), r_design.bool().to(device)])
    S_true = S_true.masked_fill(design_all[None], 0)
    V, E, E_idx = model.features(dict(feature, S=S_true.clone()))
    h_V = model.W_v(V)
    h_E = model.W_e(E)
    mask_attend_enc = gather_nodes(full_mask.unsqueeze(-1), E_idx).squeeze(-1)
    mask_attend_enc = full_mask.unsqueeze(-1) * mask_attend_enc
    for layer in model.encoder_layers:
        h_V, h_E = layer(h_V, h_E, E_idx, full_mask, mask_attend_enc)

    ranks_all = torch.cat([p_rank.long().to(device), r_rank.long().to(device)])

    # Fixed context residues decode first (order_value=0, stable order), followed by
    # designed residues in exact combined rank order (1 .. N_design).
    order_value = torch.where(
        design_all,
        ranks_all.float() + 1.0,
        torch.zeros_like(ranks_all, dtype=torch.float32),
    )[None, :]  # [1, L]
    decoding_order = torch.argsort(order_value, dim=-1, stable=True)  # [1, L]

    ranks = decoding_order.argsort(dim=-1)
    neighbor_ranks = ranks.gather(1, E_idx.flatten(1)).view_as(E_idx)
    mask_attend = (neighbor_ranks < ranks[..., None]).float().unsqueeze(-1)
    mask_1d = full_mask.view(1, L, 1, 1)
    mask_bw = mask_1d * mask_attend
    mask_fw = mask_1d * (1.0 - mask_attend)

    h_S = torch.zeros_like(h_V)
    S = torch.full((1, L), int(model.mask_token), dtype=torch.long, device=device)
    h_V_stack = [h_V] + [torch.zeros_like(h_V) for _ in range(len(model.decoder_layers))]

    h_EX_enc = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_enc_fw = mask_fw * cat_neighbors_nodes(h_V, h_EX_enc, E_idx)

    p_cols = bench_to_na[:20].to(device)
    if protein_rollout is not None:
        protein_rollout = protein_rollout.to(device=device, dtype=torch.long)
        if protein_rollout.shape != (p_len,) or ((protein_rollout < 0) | (protein_rollout >= 20)).any():
            raise ValueError("external protein rollout must cover the canonical protein alphabet")
    n_fixed = int((~design_all).sum().item())

    # Vectorized exact prefix pass for all fixed (~design) context residues simultaneously!
    if n_fixed > 0:
        fix_idx = decoding_order[0, :n_fixed]  # [n_fixed]
        S[0, fix_idx] = S_true[0, fix_idx]
        h_S[:, fix_idx, :] = model.W_s(S_true[:, fix_idx])
        E_idx_f = E_idx[:, fix_idx, :]
        h_E_f = h_E[:, fix_idx, :, :]
        h_ES_f = cat_neighbors_nodes(h_S, h_E_f, E_idx_f)
        h_EXV_enc_f = h_EXV_enc_fw[:, fix_idx, :, :]
        mask_bw_f = mask_bw[:, fix_idx, :, :]
        mask_f = full_mask[:, fix_idx]
        for l_idx, layer in enumerate(model.decoder_layers):
            h_ESV_dec_f = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_f, E_idx_f)
            h_V_f = h_V_stack[l_idx][:, fix_idx, :]
            h_ESV_f = mask_bw_f * h_ESV_dec_f + h_EXV_enc_f
            h_V_stack[l_idx + 1][:, fix_idx, :] = layer(h_V_f, h_ESV_f, mask_V=mask_f)

    # Stepwise free-running rollout ONLY over designed positions (n_fixed .. L-1)!
    for t_step in range(n_fixed, L):
        pos = int(decoding_order[0, t_step].item())
        mask_t = full_mask[:, pos]  # [1]

        E_idx_t = E_idx[:, pos : pos + 1, :]
        h_E_t = h_E[:, pos : pos + 1, :, :]
        h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
        h_EXV_enc_t = h_EXV_enc_fw[:, pos : pos + 1, :, :]
        mask_bw_t = mask_bw[:, pos : pos + 1, :, :]

        for l_idx, layer in enumerate(model.decoder_layers):
            h_ESV_dec_t = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_t, E_idx_t)
            h_V_t = h_V_stack[l_idx][:, pos : pos + 1, :]
            h_ESV_t = mask_bw_t * h_ESV_dec_t + h_EXV_enc_t
            out_t = layer(h_V_t, h_ESV_t, mask_V=mask_t)
            h_V_stack[l_idx + 1][:, pos : pos + 1, :] = out_t

        logits_t = model.W_out(h_V_stack[-1][:, pos, :])[0]  # [33]
        if pos < p_len:
            sub_lg = logits_t.index_select(0, p_cols)  # [20] in benchmark order
            pred_bench = int(sub_lg.argmax().item()) if protein_rollout is None else int(protein_rollout[pos])
            s_tok = int(p_cols[pred_bench].item())
        else:
            sub_lg = logits_t.index_select(0, rna_na_cols)  # [4] in A,C,G,U order
            pred_rna = int(sub_lg.argmax().item())
            s_tok = int(rna_na_cols[pred_rna].item())

        S[0, pos] = s_tok
        s_tok_t = torch.tensor([s_tok], dtype=torch.long, device=device)
        h_S[:, pos, :] = model.W_s(s_tok_t)

    pred_p_na = S[0, :p_len]
    pred_r_na = S[0, p_len:]
    pred_p_bench = na_to_bench.to(device)[pred_p_na].clamp(0, 19)
    # rna_na_cols = [21, 22, 23, 24] -> 0, 1, 2, 3
    pred_r_bench = (pred_r_na - int(rna_na_cols[0].item())).clamp(0, 3)
    return pred_p_bench, pred_r_bench


@torch.no_grad()
def _ligandmpnn_freerunning_greedy(
    model,
    features: dict,
    p_design: torch.Tensor,
    p_rank: torch.Tensor,
    cat_neighbors_nodes_fn,
) -> torch.Tensor:
    """Exact step-by-step causal free-running greedy rollout (T=0) for LigandMPNN."""
    cat_neighbors_nodes = cat_neighbors_nodes_fn

    S_true = features["S"].long()  # [1, L]
    mask = features["mask"].float()  # [1, L]
    B, L = S_true.shape
    device = S_true.device
    des = p_design.bool().to(device)
    rk = p_rank.long().to(device)

    S_true = S_true.masked_fill(des[None], 0)
    h_V, h_E, E_idx = model.encode(dict(features, S=S_true.clone()))

    order_val = torch.where(
        des,
        rk.float() + 1.0,
        torch.zeros_like(rk, dtype=torch.float32),
    )[None, :]
    decoding_order = torch.argsort(order_val, dim=-1, stable=True)  # [1, L]

    ranks = decoding_order.argsort(dim=-1)
    neighbor_ranks = ranks.gather(1, E_idx.flatten(1)).view_as(E_idx)
    mask_attend = (neighbor_ranks < ranks[..., None]).float().unsqueeze(-1)
    mask_1d = mask.view(1, L, 1, 1)
    mask_bw = mask_1d * mask_attend
    mask_fw = mask_1d * (1.0 - mask_attend)

    h_S = torch.zeros_like(h_V)
    S = torch.full((1, L), 20, dtype=torch.long, device=device)
    h_V_stack = [h_V] + [torch.zeros_like(h_V) for _ in range(len(model.decoder_layers))]

    h_EX_enc = cat_neighbors_nodes(torch.zeros_like(h_S), h_E, E_idx)
    h_EXV_enc_fw = mask_fw * cat_neighbors_nodes(h_V, h_EX_enc, E_idx)

    n_fixed = int((~des).sum().item())
    if n_fixed > 0:
        fix_idx = decoding_order[0, :n_fixed]
        S[0, fix_idx] = S_true[0, fix_idx]
        h_S[:, fix_idx, :] = model.W_s(S_true[:, fix_idx])
        E_idx_f = E_idx[:, fix_idx, :]
        h_E_f = h_E[:, fix_idx, :, :]
        h_ES_f = cat_neighbors_nodes(h_S, h_E_f, E_idx_f)
        h_EXV_enc_f = h_EXV_enc_fw[:, fix_idx, :, :]
        mask_bw_f = mask_bw[:, fix_idx, :, :]
        mask_f = mask[:, fix_idx]
        for l_idx, layer in enumerate(model.decoder_layers):
            h_ESV_dec_f = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_f, E_idx_f)
            h_V_f = h_V_stack[l_idx][:, fix_idx, :]
            h_ESV_f = mask_bw_f * h_ESV_dec_f + h_EXV_enc_f
            h_V_stack[l_idx + 1][:, fix_idx, :] = layer(h_V_f, h_ESV_f, mask_V=mask_f)

    for t_step in range(n_fixed, L):
        pos = int(decoding_order[0, t_step].item())
        mask_t = mask[:, pos]

        E_idx_t = E_idx[:, pos : pos + 1, :]
        h_E_t = h_E[:, pos : pos + 1, :, :]
        h_ES_t = cat_neighbors_nodes(h_S, h_E_t, E_idx_t)
        h_EXV_enc_t = h_EXV_enc_fw[:, pos : pos + 1, :, :]
        mask_bw_t = mask_bw[:, pos : pos + 1, :, :]

        for l_idx, layer in enumerate(model.decoder_layers):
            h_ESV_dec_t = cat_neighbors_nodes(h_V_stack[l_idx], h_ES_t, E_idx_t)
            h_V_t = h_V_stack[l_idx][:, pos : pos + 1, :]
            h_ESV_t = mask_bw_t * h_ESV_dec_t + h_EXV_enc_t
            h_V_stack[l_idx + 1][:, pos : pos + 1, :] = layer(h_V_t, h_ESV_t, mask_V=mask_t)

        logits_t = model.W_out(h_V_stack[-1][:, pos, :])[0, :20]  # omit X(20)
        s_tok = int(logits_t.argmax().item())

        S[0, pos] = s_tok
        s_tok_t = torch.tensor([s_tok], dtype=torch.long, device=device)
        h_S[:, pos, :] = model.W_s(s_tok_t)

    return S[0].clamp(0, 19)
