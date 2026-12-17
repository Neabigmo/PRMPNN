"""Round-3 audit regression tests: formal-config SE(3) evidence, attention boundary
behaviour, honest zero-step semantics and baseline evidence levels."""
import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from prmpnn.model import ModelOptions
from prmpnn.modules import CrossPoseAttention

ROOT = Path(__file__).resolve().parents[1]


def test_fully_masked_cross_pose_attention_outputs_zero():
    torch.manual_seed(7)
    attn = CrossPoseAttention(hidden=32, partner_vocab=4, d_model=16, heads=4)
    with torch.no_grad():
        for p in attn.parameters():
            p.normal_()
    h_self = torch.randn(5, 32)
    h_partner = torch.randn(5, 6, 32)
    belief = torch.randn(5, 6, 4).softmax(-1)
    pose = torch.randn(5, 6, 23)
    none_valid = torch.zeros(5, 6, dtype=torch.bool)
    out = attn(h_self, h_partner, belief, pose, none_valid)
    # A fully masked query means exactly "no cross-chain context"; the biased
    # output projection must not leak a constant into downstream pathways.
    assert torch.count_nonzero(out) == 0
    some_valid = torch.rand(5, 6) > 0.5
    some_valid[0, 0] = True
    out2 = attn(h_self, h_partner, belief, pose, some_valid)
    rows_without_keys = ~some_valid.any(-1)
    assert torch.count_nonzero(out2[rows_without_keys]) == 0


def test_zero_site_steps_returns_uncorrected_prior():
    from tests.runtime_fixture import runtime
    from prmpnn.inference import batch_site_logits, initialize, pin, prepare, decode
    s, t, m, p = runtime("cpu", ModelOptions(site_steps=0, rounds=0))
    with torch.no_grad():
        prep = prepare(m, p, s, t)
        state = initialize(m, prep)
        side = 0
        ids = torch.where(prep.fields[side].gate > 0.1)[0][:1]
        if not ids.numel():
            pytest.skip("no active protein sites in fixture")
        tokens = tuple(tt.clone() for tt in prep.tokens)
        visible = tuple(vv.clone() for vv in prep.visible)
        belief = tuple(pin(tt, vv, qq) for tt, vv, qq in zip(tokens, visible, state.belief))
        base = decode(prep, side, tokens[side], visible[side], state.shift[side])[ids]
        out = batch_site_logits(
            m, prep, side, ids, base, belief, 0,
            tokens=tokens[side][None], visible=visible[side][None], shift=state.shift[side],
        )
    # steps=0 must mean exactly zero local correction: the output is the
    # uncorrected causal prior, bit-identical.
    torch.testing.assert_close(out, base, rtol=0, atol=0)


def test_legacy_baseline_rows_carry_no_inherited_fingerprints(tmp_path):
    from evaluation.evaluate_baselines import align, verify_comparators

    def row(cid="a", sites=1):
        return dict(complex_id=cid, condition="interface_region|joint|alternating/protein",
                    region="interface_5A", seed=20261190, prior=0.5, model=0.9, delta_pp=40.,
                    repairs=1, regressions=0, sites=sites,
                    mask_fp="mm", prior_fp="pp", model_fp="qq")

    bench_row = row()
    reference = {
        "mask_mode": "interface_region", "task": "joint", "decode_policy": "alternating",
        "side": "protein", "complex_id": "a", "seed": 20261190,
        "iface5A_before_acc": 0.5, "iface5A_after_acc": 0.1,
        "iface5A_repairs": 0, "iface5A_regressions": 1,
        "n_iface5A": 1,
    }
    payload = tmp_path / "legacy.json"
    payload.write_text(json.dumps(dict(split="test", raw_records={"NA-MPNN_official": [reference]})))
    with pytest.raises(ValueError, match="four distinct"):
        # other three models absent: the four-baseline requirement fails first
        align([payload], dict(split="test", records=[bench_row]), {"a": "x"})

    for name in ("NA-MPNN_retrained", "LigandMPNN_official", "LigandMPNN_retrained"):
        src = json.loads(payload.read_text())
        src["raw_records"][name] = [dict(reference)]
        payload.write_text(json.dumps(src))
    _, records = align([payload], dict(split="test", records=[bench_row]), {"a": "x"}, return_rows=True)
    for method, rows in records.items():
        for r in rows:
            # The main model's fingerprints must never be inherited: scalar archives
            # cannot prove positional identity.
            assert "mask_fp" not in r and "prior_fp" not in r and "model_fp" not in r
            assert r["evidence"] == "scalar_legacy"
    # LigandMPNN rows are rna-excluded by protocol, so the population check needs
    # protein-only coverage; use a benchmark whose keys are all protein.
    mode = verify_comparators({"records": [bench_row]}, records)
    assert mode == "scalar_legacy"

    # Mixing evidence levels inside one method is incoherent and rejected.
    # Two seeds give distinct population keys; one seed is legacy scalar-only,
    # the other carries fingerprints, within the same method.
    def keyed(seed):
        # joint_random rows are stochastic per seed; deterministic policies would
        # be deduplicated as repeats before the evidence-level check even runs.
        return dict(row(), seed=seed,
                    condition="interface_region|joint|joint_random/protein")
    bench_two = {"records": [keyed(20261190), keyed(20261191)]}
    mixed = {}
    for k in records:
        legacy_half = dict(keyed(20261190), evidence="scalar_legacy", model=0.1)
        fp_half = dict(keyed(20261191), mask_fp="mm", prior_fp="pp", model_fp="zz", model=0.1)
        mixed[k] = [legacy_half, fp_half]
    with pytest.raises(ValueError, match="Mixed evidence"):
        verify_comparators(bench_two, mixed)

    # Genuinely fingerprinted recomputed rows verify at the content level.
    recomputed = {}
    for k, v in records.items():
        r = dict(v[0])
        del r["evidence"]
        r["mask_fp"], r["prior_fp"], r["model_fp"] = "mm", "pp", "zz"
        recomputed[k] = [r]
    assert verify_comparators({"records": [bench_row]}, recomputed) == "content_fingerprint"
    # A forged model fingerprint is not part of the pairing proof but a wrong
    # mask or prior fingerprint is fatal.
    forged = {k: [dict(v[0], mask_fp="xx")] for k, v in recomputed.items()}
    with pytest.raises(ValueError, match="Unmatched"):
        verify_comparators({"records": [bench_row]}, forged)


def test_formal_asymmetric_config_se3_invariance_end_to_end():
    """The formal asymmetric configuration (protein-only pose attention, protein-only
    soft sterics) must be SE(3)-invariant with non-zero trained weights, over the
    full pipeline: initialization logits and final committed sequences."""
    import json as js
    from prmpnn import PRMPNN
    from prmpnn.conformers import ConformerLibrary
    from prmpnn.inference import design_complex, direct_prior, initialize, prepare
    from tests.runtime_fixture import runtime
    from training.trainer import optimization_step

    cfg = js.loads((ROOT / "configs/default.json").read_text(encoding="utf-8"))
    opts = ModelOptions.from_config(cfg)
    s, t, m_small, p = runtime("cpu", ModelOptions())
    lib = m_small.conformers
    m = PRMPNN(lib, opts)
    assert m.parameter_count() == 143432  # the formal asymmetric architecture itself

    # Train a few steps so attention/competition weights are non-zero.
    prep = prepare(m, p, s, t)
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3)
    optimization_step(m, p, s, t, prep.contexts, opt, random.Random(7), prep.fields)
    optimization_step(m, p, s, t, prep.contexts, opt, random.Random(7), prep.fields)

    rot = s.protein.coords.new_tensor([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    tr = s.protein.coords.new_tensor([2.5, -1.5, 3.0])
    xf = lambda pol: replace(pol, coords=torch.where(pol.atom_mask[..., None], pol.coords @ rot.T + tr, 0))
    s_rot = replace(s, id=s.id + "_rot", protein=xf(s.protein), rna=xf(s.rna))
    with torch.no_grad():
        st_a = initialize(m, prepare(m, p, s, t))
        st_b = initialize(m, prepare(m, p, s_rot, t))
        for la, lb in zip(st_a.logits, st_b.logits):
            torch.testing.assert_close(la, lb, rtol=0, atol=2e-3)
        seq_a = design_complex(m, p, s, t)
        seq_b = design_complex(m, p, s_rot, t)
    for ua, ub in zip(seq_a, seq_b):
        assert torch.equal(ua, ub)


def test_competition_attention_switch_isolates_attention_only():
    from prmpnn.modules import CandidateCompetition
    torch.manual_seed(3)
    comp = CandidateCompetition(d_model=16, heads=4)
    with torch.no_grad():
        for prm in comp.parameters():
            prm.normal_()
    x = torch.randn(2, 5, 16)
    full = comp(x)
    comp.attention_enabled = False
    no_attn = comp(x)
    # Disabling attention must change the output (attention was active) while the
    # feed-forward path keeps running (output neither zero nor equal to input).
    assert not torch.allclose(full, no_attn)
    assert torch.count_nonzero(no_attn) > 0
    assert not torch.allclose(no_attn, x)
