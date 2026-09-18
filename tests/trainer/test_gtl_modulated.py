"""Unit tests for GTL modulated row weights (M2 gate x M3 turn-decay shape)."""

import math

import torch

from verl.trainer.ppo.gtl_gated_soft import modulated_row_weights


def _batch(bsz=6, seq=10):
    torch.manual_seed(0)
    s = torch.randn(bsz, seq)
    t = torch.randn(bsz, seq)
    mask = torch.ones(bsz, seq)
    mask[:, 7:] = 0
    return s, t, mask


def test_q_zero_kills_all_weights():
    # global time gate q=0 => every row weight 0 ("global off => OPD off")
    s, t, mask = _batch()
    out = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    uids = ["a", "a", "a", "b", "b", "b"]
    res = modulated_row_weights(
        s, t, mask, out, uids, ["T"] * 6, [0, 1, 2, 0, 1, 2],
        q_applied=0.0, use_gate=True, use_shape=True,
    )
    assert torch.allclose(res["row_weight"], torch.zeros(6))


def test_shape_first_turn_one_and_decays():
    # M3 only: first turn weight == 1, later turns <= 1 (monotone decay)
    s, t, mask = _batch()
    out = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    uids = ["a", "a", "a", "b", "b", "b"]
    steps = [0, 1, 2, 0, 1, 2]
    res = modulated_row_weights(
        s, t, mask, out, uids, ["T"] * 6, steps,
        q_applied=1.0, use_gate=False, use_shape=True,
    )
    rw = res["row_weight"]
    # first turn of each traj (steps==0) has s=1 => row_weight == q == 1
    assert math.isclose(rw[0].item(), 1.0, abs_tol=1e-6)
    assert math.isclose(rw[3].item(), 1.0, abs_tol=1e-6)
    # all weights in (0, 1]
    assert (rw > 0).all() and (rw <= 1.0 + 1e-6).all()


def test_dbar_guard_all_equal_logprobs():
    # student==teacher everywhere => d-bar ~ 0 => shape all 1, no NaN
    bsz, seq = 6, 10
    s = torch.randn(bsz, seq)
    mask = torch.ones(bsz, seq)
    out = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    uids = ["a", "a", "a", "b", "b", "b"]
    res = modulated_row_weights(
        s, s.clone(), mask, out, uids, ["T"] * 6, [0, 1, 2, 0, 1, 2],
        q_applied=1.0, use_gate=False, use_shape=True,
    )
    rw = res["row_weight"]
    assert torch.isfinite(rw).all()
    assert torch.allclose(rw, torch.ones(6), atol=1e-6)


def test_gate_in_unit_interval():
    # M2 only: gate values in [0, 1]
    s, t, mask = _batch()
    out = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    uids = ["a", "a", "a", "b", "b", "b"]
    res = modulated_row_weights(
        s, t, mask, out, uids, ["T"] * 6, [0, 1, 2, 0, 1, 2],
        q_applied=1.0, use_gate=True, use_shape=False,
    )
    rw = res["row_weight"]
    assert (rw >= 0).all() and (rw <= 1.0 + 1e-6).all()


def test_all_success_batch_gate_default():
    # No S-/S+ split => capability unestimable => gate == gate_default (1.0)
    s, t, mask = _batch()
    out = torch.ones(6)  # all success
    uids = ["a", "a", "a", "b", "b", "b"]
    res = modulated_row_weights(
        s, t, mask, out, uids, ["T"] * 6, [0, 1, 2, 0, 1, 2],
        q_applied=1.0, use_gate=True, use_shape=False,
        cap_gate_default=1.0,
    )
    assert res["metrics"]["m2/cap_estimable"] == 0.0
    assert torch.allclose(res["row_weight"], torch.ones(6), atol=1e-6)


def test_final_le_q_multiplicative_discount():
    # row_weight = q * g * s <= q since g,s in [0,1]
    s, t, mask = _batch()
    out = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    uids = ["a", "a", "a", "b", "b", "b"]
    q = 0.7
    res = modulated_row_weights(
        s, t, mask, out, uids, ["T1", "T1", "T1", "T2", "T2", "T2"], [0, 1, 2, 0, 1, 2],
        q_applied=q, use_gate=True, use_shape=True,
    )
    rw = res["row_weight"]
    assert (rw <= q + 1e-6).all()
    assert res["metrics"]["weight/q"] == q


def test_metrics_keys_present():
    s, t, mask = _batch()
    out = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    uids = ["a", "a", "a", "b", "b", "b"]
    res = modulated_row_weights(
        s, t, mask, out, uids, ["T1", "T1", "T1", "T2", "T2", "T2"], [0, 1, 2, 0, 1, 2],
        q_applied=1.0, use_gate=True, use_shape=True,
    )
    m = res["metrics"]
    for k in ["weight/q", "weight/gate_mean", "weight/shape_mean", "weight/final_mean",
              "weight/dbar", "m2/capability", "m3/first_turn_w"]:
        assert k in m, f"missing metric {k}"
