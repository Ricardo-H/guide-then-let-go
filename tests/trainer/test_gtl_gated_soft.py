import pytest
import torch

from verl.trainer.ppo.gtl_gated_soft import GTLSchedule, gated_soft_weights, weighted_opd_advantage


def test_gated_soft_weights_follow_the_legacy_formula():
    """λ_g = q[a + (1-a)(1-pass_rate_g)], a = q/λ_max, broadcast to rows.

    With q=0.4 and λ_max=0.8, a = 0.5.  Group A's two trajectories both fail
    (pass rate 0) so λ_A = 0.4[0.5 + 0.5·1.0] = 0.4; group B passes one of two
    (pass rate 0.5) so λ_B = 0.4[0.5 + 0.5·0.5] = 0.3.  Pass rate is per
    TRAJECTORY, not per row, which is why A's four rows count as two.
    """
    uid = ["A", "A", "A", "A", "B", "B"]
    traj = ["a1", "a1", "a2", "a2", "b1", "b2"]
    scores = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    actual = gated_soft_weights(uid, traj, scores, q_applied=0.4, lambda_max=0.8)
    torch.testing.assert_close(
        actual["group_pass_rate"], torch.tensor([0.0, 0.5], dtype=torch.float64)
    )
    torch.testing.assert_close(
        actual["group_weight"], torch.tensor([0.4, 0.3], dtype=torch.float64)
    )
    torch.testing.assert_close(
        actual["row_weight"],
        torch.tensor([0.4, 0.4, 0.4, 0.4, 0.3, 0.3], dtype=torch.float64),
    )


def test_schedule_is_lagged():
    schedule = GTLSchedule(teacher_score=0.5, ema_beta=0.0)
    assert schedule.value() == 1.0
    record = schedule.observe(0.25)
    assert record["status"] == "OK"
    assert record["q_applied"] == 1.0
    assert record["q_next"] == 0.5
    assert record["handed_off"] is False
    assert schedule.value() == 0.5
    restored = GTLSchedule(teacher_score=0.5, ema_beta=0.0)
    restored.load_state_dict(schedule.state_dict())
    assert restored.value() == 0.5


def test_legacy_v1_state_still_resumes():
    """A pre-window gtl_state.json must load unchanged (schema v1 -> v2)."""
    schedule = GTLSchedule(teacher_score=0.5, ema_beta=0.5)
    schedule.load_state_dict(
        {"version": 1, "teacher_score": 0.5, "ema_beta": 0.5, "ema": 0.829, "q_ratio": 0.0}
    )
    assert schedule.ema == 0.829
    assert schedule.value() == 0.0
    assert schedule.is_handed_off() is False


def test_window_is_trailing_uniform_mean():
    """p_S is the mean of the last `window` OBSERVED scores, one step behind."""
    schedule = GTLSchedule(teacher_score=0.5, window=3)
    assert schedule.value() == 1.0  # cold start: lambda_1 == lambda_max
    for score in (0.1, 0.2, 0.3):
        schedule.observe(score)
    assert schedule.student_score() == pytest.approx(0.2)
    assert schedule.value() == pytest.approx(1 - 0.2 / 0.5)
    schedule.observe(0.6)  # window slides: (0.2+0.3+0.6)/3
    assert schedule.student_score() == pytest.approx(0.3666666, abs=1e-6)


def test_handoff_is_irreversible_and_survives_resume():
    schedule = GTLSchedule(teacher_score=0.5, window=3, handoff=True)
    for step, score in enumerate((0.8, 0.8, 0.8), start=1):
        schedule.observe(score, step=step)
    assert schedule.is_handed_off()
    assert schedule.handoff_step == 3
    assert schedule.value() == 0.0
    # A later collapse must NOT bring the teacher back.
    record = schedule.observe(0.0, step=4)
    assert record["handed_off"] is True
    assert schedule.value() == 0.0
    restored = GTLSchedule(teacher_score=0.5, window=3, handoff=True)
    restored.load_state_dict(schedule.state_dict())
    assert restored.is_handed_off()
    assert restored.value() == 0.0


def test_partial_window_cannot_latch():
    """A partial mean is a higher-variance statistic; it must not decide a
    permanent exit even when it is above the teacher score."""
    schedule = GTLSchedule(teacher_score=0.5, window=5, handoff=True)
    schedule.observe(0.99, step=1)
    assert schedule.value() == 0.0  # q may be 0 ...
    assert not schedule.is_handed_off()  # ... but the latch has not tripped
    for step, score in enumerate((0.0, 0.0, 0.0, 0.0), start=2):
        schedule.observe(score, step=step)
    assert not schedule.is_handed_off()
    assert schedule.value() > 0.0  # teacher is back: nothing was latched


def test_invalid_metric_cannot_trip_the_latch():
    schedule = GTLSchedule(teacher_score=0.5, window=2, handoff=True)
    schedule.observe(0.1, step=1)
    before = schedule.value()
    for bad in (None, float("nan"), 1.5, "oops"):
        record = schedule.observe(bad, step=2)
        assert record["status"] == "INVALID"
    assert not schedule.is_handed_off()
    assert schedule.value() == before


def test_handoff_patience_requires_consecutive_crossings():
    schedule = GTLSchedule(teacher_score=0.5, window=2, handoff=True, handoff_patience=3)
    for step, score in enumerate((0.9, 0.9, 0.0, 0.9, 0.9), start=1):
        schedule.observe(score, step=step)
        if step < 5:
            assert not schedule.is_handed_off(), f"latched too early at step {step}"
    # streak broken at step 3, so three consecutive crossings are never reached
    assert not schedule.is_handed_off()
    for step in (6, 7):
        schedule.observe(0.9, step=step)
    assert schedule.is_handed_off()


def test_handoff_requires_a_window():
    with pytest.raises(ValueError):
        GTLSchedule(teacher_score=0.5, handoff=True)


def test_weighted_opd_advantage_is_a_detached_logp_difference():
    student = torch.tensor([[-1.0, -2.0], [-1.0, -2.0]], requires_grad=True)
    teacher = torch.tensor([[-0.5, -2.5], [-0.5, -2.5]])
    mask = torch.ones_like(student)
    weights = torch.tensor([1.0, 0.0])
    adv, metrics = weighted_opd_advantage(student, teacher, mask, weights)
    # Per-token: row_w * (log p_T - log p_S), zero on the zero-weight row.
    expected = torch.tensor([[0.5, -0.5], [0.0, 0.0]])
    torch.testing.assert_close(adv, expected)
    # Advantage space: no gradient flows back through the student log-probs.
    assert student.grad is None
    assert metrics["gtl/row_weight_mean"] == 0.5
