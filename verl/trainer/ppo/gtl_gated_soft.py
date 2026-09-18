"""GTL gated-soft coefficient and lagged controller."""

from __future__ import annotations

import math

import torch


def _aggregate(loss_mat: torch.Tensor, loss_mask: torch.Tensor, loss_agg_mode: str) -> torch.Tensor:
    if loss_agg_mode == "token-mean":
        return (loss_mat * loss_mask).sum() / loss_mask.sum().clamp(min=1)
    from verl.trainer.ppo.core_algos import agg_loss

    return agg_loss(loss_mat=loss_mat, loss_mask=loss_mask, loss_agg_mode=loss_agg_mode)


def weighted_reverse_kl_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    row_weights: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> tuple[torch.Tensor, dict]:
    """Reverse KL k3 estimate with detached per-row GTL coefficients."""
    teacher_log_probs = teacher_log_probs.detach()
    row_weights = row_weights.detach().to(student_log_probs).reshape(-1, 1)
    delta = (teacher_log_probs - student_log_probs).clamp(min=-10.0, max=10.0)
    per_token = (torch.exp(delta) - delta - 1.0) * row_weights
    loss = _aggregate(loss_mat=per_token, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
    with torch.no_grad():
        token_counts = response_mask.sum(-1).to(row_weights)
        token_weighted = (row_weights.squeeze(-1) * token_counts).sum() / token_counts.sum().clamp(min=1)
    return loss, {
        "gtl/kd_loss": loss.detach().item(),
        "gtl/row_weight_mean": row_weights.mean().item(),
        "gtl/token_weighted_lambda_mean": token_weighted.item(),
    }


class GTLSchedule:
    """Outcome-gap controller for the OPD weight lambda_t = lambda_max * q_t.

    Two smoothers for the student's current capability p_S are supported.

    ``window == 0`` (legacy, kept so every previously-registered gtl_* method and
    every checkpointed ``gtl_state.json`` still resumes bit-identically):
    ``p_S <- ema_beta*p_S + (1-ema_beta)*R_S``.

    ``window == k > 0`` (the MAIN method, ``ours``): the trailing uniform mean

        p_{S,t}^{(k)} = (1/k) * sum_{i=t-k}^{t-1} R_{S,i}

    over the last ``k`` OBSERVED training success rates.  ``observe()`` is called
    once per step AFTER the update (see ``sod_ray_trainer``), and the weight used
    during step t is the one ``value()`` returns before that call, so the mean
    spans exactly steps t-k..t-1 -- the one-step lag is structural, not a
    convention: step t's own outcome can never determine step t's own weight.

    Why a uniform window rather than the EMA, given the EMA already exists: the
    window feeds an IRREVERSIBLE decision (``handoff``), and an irreversible
    decision needs a low-variance trigger statistic.  At ema_beta=0.5 the EMA's
    effective memory is ~2 steps; per-step ``episode/success_rate`` swings by
    >0.1 between adjacent steps on ALFWorld, so an EMA-driven latch would fire on
    a single lucky batch.

    ``handoff=True`` adds the latch: the first time ``p_S >= p_T`` (after at
    least ``window`` observations, and for ``handoff_patience`` consecutive
    observations), ``handed_off`` is set and q is pinned to 0 forever.  A later
    dip in the student's training success rate does NOT re-enable the teacher.
    ``handed_off`` is persisted, so a resume cannot silently un-latch.
    """

    def __init__(
        self,
        teacher_score: float,
        ema_beta: float = 0.5,
        window: int = 0,
        handoff: bool = False,
        handoff_patience: int = 1,
    ):
        if not 0 < teacher_score <= 1:
            raise ValueError("teacher_score must be in (0, 1]")
        if not 0 <= ema_beta < 1:
            raise ValueError("ema_beta must be in [0, 1)")
        if window < 0:
            raise ValueError("window must be >= 0")
        if handoff and window <= 0:
            raise ValueError("handoff requires a trailing window (window > 0)")
        if handoff_patience < 1:
            raise ValueError("handoff_patience must be >= 1")
        self.teacher_score = float(teacher_score)
        self.ema_beta = float(ema_beta)
        self.window = int(window)
        self.handoff = bool(handoff)
        self.handoff_patience = int(handoff_patience)
        self.ema = None
        self.history: list[float] = []
        self.handed_off = False
        self.handoff_step = None
        self.above_streak = 0
        self.q_ratio = 1.0

    def value(self) -> float:
        """q used for the CURRENT step (computed from steps strictly before it)."""
        return 0.0 if self.handed_off else self.q_ratio

    def is_handed_off(self) -> bool:
        return self.handed_off

    def student_score(self):
        """p_S actually in force, or None before any observation."""
        if self.window > 0:
            return sum(self.history) / len(self.history) if self.history else None
        return self.ema

    def state_dict(self) -> dict:
        return {
            "version": 2,
            "teacher_score": self.teacher_score,
            "ema_beta": self.ema_beta,
            "ema": self.ema,
            "q_ratio": self.q_ratio,
            "window": self.window,
            "history": list(self.history),
            "handoff": self.handoff,
            "handoff_patience": self.handoff_patience,
            "handed_off": self.handed_off,
            "handoff_step": self.handoff_step,
            "above_streak": self.above_streak,
        }

    def load_state_dict(self, state: dict) -> None:
        if not math.isclose(float(state["teacher_score"]), self.teacher_score, rel_tol=0, abs_tol=1e-12):
            raise ValueError("GTL teacher_score differs from the resumed state")
        if not math.isclose(float(state["ema_beta"]), self.ema_beta, rel_tol=0, abs_tol=1e-12):
            raise ValueError("GTL ema_beta differs from the resumed state")
        if int(state.get("window", 0)) != self.window:
            raise ValueError("GTL window differs from the resumed state")
        if bool(state.get("handoff", False)) != self.handoff:
            raise ValueError("GTL handoff differs from the resumed state")
        self.ema = None if state.get("ema") is None else float(state["ema"])
        self.q_ratio = float(state.get("q_ratio", 1.0))
        self.history = [float(x) for x in state.get("history", [])][-self.window :] if self.window else []
        self.handed_off = bool(state.get("handed_off", False))
        self.handoff_step = state.get("handoff_step", None)
        self.above_streak = int(state.get("above_streak", 0))

    def observe(self, score, step: int | None = None) -> dict:
        """Fold one step's training success rate in and recompute q for the next step."""
        applied = self.value()
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = None
        if score is None or not math.isfinite(score) or not 0 <= score <= 1:
            # A missing/garbage train metric must never move an irreversible latch.
            return {
                "status": "INVALID",
                "q_applied": applied,
                "q_next": self.value(),
                "p_student": self.student_score(),
                "handed_off": self.handed_off,
            }

        if self.window > 0:
            self.history.append(score)
            if len(self.history) > self.window:
                self.history = self.history[-self.window :]
            p_student = sum(self.history) / len(self.history)
            warm = len(self.history) >= self.window
        else:
            self.ema = score if self.ema is None else self.ema_beta * self.ema + (1 - self.ema_beta) * score
            p_student = self.ema
            warm = True

        self.q_ratio = max(1 - p_student / self.teacher_score, 0.0)

        if self.handoff and not self.handed_off:
            # Only a full window may trip the latch: a partial mean is a different
            # (higher-variance) statistic and must not decide a permanent exit.
            if warm and p_student >= self.teacher_score:
                self.above_streak += 1
            else:
                self.above_streak = 0
            if self.above_streak >= self.handoff_patience:
                self.handed_off = True
                self.handoff_step = step

        return {
            "status": "OK",
            "q_applied": applied,
            "q_next": self.value(),
            "p_student": p_student,
            "handed_off": self.handed_off,
        }


def gated_soft_weights(
    row_uid,
    traj_uid,
    terminal_outcome_or_reward: torch.Tensor,
    *,
    q_applied: float,
    lambda_max: float,
    score_mode: str = "legacy",
    teacher_score: float = 0.5,
    score_temp: float = 0.15,
) -> dict[str, torch.Tensor]:
    """Compute the per-group KD weight λ_g and broadcast it to rows.

    ``score_mode`` selects the LOCAL (per-group) term:

      "legacy"  -- λ_g = q[a+(1-a)(1-pass_rate_g)], a = q/λ_max.  The original
        gated_soft weight.  Its local factor ``1-pass_rate_g`` is the teacher's
        expected advantage under the implicit assumption ``p_T ≡ 1`` (teacher is
        omniscient), so it never reaches 0 while the student is imperfect: run at
        q=0 (the ``local_soft`` ablation) its floor is ``1-max(pass_rate)``, and
        it keeps pulling the student toward the teacher for the whole run.

      "teacher_adv" -- λ_g = λ_max · relu(p_T - pass_rate_g)/p_T.  Drops the
        omniscience assumption and uses the MEASURED teacher score ``p_T``
        (``algorithm.gtl.teacher_score``, already required by GTLSchedule -- no
        new hyperparameter).  ``relu(p_T - p_S,g)`` is the teacher's expected
        advantage on group g, i.e. the policy-improvement condition: imitate only
        where the teacher's expected return exceeds the student's.  Reduces to
        ``legacy``'s local factor when ``p_T = 1``.  Self-extinguishing: the
        weight hits exactly 0 per group once the student passes the teacher
        there, with NO time schedule, so the local component keeps owning WHICH
        group while the global gate keeps owning WHEN.

      "teacher_adv_soft" -- σ((p_T - pass_rate_g)/T), the smooth counterpart.
        Insurance against ``teacher_adv`` zeroing every group too early (the
        failure that killed ``relu(δ_g)``); decays toward 0 instead of clamping.

      "local_flat" -- the DOSE-MATCHED CONTROL for ``legacy``.  Identical
        formula, but ``1-pass_rate_g`` is replaced by its batch mean
        ``mean_g(1-pass_rate_g)``, so every group in a step gets the same weight.
        Per-step total dose equals ``legacy``'s exactly (the formula is linear in
        ``score`` and the mean is preserved when groups are equal-sized), while
        all between-group variation is removed.  ``global_only -> local_flat``
        therefore isolates the DOSE effect of the local term and
        ``local_flat -> legacy`` isolates its SELECTIVITY effect; without this
        arm the two are confounded and the ablation cannot attribute the gain.

    Returns ``group_score`` = the local factor actually used, so callers can log
    how much of the batch the local term has switched off.
    """
    outcome = torch.as_tensor(terminal_outcome_or_reward).detach().reshape(-1)
    n = outcome.numel()
    if n == 0:
        raise ValueError("batch must contain at least one row")
    if not torch.isfinite(outcome).all():
        raise ValueError("terminal outcomes/rewards must be finite")
    if not (0 <= q_applied <= lambda_max) or lambda_max < 0:
        raise ValueError("require 0 <= q_applied <= lambda_max")
    if score_mode not in ("legacy", "teacher_adv", "teacher_adv_soft", "local_flat"):
        raise ValueError(f"unknown score_mode: {score_mode}")
    if score_mode not in ("legacy", "local_flat") and not 0 < teacher_score <= 1:
        raise ValueError("teacher_score must be in (0, 1] for teacher_adv modes")
    if score_mode == "teacher_adv_soft" and score_temp <= 0:
        raise ValueError("score_temp must be > 0")
    groups = list(row_uid.detach().cpu().reshape(-1).tolist() if isinstance(row_uid, torch.Tensor) else row_uid)
    trajectories = list(traj_uid.detach().cpu().reshape(-1).tolist() if isinstance(traj_uid, torch.Tensor) else traj_uid)
    if len(groups) != n or len(trajectories) != n:
        raise ValueError("row_uid and traj_uid must match the row count")

    def key(value):
        return type(value).__qualname__, repr(value)

    group_keys = [key(value) for value in groups]
    trajectory_keys = [key(value) for value in trajectories]
    names = sorted(set(group_keys))
    group_index = {name: index for index, name in enumerate(names)}
    records = {}
    outcome_cpu = outcome.to(device="cpu", dtype=torch.float64)
    for index, (group, trajectory) in enumerate(zip(group_keys, trajectory_keys)):
        success = bool(float(outcome_cpu[index]) > 0)
        if trajectory in records:
            old_group, old_success = records[trajectory]
            if old_group != group:
                raise ValueError("one traj_uid occurs in multiple groups")
            records[trajectory] = group, old_success or success
        else:
            records[trajectory] = group, success

    group_success = [[] for _ in names]
    for trajectory in sorted(records):
        group, success = records[trajectory]
        group_success[group_index[group]].append(success)
    pass_rate = torch.tensor(
        [sum(values) / len(values) for values in group_success], dtype=torch.float64, device=outcome.device
    )
    score = 1 - pass_rate
    q = float(q_applied)
    cap = float(lambda_max)
    if score_mode in ("legacy", "local_flat"):
        if score_mode == "local_flat":
            # Dose-matched control: same formula, but the per-group local factor
            # is flattened to its batch mean.  ``q*(a+(1-a)*score)`` is affine in
            # ``score``, so replacing score by its mean leaves the batch-mean
            # weight unchanged -- identical dose, zero between-group variation.
            score = score.mean().expand_as(score)
        a = q / cap if cap > 0 else 0.0
        group_weight = (q * (a + (1 - a) * score)).detach()
    else:
        p_t = float(teacher_score)
        if score_mode == "teacher_adv":
            # relu(p_T - p_S,g)/p_T -- teacher's expected advantage, clipped at 0.
            score = torch.clamp(p_t - pass_rate, min=0.0) / p_t
        else:
            # sigmoid((p_T - p_S,g)/T) -- same ordering, no hard cutoff.
            score = torch.sigmoid((p_t - pass_rate) / float(score_temp))
        # Pure per-group local factor in [0, 1]. The caller multiplies in the
        # global gate q_applied, which ALREADY carries lambda_max, so lambda_max
        # must NOT be applied here as well (it would be squared).
        group_weight = score.detach()
    row_group_index = torch.tensor([group_index[group] for group in group_keys], device=outcome.device)
    row_weight = group_weight[row_group_index].detach()
    return {
        "row_weight": row_weight,
        "group_weight": group_weight,
        "group_pass_rate": pass_rate.detach(),
        "group_score": score.detach(),
        "row_group_index": row_group_index.detach(),
    }


def modulated_row_weights(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    terminal_outcome: torch.Tensor,
    traj_uids,
    task_uids,
    turn_steps,
    *,
    q_applied: float,
    use_gate: bool,
    use_shape: bool,
    cap_kappa: float = 0.2,
    cap_gate_level: str = "task",
    cap_gate_default: float = 1.0,
    cap_success_thresh: float = 0.0,
    dbar_eps: float = 1e-6,
    shape_mode: str = "adaptive",
    shape_c: float = 0.0,
    shape_normalize: bool = False,
    shape_shuffle: bool = False,
    cap_residualize_turn: bool = False,
    cap_turn_bucket: int = 3,
    keep_pass_rate: bool = False,
    row_uid=None,
    lambda_max: float = 1.0,
    score_mode: str = "legacy",
    teacher_score: float = 0.5,
    score_temp: float = 0.15,
    return_per_turn: bool = False,
) -> dict:
    """GTL row weight modulated by M2 (capability gate) and/or M3 (turn decay).

    Reuses the GTL global time-gate q(t). Two composition modes:

      keep_pass_rate=False (legacy):  row_w = q_applied * g_i * s_{i,t}
        Replaces the GTL group weight (1-pass_rate_g) outright. Since g and s are
        [0,1] discounts this can only REMOVE dose, and in the live runs it removed
        essentially all of it (weight/final_mean ~= 0.0009) -> the method
        degenerated to plain GRPO with the teacher's compute wasted.

      keep_pass_rate=True (fix):      row_w = lambda_g * g_i * s_{i,t}
        where lambda_g = q[a+(1-a)(1-pass_rate_g)] is the UNMODIFIED
        gtl_gated_soft weight. M2/M3 become modulators ON TOP of the validated
        baseline rather than replacements for it, so the worst case is the
        baseline, not GRPO. With shape_normalize the shape is a pure
        redistribution and the total dose is exactly the baseline's.

    Modulators:
      - g_i (M2): teacher-credibility gate in [0, 1] from the success/failure
        divergence gap (compute_capability_gate_vector). Trajectory/task-level.
      - s_{i,t} (M3): turn-level credibility shape. shape_mode="adaptive" is the
        legacy (degenerate) exp(-D_{i,<t}/d-bar); "progress" is the fix,
        exp(-shape_c*D_{i,<t}/D_i,total), whose exponent is length- and
        scale-invariant.

    q_applied=0 (student caught up) or either modulator 0 -> the row's KD term
    vanishes ("global off => OPD off").

    Args:
        student_log_probs, teacher_log_probs, response_mask: (bsz, seq_len).
        terminal_outcome: (bsz,) per-row terminal reward (M2 success labels).
        traj_uids, task_uids, turn_steps: grouping/ordering (may be None).
        q_applied: GTLSchedule.value() * lambda_max (global time gate).
        use_gate, use_shape: enable M2 / M3.
        cap_*: capability-gate params. dbar_eps: M3 adaptive-scale guard.
        shape_mode: "adaptive" (legacy) or "progress" (relative-progress fix).
        shape_c: progress-decay strength; 0 => s == 1 (exact no-op).
        shape_normalize: rescale s to mean 1 within each trajectory (dose-preserving).
        shape_shuffle: permute s within each trajectory. CONTROL ONLY — preserves
            the per-trajectory dose and the shape's marginal distribution while
            destroying its alignment to turn order. If this matches the real
            shape, the ordering carries no signal.
        keep_pass_rate: multiply onto lambda_g instead of replacing it (needs row_uid).
        row_uid: group uid per row, required when keep_pass_rate=True.
        lambda_max: GTL cap, for reconstructing lambda_g.

    Returns:
        dict with "row_weight" (bsz,) and weight/*, m2/*, m3/* diagnostics.
    """
    from verl.trainer.ppo.sod_utils import (
        compute_capability_gate_vector,
        compute_credibility_shape_vector,
    )

    bsz = response_mask.shape[0]
    device = student_log_probs.device
    ntok = response_mask.float().sum(dim=1)  # (bsz,)
    metrics: dict = {}

    # ---- M2: capability gate g_i ----
    if use_gate:
        g_vec, cap_metrics = compute_capability_gate_vector(
            student_log_probs=student_log_probs,
            teacher_log_probs=teacher_log_probs,
            response_mask=response_mask,
            traj_outcomes=terminal_outcome,
            traj_uids=traj_uids,
            task_uids=task_uids,
            gate_level=cap_gate_level,
            kappa=cap_kappa,
            gate_default=cap_gate_default,
            success_thresh=cap_success_thresh,
            turn_steps=turn_steps,
            residualize_turn=cap_residualize_turn,
            turn_bucket=cap_turn_bucket,
        )
        g_vec = g_vec.to(device)
        metrics["m2/capability"] = cap_metrics.get("cap/capability", 0.0)
        metrics["m2/cap_estimable"] = cap_metrics.get("cap/capability_estimable", 0.0)
        metrics["m2/kl_fail_mean"] = cap_metrics.get("cap/kl_fail_mean", 0.0)
        metrics["m2/kl_succ_mean"] = cap_metrics.get("cap/kl_success_mean", 0.0)
    else:
        g_vec = torch.ones(bsz, device=device)

    # ---- M3: turn-level credibility shape s_{i,t} ----
    cred_log = []
    if use_shape:
        m_vec, dbar, cred_log = compute_credibility_shape_vector(
            student_log_probs=student_log_probs,
            teacher_log_probs=teacher_log_probs,
            response_mask=response_mask,
            traj_advantages=torch.zeros(bsz),  # unused (use_outcome_factor=False)
            traj_uids=traj_uids,
            turn_steps=turn_steps,
            scale_mode=shape_mode,
            dbar_eps=dbar_eps,
            use_outcome_factor=False,
            shape_c=shape_c,
            normalize_within_traj=shape_normalize,
        )
        if shape_shuffle:
            # Control: permute s within each trajectory (same dose, same marginal
            # distribution, ordering destroyed). Deterministic per-trajectory seed
            # so the run is reproducible.
            for li in cred_log:
                idxs = li.get("indices", [])
                if len(idxs) < 2:
                    continue
                gen = torch.Generator().manual_seed(abs(hash(li["traj_uid"])) % (2**31))
                perm = torch.randperm(len(idxs), generator=gen)
                vals = m_vec[idxs].clone()
                for pos, ridx in enumerate(idxs):
                    m_vec[ridx] = vals[perm[pos]]
                li["m_values"] = [float(m_vec[i].item()) for i in idxs]
        s_vec = m_vec.to(device)
        metrics["weight/dbar"] = dbar
        # first-turn vs later-turn shape (decay evidence)
        first_ms = [li["m_values"][0] for li in cred_log if li["m_values"]]
        later_ms = [m for li in cred_log for m in li["m_values"][1:]]
        if first_ms:
            metrics["m3/first_turn_w"] = sum(first_ms) / len(first_ms)
        if later_ms:
            metrics["m3/later_turn_w"] = sum(later_ms) / len(later_ms)
        if first_ms and later_ms:
            fm = sum(first_ms) / len(first_ms)
            lm = sum(later_ms) / len(later_ms)
            metrics["m3/decay_ratio"] = lm / fm if fm > 1e-8 else 0.0
    else:
        s_vec = torch.ones(bsz, device=device)

    # ---- Base weight: either the bare global gate q, or the full validated
    # gtl_gated_soft lambda_g = q[a+(1-a)(1-pass_rate_g)]. Modulating lambda_g
    # (keep_pass_rate=True) means the worst case is the baseline, not GRPO.
    if keep_pass_rate:
        if row_uid is None or traj_uids is None:
            raise ValueError("keep_pass_rate=True requires row_uid and traj_uids")
        base = gated_soft_weights(
            row_uid,
            traj_uids,
            terminal_outcome,
            q_applied=q_applied,
            lambda_max=lambda_max,
            score_mode=score_mode,
            teacher_score=teacher_score,
            score_temp=score_temp,
        )
        if score_mode != "legacy":
            # The teacher_adv local term is a pure per-group factor, so the global
            # gate has to be applied here rather than inside gated_soft_weights.
            metrics["weight/local_score_mean"] = base["group_score"].mean().item()
            metrics["weight/local_zero_frac"] = (
                (base["group_score"] <= 1e-9).double().mean().item()
            )
            base = base["row_weight"].to(device).float() * float(q_applied)
        else:
            base = base["row_weight"].to(device).float()
        metrics["weight/pass_rate_mean"] = base.mean().item()
    else:
        base = torch.full((bsz,), float(q_applied), device=device)

    row_weight = (base * g_vec * s_vec).detach()

    # ---- weight/* diagnostics (token-count weighted over rows) ----
    def _wstats(v: torch.Tensor, prefix: str) -> None:
        valid = ntok > 0
        if valid.any():
            w = ntok[valid]
            vv = v[valid]
            mean = (vv * w).sum() / w.sum()
            metrics[f"{prefix}_mean"] = mean.item()
            metrics[f"{prefix}_min"] = vv.min().item()
            metrics[f"{prefix}_max"] = vv.max().item()
        else:
            metrics[f"{prefix}_mean"] = 0.0
            metrics[f"{prefix}_min"] = 0.0
            metrics[f"{prefix}_max"] = 0.0

    metrics["weight/q"] = float(q_applied)
    if use_gate:
        _wstats(g_vec, "weight/gate")
    if use_shape:
        _wstats(s_vec, "weight/shape")
    _wstats(row_weight, "weight/final")

    result = {"row_weight": row_weight, "metrics": metrics}

    if return_per_turn:
        # Per-turn detail for offline M3 counterfactual validation: aligns each
        # turn (row) to traj_uid/turn_step and records D_{<t}, d_k, s, g, signed
        # rkl, success. The counterfactual success increment (replace student turn
        # with teacher action) is measured OUT-OF-BAND by a separate re-rollout
        # harness; this table is the aligned turn-weight side of that comparison.
        signed_diff = ((teacher_log_probs - student_log_probs) * response_mask.float()).sum(dim=1)
        rkl = (signed_diff / ntok.clamp(min=1)).detach().cpu()  # mean signed (T-S) per row
        outcome = terminal_outcome.detach().float().reshape(-1).cpu()
        g_cpu = g_vec.detach().cpu()
        s_cpu = s_vec.detach().cpu()
        rw_cpu = row_weight.detach().cpu()
        ts = list(turn_steps) if turn_steps is not None else [0] * bsz
        tu = list(traj_uids) if traj_uids is not None else [f"sample_{i}" for i in range(bsz)]
        # map row index -> D_prefix / d_k from cred_log (M3 shape), else 0
        Dmap, dmap = {}, {}
        for li in cred_log:
            for pos, ridx in enumerate(li.get("indices", [])):
                Dmap[ridx] = li["D_prefix"][pos]
                dmap[ridx] = li["d_values"][pos]
        per_turn = []
        for i in range(bsz):
            if ntok[i].item() <= 0:
                continue
            per_turn.append({
                "traj_uid": str(tu[i]),
                "turn_step": int(ts[i]) if ts[i] is not None else 0,
                "D_prefix": float(Dmap.get(i, 0.0)),
                "d_k": float(dmap.get(i, 0.0)),
                "s": float(s_cpu[i].item()),
                "g": float(g_cpu[i].item()),
                "row_weight": float(rw_cpu[i].item()),
                "signed_rkl": float(rkl[i].item()),
                "success": bool(outcome[i].item() > cap_success_thresh),
            })
        result["per_turn"] = per_turn

    return result
