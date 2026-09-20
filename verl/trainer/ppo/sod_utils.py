"""
SOD (Step-wise On-policy Distillation) utilities.

Implements:
1. Step boundary extraction from response_mask (multi-turn agent turns).
2. Step-wise adaptive OPD weight computation (w_k).
3. OPD advantage fusion (gated β or step-wise weighted).

Reference: SOD paper (arXiv:2605.07725)
"""

import math
import torch
from typing import Optional

from verl.utils.torch_functional import masked_mean


def _masked_signed_stats(
    tensor: torch.Tensor,
    response_mask: torch.Tensor,
    prefix: str,
) -> dict:
    """Compute signed mean/std/min/max plus absolute-mean over masked tokens.

    Only positions where response_mask > 0 contribute. If no valid tokens exist,
    all stats fall back to 0.0 to avoid NaN polluting wandb plots.

    Args:
        tensor: (bsz, seq_len) tensor of per-token values (e.g. opd_term, rl_term).
        response_mask: (bsz, seq_len) binary mask, 1 for valid response tokens.
        prefix: metric key prefix, e.g. "hybrid/opd" -> emits
            "hybrid/opd_mean", "hybrid/opd_std", "hybrid/opd_min",
            "hybrid/opd_max", "hybrid/opd_abs_mean".

    Returns:
        dict of float metrics.
    """
    out: dict = {}
    with torch.no_grad():
        mask_bool = response_mask.bool()
        valid = tensor[mask_bool]
        n_valid = valid.numel()
        if n_valid == 0:
            out[f"{prefix}_mean"] = 0.0
            out[f"{prefix}_std"] = 0.0
            out[f"{prefix}_min"] = 0.0
            out[f"{prefix}_max"] = 0.0
            out[f"{prefix}_abs_mean"] = 0.0
            return out
        valid_f = valid.float()
        out[f"{prefix}_mean"] = valid_f.mean().item()
        # unbiased=False to be consistent across small batches
        out[f"{prefix}_std"] = (
            valid_f.std(unbiased=False).item() if n_valid > 1 else 0.0
        )
        out[f"{prefix}_min"] = valid_f.min().item()
        out[f"{prefix}_max"] = valid_f.max().item()
        out[f"{prefix}_abs_mean"] = valid_f.abs().mean().item()
    return out


def compute_per_turn_disagreement_entropy(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    turn_steps: Optional[list] = None,
    prefix: str = "sod_turn",
    max_turn_log: int = 50,
) -> dict:
    """Per-turn-index disagreement proxy d_k and entropy proxies h_k.

    Per-turn batch layout: each sample corresponds to exactly one agent turn, and its
    turn index within the trajectory is given by ``turn_steps`` (0-indexed).

    Per sample i, over valid response tokens (response_mask > 0):

        d_i      = (1/N_i) * sum_t | log pi_student(a_t|s_t) - log pi_teacher(a_t|s_t) |
                   -> disagreement proxy (sampled-token |Δ log p|, a KL proxy)
        h_stu_i  = (1/N_i) * sum_t ( - log pi_student(a_t|s_t) )
                   -> student uncertainty proxy (sampled-token neg-log-prob entropy)
        h_tea_i  = (1/N_i) * sum_t ( - log pi_teacher(a_t|s_t) )
                   -> teacher uncertainty proxy (symmetric counterpart of h_stu_i)

    Samples sharing the same turn index are then aggregated (token-weighted mean)
    so each metric line can be tracked as a function of turn index across training.

    Emits keys:
        {prefix}/disagreement/turn_{k}
        {prefix}/student_entropy/turn_{k}
        {prefix}/teacher_entropy/turn_{k}
        {prefix}/count/turn_{k}          (number of samples at turn k)
    plus batch-level (token-weighted) means:
        {prefix}/disagreement_mean
        {prefix}/student_entropy_mean
        {prefix}/teacher_entropy_mean
        {prefix}/max_turn                (largest observed turn index in batch)

    Turn indices >= ``max_turn_log`` are folded into a single tail bucket
    ``turn_{max_turn_log}p`` to bound the number of emitted keys.

    Args:
        student_log_probs: (bsz, seq_len) student log-probs.
        teacher_log_probs: (bsz, seq_len) teacher log-probs.
        response_mask: (bsz, seq_len) binary mask, 1 for valid response tokens.
        turn_steps: (bsz,) per-sample turn index (0-indexed). If None, every
            sample is treated as turn 0 (only batch-level means are meaningful).
        prefix: metric key prefix.
        max_turn_log: turn indices >= this value share one tail bucket.

    Returns:
        dict of float metrics.
    """
    from collections import defaultdict

    metrics: dict = {}
    bsz = response_mask.shape[0]
    with torch.no_grad():
        mask = response_mask.float()
        n_tok = mask.sum(dim=1)  # (bsz,)

        abs_diff_sum = ((student_log_probs - teacher_log_probs).abs() * mask).sum(dim=1)  # (bsz,)
        neg_stu_sum = ((-student_log_probs) * mask).sum(dim=1)  # (bsz,)
        neg_tea_sum = ((-teacher_log_probs) * mask).sum(dim=1)  # (bsz,)

        # ---- Batch-level token-weighted means ----
        total_tok = n_tok.sum().clamp(min=1)
        metrics[f"{prefix}/disagreement_mean"] = (abs_diff_sum.sum() / total_tok).item()
        metrics[f"{prefix}/student_entropy_mean"] = (neg_stu_sum.sum() / total_tok).item()
        metrics[f"{prefix}/teacher_entropy_mean"] = (neg_tea_sum.sum() / total_tok).item()

        # ---- Group samples by turn index ----
        groups: dict = defaultdict(list)
        max_turn = 0
        for i in range(bsz):
            if n_tok[i].item() <= 0:
                continue
            if turn_steps is not None and turn_steps[i] is not None:
                k = int(turn_steps[i])
            else:
                k = 0
            max_turn = max(max_turn, k)
            bucket = k if k < max_turn_log else max_turn_log
            groups[bucket].append(i)

        metrics[f"{prefix}/max_turn"] = float(max_turn)

        for bucket, idxs in groups.items():
            idx_t = torch.as_tensor(idxs, device=n_tok.device)
            tok_k = n_tok[idx_t].sum().clamp(min=1)
            suffix = f"turn_{bucket}" if bucket < max_turn_log else f"turn_{max_turn_log}p"
            metrics[f"{prefix}/disagreement/{suffix}"] = (abs_diff_sum[idx_t].sum() / tok_k).item()
            metrics[f"{prefix}/student_entropy/{suffix}"] = (neg_stu_sum[idx_t].sum() / tok_k).item()
            metrics[f"{prefix}/teacher_entropy/{suffix}"] = (neg_tea_sum[idx_t].sum() / tok_k).item()
            metrics[f"{prefix}/count/{suffix}"] = float(len(idxs))

    return metrics


def extract_step_boundaries(response_mask: torch.Tensor) -> list[list[tuple[int, int]]]:
    """Extract per-sample step (assistant turn) boundaries from response_mask.

    In multi-turn agent loops, response_mask is 1 for assistant tokens and 0 for
    tool-response / padding tokens. Each contiguous run of 1s is one "step".

    Args:
        response_mask: (batch_size, seq_len), binary mask.

    Returns:
        List (length = batch_size) of lists of (start, end) index pairs.
        Each (start, end) pair satisfies: response_mask[i, start:end] are all 1.
    """
    batch_boundaries = []
    bsz, seq_len = response_mask.shape
    for i in range(bsz):
        mask_i = response_mask[i]  # (seq_len,)
        boundaries = []
        in_segment = False
        seg_start = 0
        for t in range(seq_len):
            if mask_i[t].item() == 1 and not in_segment:
                seg_start = t
                in_segment = True
            elif mask_i[t].item() == 0 and in_segment:
                boundaries.append((seg_start, t))
                in_segment = False
        if in_segment:
            boundaries.append((seg_start, seq_len))
        batch_boundaries.append(boundaries)
    return batch_boundaries


def compute_stepwise_opd_weights(
    old_log_probs: torch.Tensor,
    ref_log_prob: torch.Tensor,
    response_mask: torch.Tensor,
    traj_uids: Optional[list] = None,
    turn_steps: Optional[list] = None,
    epsilon: float = 1e-6,
    delta: float = 0.5,
) -> tuple[torch.Tensor, list[dict]]:
    """Compute per-token step-wise OPD weights w_k for each trajectory.

    Per-turn batch layout: each sample = one turn. Trajectories are grouped by `traj_uids`.

    For each trajectory τ:
      1. Compute d_k = mean(|log π_θ - log π_teacher|) per turn k.
      2. w_1 = 1.0
         w_k = min(∏_{u=1}^{k-1} (d_u+ε)/(d_{u+1}+ε),  1+δ)
      3. Broadcast w_k to all response tokens of sample at turn k.

    Args:
        old_log_probs: (bsz, seq_len) student log-probs.
        ref_log_prob:  (bsz, seq_len) teacher log-probs.
        response_mask: (bsz, seq_len) binary mask.
        traj_uids: (bsz,) trajectory uids. Same uid → same trajectory.
            If None, falls back to per-sample (each sample = one trajectory),
            which makes step-wise weights all 1.0 (degenerate to uniform).
        turn_steps: (bsz,) per-sample turn index (0-indexed). Used for ordering.
        epsilon, delta: as in formula.

    Returns:
        weight_mask: (bsz, seq_len) per-token w_k weights.
        log_info: list of dicts (one per trajectory) with d_values, w_values, etc.
    """
    bsz, seq_len = response_mask.shape
    weight_mask = torch.zeros_like(response_mask, dtype=torch.float32)

    # Per-sample (per-turn) divergence d_k = mean(|student - teacher|) over response tokens
    abs_diff = (old_log_probs - ref_log_prob).abs()  # (bsz, seq_len)
    per_sample_d = torch.zeros(bsz)
    per_sample_n_tokens = torch.zeros(bsz, dtype=torch.long)
    for i in range(bsz):
        mask_i = response_mask[i].float()
        n_tok = mask_i.sum().item()
        per_sample_n_tokens[i] = int(n_tok)
        if n_tok > 0:
            per_sample_d[i] = (abs_diff[i] * mask_i).sum().item() / n_tok

    # Group samples by trajectory
    if traj_uids is None:
        # Fallback: each sample is its own trajectory → w=1.0 for all
        traj_groups = {f"sample_{i}": [i] for i in range(bsz)}
    else:
        traj_groups = {}
        for i in range(bsz):
            uid = str(traj_uids[i])
            traj_groups.setdefault(uid, []).append(i)
        if turn_steps is not None:
            for uid in traj_groups:
                traj_groups[uid].sort(key=lambda i: int(turn_steps[i]) if turn_steps[i] is not None else 0)

    log_info = []

    # Compute w_k per trajectory
    for uid, indices in traj_groups.items():
        K = len(indices)
        d_values = [per_sample_d[i].item() for i in indices]
        n_tokens_per_step = [int(per_sample_n_tokens[i].item()) for i in indices]

        # w_1 = 1.0; w_k = min(cum_prod, 1+delta)
        w_values = [1.0]
        if K > 1:
            cum_prod = 1.0
            for u in range(K - 1):
                ratio = (d_values[u] + epsilon) / (d_values[u + 1] + epsilon)
                cum_prod *= ratio
                w_k = min(cum_prod, 1.0 + delta)
                w_values.append(w_k)

        # Broadcast w_k to each sample's response tokens
        for k, sample_idx in enumerate(indices):
            weight_mask[sample_idx] = response_mask[sample_idx].float() * w_values[k]

        log_info.append({
            "traj_uid": uid,
            "n_steps": K,
            "d_values": d_values,
            "w_values": w_values,
            "n_tokens_per_step": n_tokens_per_step,
        })

    return weight_mask, log_info


def _per_turn_divergence_vector(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row divergence proxy d_k and response-token count.

    d_k = max(0, mean over response tokens of (log pi_S - log pi_T)); this is the
    KL(pi_S||pi_T) estimator (>=0 in expectation), clamped so accumulated D is
    monotone. Rows with no response tokens get d_k = 0.

    Returns:
        per_sample_d: (bsz,) float tensor.
        ntok: (bsz,) float token-count per row.
    """
    bsz = response_mask.shape[0]
    diff = (student_log_probs - teacher_log_probs)  # (bsz, seq_len)
    mask_f = response_mask.float()
    ntok = mask_f.sum(dim=1)  # (bsz,)
    per_sample_d = torch.zeros(bsz)
    for i in range(bsz):
        n_tok = ntok[i].item()
        if n_tok > 0:
            per_sample_d[i] = max(0.0, (diff[i] * mask_f[i]).sum().item() / n_tok)
    return per_sample_d, ntok


def _group_trajectories(
    bsz: int,
    traj_uids: Optional[list] = None,
    turn_steps: Optional[list] = None,
) -> dict:
    """Group row indices into trajectories (by traj_uids), ordered by turn_steps.

    Falls back to one-row-per-trajectory when traj_uids is None (D_{<t}=0 → decay 1).
    """
    if traj_uids is None:
        return {f"sample_{i}": [i] for i in range(bsz)}
    traj_groups: dict = {}
    for i in range(bsz):
        traj_groups.setdefault(str(traj_uids[i]), []).append(i)
    if turn_steps is not None:
        for uid in traj_groups:
            traj_groups[uid].sort(
                key=lambda i: int(turn_steps[i]) if turn_steps[i] is not None else 0
            )
    return traj_groups


def compute_credibility_shape_vector(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    traj_advantages: torch.Tensor,
    traj_uids: Optional[list] = None,
    turn_steps: Optional[list] = None,
    scale_mode: str = "adaptive",
    tau: float = 1.0,
    dbar_eps: float = 1e-6,
    use_outcome_factor: bool = False,
    shape_c: float = 0.0,
    normalize_within_traj: bool = False,
) -> tuple[torch.Tensor, float, list[dict]]:
    """Per-turn credibility shape m_{i,t} as a (bsz,) ROW vector (NOT pre-masked).

    Two scale families, selected by `scale_mode`:

    (A) ABSOLUTE decay (legacy):
        m_{i,t} = [exp(-A_i) if use_outcome_factor] * exp(-D_{i,<t} / scale)
      - scale_mode="tau":      scale = tau (fixed hyperparameter);
      - scale_mode="adaptive": scale = d-bar = batch mean of per-turn divergence.
        DEGENERATE — since D_{i,<t} = sum_{s<t} d_s ~= (t-1)*d-bar, the scale
        cancels and m_{i,t} ~= exp(-(t-1)): a fixed 1/e per-turn decay that is
        independent of the data, puts ~63% of the KD weight on turn 1, and gives
        long (failing) trajectories ~3.8x less total weight than short (successful)
        ones. Kept only to reproduce the null result; do NOT use for new runs.

    (B) RELATIVE-PROGRESS decay (`scale_mode="progress"`), the fix:
        m_{i,t} = exp(-shape_c * D_{i,<t} / D_{i,total})
      The divergence budget is normalized BY THE TRAJECTORY'S OWN TOTAL, so the
      exponent ranges over [0, shape_c] regardless of trajectory length or the
      batch-wide divergence scale. shape_c=0 => m == 1 everywhere (exact no-op,
      so the caller degenerates to the unmodulated baseline). Trajectories whose
      divergence is back-loaded keep near-full weight early; ones that diverge
      immediately are down-weighted from the start.

    `normalize_within_traj=True` rescales each trajectory's m to mean 1 over its
    own turns. This makes the shape a pure REDISTRIBUTION of that trajectory's KD
    dose rather than a discount of it: total dose is conserved, only its
    within-trajectory allocation changes. That is what makes the turn-shuffled
    control a clean causal test (same dose, permuted shape).

    Returns:
        m_per_turn: (bsz,) raw m per row (caller multiplies by response_mask).
        dbar: float scale actually used (tau / d-bar; shape_c when "progress").
        log_info: list of dicts (one per trajectory).
    """
    bsz = response_mask.shape[0]
    per_sample_d, ntok = _per_turn_divergence_vector(
        student_log_probs, teacher_log_probs, response_mask
    )

    if scale_mode == "adaptive":
        valid = ntok > 0
        dbar = float(per_sample_d[valid].mean().item()) if valid.any() else 0.0
        scale = dbar if dbar >= dbar_eps else float("inf")  # inf → exp(-D/inf)=1
    elif scale_mode == "tau":
        dbar = float(tau)
        scale = float(tau)
    elif scale_mode == "progress":
        # Per-trajectory relative progress; `scale` is set per trajectory below.
        dbar = float(shape_c)
        scale = None
    else:
        raise ValueError(
            f"Unknown scale_mode: {scale_mode!r} (expected 'adaptive'|'tau'|'progress')"
        )

    a_i = traj_advantages.detach().float().reshape(-1).cpu()
    traj_groups = _group_trajectories(bsz, traj_uids, turn_steps)

    m_per_turn = torch.zeros(bsz, dtype=torch.float32)
    log_info = []
    for uid, indices in traj_groups.items():
        cum_d = 0.0  # D_{i,<t}: divergence accumulated strictly BEFORE the current turn
        m_values = []
        d_values = []
        D_prefix = []  # D_{i,<t} accumulated before each turn (aligned with indices)
        if scale_mode == "progress":
            # Normalize by this trajectory's OWN total divergence, so the exponent
            # spans [0, shape_c] regardless of length or batch divergence scale.
            d_total = float(sum(per_sample_d[i].item() for i in indices))
            traj_scale = (d_total / shape_c) if (shape_c > 0 and d_total >= dbar_eps) else float("inf")
        else:
            traj_scale = scale
        for sample_idx in indices:
            decay_factor = math.exp(-cum_d / traj_scale)
            outcome_factor = math.exp(-float(a_i[sample_idx].item())) if use_outcome_factor else 1.0
            m = outcome_factor * decay_factor
            m_per_turn[sample_idx] = m
            m_values.append(m)
            d_values.append(per_sample_d[sample_idx].item())
            D_prefix.append(cum_d)
            cum_d += per_sample_d[sample_idx].item()

        if normalize_within_traj and m_values:
            # Pure redistribution: conserve this trajectory's total KD dose.
            mean_m = sum(m_values) / len(m_values)
            if mean_m > 1e-8:
                for pos, sample_idx in enumerate(indices):
                    m_values[pos] = m_values[pos] / mean_m
                    m_per_turn[sample_idx] = m_values[pos]

        log_info.append({
            "traj_uid": uid,
            "n_steps": len(indices),
            "indices": list(indices),
            "A_i": float(a_i[indices[0]].item()),
            "d_values": d_values,
            "D_prefix": D_prefix,
            "m_values": m_values,
            "dbar": dbar,
            "scale_mode": scale_mode,
        })

    return m_per_turn, dbar, log_info


def compute_credibility_opd_weights(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    traj_advantages: torch.Tensor,
    traj_uids: Optional[list] = None,
    turn_steps: Optional[list] = None,
    tau: float = 1.0,
    use_outcome_factor: bool = False,
) -> tuple[torch.Tensor, list[dict]]:
    """Per-turn teacher-credibility weight (legacy tau-scaled, advantage-space).

    Thin wrapper over `compute_credibility_shape_vector` (scale_mode="tau") that
    broadcasts the per-row m to a (bsz, seq_len) token mask. Behavior identical to
    the pre-refactor implementation.

    Main formula (use_outcome_factor=False):  m_{i,t} = exp(-D_{i,<t}/tau)
    Ablation      (use_outcome_factor=True):   m_{i,t} = exp(-A_i) * exp(-D_{i,<t}/tau)

    Returns:
        weight_mask: (bsz, seq_len) per-token m_{i,t} weights.
        log_info: list of dicts (one per trajectory).
    """
    m_per_turn, _dbar, log_info = compute_credibility_shape_vector(
        student_log_probs=student_log_probs,
        teacher_log_probs=teacher_log_probs,
        response_mask=response_mask,
        traj_advantages=traj_advantages,
        traj_uids=traj_uids,
        turn_steps=turn_steps,
        scale_mode="tau",
        tau=tau,
        use_outcome_factor=use_outcome_factor,
    )
    weight_mask = response_mask.float() * m_per_turn.to(response_mask.device).unsqueeze(1)
    return weight_mask, log_info


def compute_capability_gate(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    traj_outcomes: torch.Tensor,
    traj_uids: Optional[list] = None,
    task_uids: Optional[list] = None,
    gate_level: str = "batch",
    kappa: float = 0.2,
    gate_default: float = 1.0,
    success_thresh: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    """Teacher-credibility GATE from the success/failure divergence gap.

    Splits trajectories by the STUDENT's own outcome reward into S+ (success) and
    S- (failure), then measures whether the teacher pushes harder where the student
    fails:

        capability = mean_{i in S-}(KL_i) - mean_{i in S+}(KL_i)
        gate       = clamp(capability / kappa, 0, 1)

    where KL_i is trajectory i's average reverse-KL proxy (teacher push magnitude),
    KL_i = max(0, mean over all response tokens of (log pi_S - log pi_T)).

    Interpretation:
      - capability > 0 and large: teacher pushes hard on failures, agrees on
        successes -> its push direction is aligned with "is the student right" ->
        credible on this task -> learn (gate -> 1).
      - capability ~= 0: pushes equally regardless of outcome -> blind -> downweight.
      - capability < 0: pushes HARDER on successes -> anti-aligned -> gate = 0.

    Trajectory/task-level scalar only; never descends to per-action weighting. Uses
    only the student's existing success labels and the already-computed KL -> zero
    extra teacher inference.

    Args:
        student_log_probs: (bsz, seq_len) student log-probs.
        teacher_log_probs:  (bsz, seq_len) teacher log-probs.
        response_mask: (bsz, seq_len) binary mask.
        traj_outcomes: (bsz,) per-sample terminal reward (same for all turns of a
            trajectory). success = outcome > success_thresh.
        traj_uids: (bsz,) trajectory uids (groups turns into a trajectory). If None,
            each sample is its own trajectory.
        task_uids: (bsz,) task/prompt uids (groups trajectories into a task). Only
            used when gate_level="task".
        gate_level: "batch" (one scalar gate for the whole batch) or "task" (one gate
            per task uid; tasks lacking both S+ and S- fall back to gate_default).
        kappa: capability value at which the teacher is fully trusted (gate=1).
        gate_default: gate used when capability is unestimable (a group lacks either
            S+ or S-). Default 1.0 = only intervene when there is evidence of blindness.
        success_thresh: outcome strictly greater than this counts as success.

    Returns:
        gate_mask: (bsz, seq_len) per-token gate (response_mask * gate for that
            sample's trajectory/task).
        metrics: dict of cap/* diagnostics.
    """
    g_vec, metrics = compute_capability_gate_vector(
        student_log_probs=student_log_probs,
        teacher_log_probs=teacher_log_probs,
        response_mask=response_mask,
        traj_outcomes=traj_outcomes,
        traj_uids=traj_uids,
        task_uids=task_uids,
        gate_level=gate_level,
        kappa=kappa,
        gate_default=gate_default,
        success_thresh=success_thresh,
    )
    gate_mask = response_mask.float() * g_vec.to(response_mask.device).unsqueeze(1)
    return gate_mask, metrics


def compute_capability_gate_vector(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    traj_outcomes: torch.Tensor,
    traj_uids: Optional[list] = None,
    task_uids: Optional[list] = None,
    gate_level: str = "batch",
    kappa: float = 0.2,
    gate_default: float = 1.0,
    success_thresh: float = 0.0,
    turn_steps: Optional[list] = None,
    residualize_turn: bool = False,
    turn_bucket: int = 3,
) -> tuple[torch.Tensor, dict]:
    """Per-ROW capability gate g_i (bsz,), NOT pre-masked.

    Same math as `compute_capability_gate` (see its docstring) but returns the
    per-row gate vector instead of the broadcast (bsz, seq_len) mask. Rows with
    no response tokens get gate 0.0 (they contribute nothing once masked).

    `residualize_turn=True` fixes a LENGTH CONFOUND in the raw estimator. The raw
    trajectory score KL_i = sum(diff)/sum(tok) is a token-weighted mean over the
    whole trajectory, and per-turn divergence rises sharply with turn index
    (spearman(turn_index, KL) = +0.41 on the turn-level audit). Failing ALFWorld
    trajectories are ~3.4x longer than succeeding ones (50.0 vs 14.6 turns), so
    KL_i tracks length more than teacher informativeness
    (spearman(traj_len, KL_i) = +0.73) and `capability` measures "failures are
    long", not "the teacher has more to say where the student fails". Its sign is
    then at the mercy of the batch's length mix — in the live runs it came out
    NEGATIVE, shutting the gate (gate_mean ~= 0.003) and switching the teacher off.

    With residualization, each turn's divergence is centered on the batch mean for
    its turn-index bucket (width `turn_bucket`) before averaging within the
    trajectory, so the length-driven component cancels. On that same audit this
    takes the raw +0.46 down to a stable +0.11 (positive in every bucket and in
    100% of resampled 128-trajectory batches), i.e. the premise is real but ~4x
    weaker than the raw estimator advertises.

    Returns:
        g_vec: (bsz,) per-row gate in [0, 1].
        metrics: dict of cap/* diagnostics (identical keys to compute_capability_gate).
    """
    bsz = response_mask.shape[0]
    g_vec = torch.zeros(bsz, dtype=torch.float32)

    diff = student_log_probs - teacher_log_probs  # (bsz, seq_len)
    mask_f = response_mask.float()
    per_sample_diff_sum = (diff * mask_f).sum(dim=1)  # (bsz,)
    per_sample_ntok = mask_f.sum(dim=1)  # (bsz,)
    outcomes = traj_outcomes.detach().float().reshape(-1).cpu()

    # ---- Group turns into trajectories; compute KL_i and outcome_i per trajectory ----
    if traj_uids is None:
        traj_groups = {f"sample_{i}": [i] for i in range(bsz)}
    else:
        traj_groups = {}
        for i in range(bsz):
            traj_groups.setdefault(str(traj_uids[i]), []).append(i)

    traj_kl = {}       # traj uid -> KL_i
    traj_success = {}  # traj uid -> bool
    traj_task = {}     # traj uid -> task uid (for task-level gate)

    if residualize_turn:
        # Center each turn's per-turn divergence on the batch mean for its
        # turn-index bucket, then average the residuals within the trajectory.
        # This removes the length/turn-depth component that otherwise dominates
        # KL_i and can flip `capability`'s sign.
        per_turn_d = torch.zeros(bsz, dtype=torch.float32)
        for i in range(bsz):
            if per_sample_ntok[i].item() > 0:
                per_turn_d[i] = per_sample_diff_sum[i].item() / per_sample_ntok[i].item()

        def _bucket(i: int) -> int:
            t = 0 if turn_steps is None or turn_steps[i] is None else int(turn_steps[i])
            return max(0, t) // max(1, int(turn_bucket))

        bucket_sum: dict = {}
        bucket_n: dict = {}
        for i in range(bsz):
            if per_sample_ntok[i].item() <= 0:
                continue
            b = _bucket(i)
            bucket_sum[b] = bucket_sum.get(b, 0.0) + float(per_turn_d[i].item())
            bucket_n[b] = bucket_n.get(b, 0) + 1
        bucket_mean = {b: bucket_sum[b] / bucket_n[b] for b in bucket_sum}

    for uid, idxs in traj_groups.items():
        tot_tok = float(sum(per_sample_ntok[i].item() for i in idxs))
        if tot_tok <= 0:
            continue
        if residualize_turn:
            res = [
                float(per_turn_d[i].item()) - bucket_mean.get(_bucket(i), 0.0)
                for i in idxs
                if per_sample_ntok[i].item() > 0
            ]
            # Residuals are signed by construction (centered) -> do NOT clamp at 0,
            # clamping would destroy the very contrast the gate measures.
            traj_kl[uid] = (sum(res) / len(res)) if res else 0.0
        else:
            tot_diff = float(sum(per_sample_diff_sum[i].item() for i in idxs))
            traj_kl[uid] = max(0.0, tot_diff / tot_tok)
        traj_success[uid] = bool(outcomes[idxs[0]].item() > success_thresh)
        if task_uids is not None:
            traj_task[uid] = str(task_uids[idxs[0]])

    def _capability(uids: list) -> Optional[float]:
        pos = [traj_kl[u] for u in uids if traj_success[u]]
        neg = [traj_kl[u] for u in uids if not traj_success[u]]
        if not pos or not neg:
            return None
        return sum(neg) / len(neg) - sum(pos) / len(pos)

    def _gate_from_cap(cap: Optional[float]) -> float:
        if cap is None:
            return float(gate_default)
        return float(min(1.0, max(0.0, cap / kappa)))

    all_uids = list(traj_kl.keys())
    batch_cap = _capability(all_uids)
    batch_gate = _gate_from_cap(batch_cap)

    metrics: dict = {}
    metrics["cap/gate_level_task"] = 1.0 if gate_level == "task" else 0.0
    metrics["cap/kappa"] = kappa
    pos_all = [traj_kl[u] for u in all_uids if traj_success[u]]
    neg_all = [traj_kl[u] for u in all_uids if not traj_success[u]]
    metrics["cap/n_success"] = float(len(pos_all))
    metrics["cap/n_fail"] = float(len(neg_all))
    metrics["cap/kl_success_mean"] = (sum(pos_all) / len(pos_all)) if pos_all else 0.0
    metrics["cap/kl_fail_mean"] = (sum(neg_all) / len(neg_all)) if neg_all else 0.0
    metrics["cap/capability"] = batch_cap if batch_cap is not None else 0.0
    metrics["cap/capability_estimable"] = 0.0 if batch_cap is None else 1.0

    if gate_level == "task" and task_uids is not None:
        # One gate per task uid; fall back to batch gate when a task is single-class.
        task_to_trajs: dict = {}
        for u in all_uids:
            task_to_trajs.setdefault(traj_task[u], []).append(u)
        task_gate = {}
        for tuid, uids in task_to_trajs.items():
            cap = _capability(uids)
            task_gate[tuid] = _gate_from_cap(cap) if cap is not None else batch_gate
        gate_values = []
        for uid, idxs in traj_groups.items():
            if uid not in traj_kl:
                continue
            g = task_gate.get(traj_task[uid], batch_gate)
            gate_values.append(g)
            for i in idxs:
                g_vec[i] = g
        metrics["cap/gate_mean"] = (sum(gate_values) / len(gate_values)) if gate_values else batch_gate
        metrics["cap/gate_min"] = min(gate_values) if gate_values else batch_gate
        metrics["cap/gate_max"] = max(gate_values) if gate_values else batch_gate
    else:
        for uid, idxs in traj_groups.items():
            if uid not in traj_kl:
                continue
            for i in idxs:
                g_vec[i] = batch_gate
        metrics["cap/gate_mean"] = batch_gate
        metrics["cap/gate_min"] = batch_gate
        metrics["cap/gate_max"] = batch_gate

    return g_vec, metrics


def compute_opd_advantage(
    grpo_advantages: torch.Tensor,
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    mode: str = "stepwise",
    # Gated OPD (mode="gated") parameters
    gamma: float = 1.0,
    beta_min: float = 0.0,
    beta_max: float = 0.3,
    # Step-wise OPD (mode="stepwise") and uniform (mode="uniform") parameters
    opd_coef: float = 1.0,
    epsilon: float = 1e-6,
    delta: float = 0.5,
    opd_only: bool = False,
    # Credibility OPD (mode="credibility") parameter
    tau: float = 1.0,
    use_outcome_factor: bool = False,
    # Capability-gate OPD (mode="capability") parameters
    cap_kappa: float = 0.2,
    cap_gate_level: str = "batch",
    cap_gate_default: float = 1.0,
    cap_success_thresh: float = 0.0,
    traj_outcomes: Optional[torch.Tensor] = None,
    task_uids: Optional[list] = None,
    # Per-turn batch layout: per-sample trajectory grouping (used by stepwise mode)
    traj_uids: Optional[list] = None,
    turn_steps: Optional[list] = None,
) -> tuple[torch.Tensor, dict]:
    """Compute SOD/OPD token-level advantage by fusing GRPO advantage with distillation signal.

    Three modes:
      - "uniform": Plain OPD with a fixed coefficient for all tokens.
          A_total = A_grpo + opd_coef * (log_teacher - log_student)
      - "gated": OPD with sigmoid-gated per-sample β weight.
          A_total = A_grpo + β(A_grpo) * (log_teacher - log_student)
      - "stepwise": SOD with step-wise adaptive weights.
          A_total = A_grpo + opd_coef * w_k * (log_teacher - log_student)

    Args:
        grpo_advantages: (bsz, seq_len) or (bsz,) GRPO advantages.
        student_log_probs: (bsz, seq_len) student log-probs.
        teacher_log_probs: (bsz, seq_len) teacher log-probs.
        response_mask: (bsz, seq_len) binary mask.
        mode: "uniform", "gated", or "stepwise".
        gamma, beta_min, beta_max: gated OPD parameters.
        opd_coef, epsilon, delta: step-wise/uniform OPD parameters.
        opd_only: if True, use only OPD signal (no GRPO advantage).

    Returns:
        A_total: (bsz, seq_len) fused token-level advantages.
        metrics: dict with SOD/OPD statistics.
    """
    # Raw KL distillation signal: (teacher - student), masked
    raw_local_adv = (teacher_log_probs - student_log_probs) * response_mask
    metrics = {}

    if mode == "stepwise":
        # Step-wise weighted OPD (SOD)
        stepwise_weights, stepwise_log_info = compute_stepwise_opd_weights(
            old_log_probs=student_log_probs,
            ref_log_prob=teacher_log_probs,
            response_mask=response_mask,
            traj_uids=traj_uids,
            turn_steps=turn_steps,
            epsilon=epsilon,
            delta=delta,
        )
        stepwise_weights = stepwise_weights.to(raw_local_adv.device)

        # Weighted OPD signal: w_k * opd_coef * (log_teacher - log_student) per token
        weighted_opd = opd_coef * stepwise_weights * raw_local_adv

        # GRPO term used in the final fusion (broadcast to (bsz, seq_len) and masked)
        if grpo_advantages.dim() == 1:
            grpo_term = grpo_advantages.unsqueeze(1).expand_as(response_mask) * response_mask
        else:
            grpo_term = grpo_advantages * response_mask

        if opd_only:
            A_total = weighted_opd
        else:
            A_total = grpo_term + weighted_opd

        # Metrics
        with torch.no_grad():
            mask_sum = response_mask.sum().clamp(min=1)
            metrics["sod/raw_kl_mean"] = (raw_local_adv.abs().sum() / mask_sum).item()
            metrics["sod/weighted_opd_mean"] = (weighted_opd.abs().sum() / mask_sum).item()
            n_steps_list = [info["n_steps"] for info in stepwise_log_info]
            metrics["sod/avg_n_steps"] = sum(n_steps_list) / max(len(n_steps_list), 1)
            w_all = [w for info in stepwise_log_info for w in info["w_values"]]
            if w_all:
                metrics["sod/avg_weight"] = sum(w_all) / len(w_all)
                metrics["sod/min_weight"] = min(w_all)
                metrics["sod/max_weight"] = max(w_all)

            # ---- Per-component signed statistics (for analyzing GRPO vs OPD scale) ----
            metrics.update(_masked_signed_stats(grpo_term, response_mask, "sod/grpo"))
            metrics.update(_masked_signed_stats(weighted_opd, response_mask, "sod/opd"))
            opd_abs = weighted_opd.abs().sum().item()
            grpo_abs = grpo_term.abs().sum().item()
            metrics["sod/opd_grpo_ratio"] = opd_abs / max(grpo_abs, 1e-8)

    elif mode == "gated":
        # Gated OPD (original OPD)
        base_adv = masked_mean(grpo_advantages, response_mask, axis=1)  # (bsz,)
        gate = torch.sigmoid(-gamma * base_adv)
        beta_jk = beta_min + (beta_max - beta_min) * gate  # (bsz,)
        beta_token = beta_jk.unsqueeze(1)  # (bsz, 1)

        # Per-token OPD term and GRPO term used in the final fusion
        opd_term = beta_token * raw_local_adv  # already masked via raw_local_adv
        if grpo_advantages.dim() == 1:
            grpo_term = grpo_advantages.unsqueeze(1).expand_as(response_mask) * response_mask
        else:
            grpo_term = grpo_advantages * response_mask

        A_total = grpo_term + opd_term

        # Metrics
        with torch.no_grad():
            metrics["opd/beta_mean"] = beta_jk.mean().item()
            metrics["opd/beta_min"] = beta_jk.min().item()
            metrics["opd/beta_max"] = beta_jk.max().item()
            mask_sum = response_mask.sum().clamp(min=1)
            metrics["opd/raw_kl_mean"] = (raw_local_adv.abs().sum() / mask_sum).item()

            # ---- Per-component signed statistics ----
            metrics.update(_masked_signed_stats(grpo_term, response_mask, "opd/grpo"))
            metrics.update(_masked_signed_stats(opd_term, response_mask, "opd/opd"))
            opd_abs = opd_term.abs().sum().item()
            grpo_abs = grpo_term.abs().sum().item()
            metrics["opd/opd_grpo_ratio"] = opd_abs / max(grpo_abs, 1e-8)

    elif mode == "uniform":
        # Plain OPD: fixed coefficient, all tokens weighted equally
        uniform_opd = opd_coef * raw_local_adv

        if grpo_advantages.dim() == 1:
            grpo_term = grpo_advantages.unsqueeze(1).expand_as(response_mask) * response_mask
        else:
            grpo_term = grpo_advantages * response_mask

        if opd_only:
            A_total = uniform_opd
        else:
            A_total = grpo_term + uniform_opd

        # Metrics
        with torch.no_grad():
            mask_sum = response_mask.sum().clamp(min=1)
            metrics["opd/coef"] = opd_coef
            metrics["opd/raw_kl_mean"] = (raw_local_adv.abs().sum() / mask_sum).item()
            metrics["opd/uniform_opd_mean"] = (uniform_opd.abs().sum() / mask_sum).item()

            # ---- Per-component signed statistics ----
            metrics.update(_masked_signed_stats(grpo_term, response_mask, "opd/grpo"))
            metrics.update(_masked_signed_stats(uniform_opd, response_mask, "opd/opd"))
            opd_abs = uniform_opd.abs().sum().item()
            grpo_abs = grpo_term.abs().sum().item()
            metrics["opd/opd_grpo_ratio"] = opd_abs / max(grpo_abs, 1e-8)

    elif mode == "credibility":
        # Teacher-credibility weighted OPD (decay-only main formula):
        #   m_{i,t} = exp(-D_{i,<t}/tau)          [use_outcome_factor=False, default]
        #   m_{i,t} = exp(-A_i) * exp(-D_{i,<t}/tau)  [use_outcome_factor=True, ablation]
        # D_{i,<t} = student-teacher divergence accumulated before turn t.
        # Concentrates KD on the earliest divergence, suppresses it on drift/loop
        # segments the teacher never visited.
        if grpo_advantages.dim() == 1:
            traj_adv = grpo_advantages
        else:
            # collapse (bsz, seq_len) -> (bsz,): masked mean over response tokens
            traj_adv = masked_mean(grpo_advantages, response_mask, axis=1)

        cred_weights, cred_log_info = compute_credibility_opd_weights(
            student_log_probs=student_log_probs,
            teacher_log_probs=teacher_log_probs,
            response_mask=response_mask,
            traj_advantages=traj_adv,
            traj_uids=traj_uids,
            turn_steps=turn_steps,
            tau=tau,
            use_outcome_factor=use_outcome_factor,
        )
        cred_weights = cred_weights.to(raw_local_adv.device)

        weighted_opd = opd_coef * cred_weights * raw_local_adv

        if grpo_advantages.dim() == 1:
            grpo_term = grpo_advantages.unsqueeze(1).expand_as(response_mask) * response_mask
        else:
            grpo_term = grpo_advantages * response_mask

        if opd_only:
            A_total = weighted_opd
        else:
            A_total = grpo_term + weighted_opd

        with torch.no_grad():
            mask_sum = response_mask.sum().clamp(min=1)
            metrics["sod/raw_kl_mean"] = (raw_local_adv.abs().sum() / mask_sum).item()
            metrics["sod/weighted_opd_mean"] = (weighted_opd.abs().sum() / mask_sum).item()
            metrics["cred/tau"] = tau
            n_steps_list = [info["n_steps"] for info in cred_log_info]
            metrics["sod/avg_n_steps"] = sum(n_steps_list) / max(len(n_steps_list), 1)
            m_all = [m for info in cred_log_info for m in info["m_values"]]
            if m_all:
                metrics["cred/avg_weight"] = sum(m_all) / len(m_all)
                metrics["cred/min_weight"] = min(m_all)
                metrics["cred/max_weight"] = max(m_all)
                # first-turn vs later-turn weight (does budget concentrate early?)
                first_ms = [info["m_values"][0] for info in cred_log_info if info["m_values"]]
                later_ms = [m for info in cred_log_info for m in info["m_values"][1:]]
                if first_ms:
                    metrics["cred/first_turn_weight_mean"] = sum(first_ms) / len(first_ms)
                if later_ms:
                    metrics["cred/later_turn_weight_mean"] = sum(later_ms) / len(later_ms)
            metrics.update(_masked_signed_stats(grpo_term, response_mask, "sod/grpo"))
            metrics.update(_masked_signed_stats(weighted_opd, response_mask, "sod/opd"))
            opd_abs = weighted_opd.abs().sum().item()
            grpo_abs = grpo_term.abs().sum().item()
            metrics["sod/opd_grpo_ratio"] = opd_abs / max(grpo_abs, 1e-8)

    elif mode == "capability":
        # Teacher-credibility GATE from the success/failure divergence gap:
        #   capability = mean_{S-}(KL) - mean_{S+}(KL)
        #   gate       = clamp(capability / cap_kappa, 0, 1)
        # A trajectory/task-level scalar that scales the WHOLE KD signal: learn the
        # teacher only where it pushes harder on the student's failures than on its
        # successes (aligned push direction). Uses only student outcome labels + the
        # already-computed KL, no extra teacher inference. Orthogonal to credibility
        # (which shapes WITHIN a trajectory); this gates WHETHER to learn at all.
        if traj_outcomes is None:
            # Without outcome labels the gate is unestimable -> pass-through (gate=1).
            gate_mask = response_mask.float()
            cap_metrics = {"cap/capability_estimable": 0.0, "cap/gate_mean": 1.0}
        else:
            gate_mask, cap_metrics = compute_capability_gate(
                student_log_probs=student_log_probs,
                teacher_log_probs=teacher_log_probs,
                response_mask=response_mask,
                traj_outcomes=traj_outcomes,
                traj_uids=traj_uids,
                task_uids=task_uids,
                gate_level=cap_gate_level,
                kappa=cap_kappa,
                gate_default=cap_gate_default,
                success_thresh=cap_success_thresh,
            )
            gate_mask = gate_mask.to(raw_local_adv.device)

        weighted_opd = opd_coef * gate_mask * raw_local_adv

        if grpo_advantages.dim() == 1:
            grpo_term = grpo_advantages.unsqueeze(1).expand_as(response_mask) * response_mask
        else:
            grpo_term = grpo_advantages * response_mask

        if opd_only:
            A_total = weighted_opd
        else:
            A_total = grpo_term + weighted_opd

        metrics.update(cap_metrics)
        with torch.no_grad():
            mask_sum = response_mask.sum().clamp(min=1)
            metrics["sod/raw_kl_mean"] = (raw_local_adv.abs().sum() / mask_sum).item()
            metrics["sod/weighted_opd_mean"] = (weighted_opd.abs().sum() / mask_sum).item()
            metrics.update(_masked_signed_stats(grpo_term, response_mask, "sod/grpo"))
            metrics.update(_masked_signed_stats(weighted_opd, response_mask, "sod/opd"))
            opd_abs = weighted_opd.abs().sum().item()
            grpo_abs = grpo_term.abs().sum().item()
            metrics["sod/opd_grpo_ratio"] = opd_abs / max(grpo_abs, 1e-8)

    else:
        raise ValueError(f"Unknown OPD mode: {mode}. Expected 'uniform', 'gated', 'stepwise', 'credibility', or 'capability'.")

    return A_total, metrics
