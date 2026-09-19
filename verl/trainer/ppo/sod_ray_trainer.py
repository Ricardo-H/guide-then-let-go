"""
SOD (Step-wise On-policy Distillation) Trainer.

Extends SkillSDRayTrainer to support:
1. External teacher model via RefPolicy worker (instead of self-distillation).
2. SOD/OPD advantage modification (instead of auxiliary loss).

When use_external_teacher=True:
  - Teacher log-probs come from an independent RefPolicy worker loaded from
    a separate model path (config: actor_rollout_ref.ref.model.path).
  - Distillation is done via token-level advantage modification, NOT auxiliary loss.

When use_external_teacher=False:
  - Falls back to original SDAR/SkillSD behavior (self-distillation with
    privileged skill information).
"""

from pprint import pprint
import json
import os
from pathlib import Path

import numpy as np
import ray
import torch
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    _timer,
    apply_invalid_action_penalty,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.rlsd_utils import SkillProvider
from verl.trainer.ppo.rlsd_ray_trainer import RLSDRayTrainer, build_teacher_batch
from verl.trainer.ppo.sod_utils import compute_opd_advantage, compute_per_turn_disagreement_entropy
from verl.utils.metric import reduce_metrics
from verl.utils.torch_functional import masked_mean
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)

from agent_system.multi_turn_rollout import adjust_batch


class SODRayTrainer(RLSDRayTrainer):
    """
    SOD trainer that supports both:
    - External teacher model distillation (SOD/OPD mode)
    - Self-distillation with privileged info (original SDAR/RLSD mode, fallback)

    When use_external_teacher=True:
      - Teacher log-probs are obtained from the RefPolicy worker
      - Advantages are modified with OPD/SOD signal (no auxiliary loss)
    When use_external_teacher=False:
      - Falls back to original SDAR self-distillation behavior
    """

    def __init__(self, *args, skill_provider: SkillProvider = None, **kwargs):
        super().__init__(*args, skill_provider=skill_provider, **kwargs)
        # SOD config
        sod_cfg = self.config.algorithm.get("sod", {})
        self.use_external_teacher = sod_cfg.get("use_external_teacher", False)
        self.sod_mode = sod_cfg.get("mode", "stepwise")  # "stepwise" or "gated"
        # Step-wise OPD parameters
        self.sod_opd_coef = sod_cfg.get("opd_coef", 1.0)
        self.sod_epsilon = sod_cfg.get("epsilon", 1e-6)
        self.sod_delta = sod_cfg.get("delta", 0.5)
        self.sod_opd_only = sod_cfg.get("opd_only", False)
        # Credibility OPD parameter
        self.sod_tau = sod_cfg.get("tau", 1.0)
        self.sod_use_outcome_factor = sod_cfg.get("use_outcome_factor", False)
        # Capability-gate OPD parameters
        self.sod_cap_kappa = sod_cfg.get("cap_kappa", 0.2)
        self.sod_cap_gate_level = sod_cfg.get("cap_gate_level", "batch")
        self.sod_cap_gate_default = sod_cfg.get("cap_gate_default", 1.0)
        self.sod_cap_success_thresh = sod_cfg.get("cap_success_thresh", 0.0)
        # Gated OPD parameters
        self.sod_gamma = sod_cfg.get("gamma", 1.0)
        self.sod_beta_min = sod_cfg.get("beta_min", 0.0)
        self.sod_beta_max = sod_cfg.get("beta_max", 0.3)
        gtl_cfg = self.config.algorithm.get("gtl", {})
        self.gtl_enabled = gtl_cfg.get("enable", False)
        self.gtl_lambda_max = float(gtl_cfg.get("lambda_max", 1.0))
        # Modulated row weights: reuse q(t) but replace (1-pass_rate) with M2/M3.
        self.gtl_use_gate = gtl_cfg.get("use_gate", False)
        self.gtl_use_shape = gtl_cfg.get("use_shape", False)
        self.gtl_cap_kappa = float(gtl_cfg.get("cap_kappa", 0.2))
        self.gtl_cap_gate_level = gtl_cfg.get("cap_gate_level", "task")
        self.gtl_cap_gate_default = float(gtl_cfg.get("cap_gate_default", 1.0))
        self.gtl_cap_success_thresh = float(gtl_cfg.get("cap_success_thresh", 0.0))
        self.gtl_dbar_eps = float(gtl_cfg.get("dbar_eps", 1e-6))
        self.gtl_shape_mode = gtl_cfg.get("shape_mode", "adaptive")
        self.gtl_shape_c = float(gtl_cfg.get("shape_c", 0.0))
        self.gtl_shape_normalize = gtl_cfg.get("shape_normalize", False)
        self.gtl_shape_shuffle = gtl_cfg.get("shape_shuffle", False)
        self.gtl_cap_residualize_turn = gtl_cfg.get("cap_residualize_turn", False)
        self.gtl_cap_turn_bucket = int(gtl_cfg.get("cap_turn_bucket", 3))
        self.gtl_keep_pass_rate = gtl_cfg.get("keep_pass_rate", False)
        self.gtl_score_mode = gtl_cfg.get("score_mode", "legacy")
        self.gtl_score_temp = float(gtl_cfg.get("score_temp", 0.15))
        self.gtl_teacher_score = float(gtl_cfg.get("teacher_score", 0.5))
        self.gtl_freeze_q = gtl_cfg.get("freeze_q", False)
        self.gtl_dump_per_turn = gtl_cfg.get("dump_per_turn", False)
        # Outcome-gap handoff (MAIN method ``ours``): trailing-window p_S and the
        # irreversible latch.  window=0 keeps the legacy EMA controller.
        self.gtl_window = int(gtl_cfg.get("window", 0))
        self.gtl_handoff = bool(gtl_cfg.get("handoff", False))
        self.gtl_handoff_patience = int(gtl_cfg.get("handoff_patience", 1))
        if self.gtl_enabled:
            from omegaconf import open_dict
            from verl.trainer.ppo.gtl_gated_soft import GTLSchedule

            self.gtl_schedule = GTLSchedule(
                teacher_score=float(gtl_cfg.get("teacher_score", 0.5)),
                ema_beta=float(gtl_cfg.get("ema_beta", 0.5)),
                window=self.gtl_window,
                handoff=self.gtl_handoff,
                handoff_patience=self.gtl_handoff_patience,
            )
            with open_dict(self.config):
                self.config.actor_rollout_ref.actor.use_gtl_loss = True

    def _resume_gtl_state_path(self) -> Path | None:
        mode = self.config.trainer.resume_mode
        if mode == "disable":
            return None
        if mode == "resume_path":
            checkpoint_dir = Path(self.config.trainer.resume_from_path)
        else:
            latest_path = Path(self.config.trainer.default_local_dir) / "latest_checkpointed_iteration.txt"
            if not latest_path.is_file():
                return None
            checkpoint_dir = Path(self.config.trainer.default_local_dir) / f"global_step_{latest_path.read_text().strip()}"
        return checkpoint_dir / "gtl_state.json"

    def _load_gtl_state(self) -> None:
        if not self.gtl_enabled:
            return
        path = self._resume_gtl_state_path()
        if path is None:
            return
        if not path.is_file():
            raise FileNotFoundError(f"GTL resume state missing: {path}")
        self.gtl_schedule.load_state_dict(json.loads(path.read_text(encoding="utf-8")))

    def _write_gtl_state(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.gtl_schedule.state_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    def _dump_gtl_per_turn(self, per_turn: list) -> None:
        """Append per-turn M3 weights to a jsonl for offline counterfactual analysis.

        Records D_{<t}, d_k, s, g, row_weight, signed_rkl, success per turn (keyed by
        traj_uid/turn_step), so the turn-weight can later be correlated against the
        counterfactual teacher-substitution success increment (measured out-of-band).
        """
        traj_dir = self.config.trainer.get("trajectory_data_dir", None)
        if not traj_dir:
            return
        out_dir = Path(str(traj_dir)) / "gtl_per_turn"
        out_dir.mkdir(parents=True, exist_ok=True)
        step = self.global_steps
        target = out_dir / f"step-{step:08d}.jsonl"
        temporary = target.with_suffix(f".jsonl.{os.getpid()}.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for rec in per_turn:
                rec = {"global_step": step, **rec}
                handle.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(temporary, target)

    def _compute_teacher_log_probs(self, batch: DataProto) -> torch.Tensor:
        """
        Compute teacher log probs.

        If use_external_teacher=True: use RefPolicy worker (independent teacher model).
        If use_external_teacher=False: use same actor with privileged skill info (original SDAR).
        """
        if self.use_external_teacher:
            # Use the independent reference policy (teacher) model
            assert self.use_reference_policy, (
                "[SOD] use_external_teacher=True requires RefPolicy worker. "
                "Make sure actor_rollout_ref.ref.model.path is set and "
                "algorithm.sod.use_external_teacher=True triggers RefPolicy creation."
            )
            # Vocabulary out-of-range guard for the teacher forward pass.
            #
            # A larger student can emit token IDs the teacher has no embedding row
            # for (e.g. student vocab 152064 > teacher vocab 151936).  The rollout
            # side is handled by ``verl.trainer.ppo.vocab_compat``, but that only
            # constrains vLLM sampling -- the teacher forward runs through the
            # FSDP + flash-attention path and bypasses it entirely.  An ID at or
            # above the teacher vocab size then indexes past its embedding table,
            # which surfaces as a CUDA device-side assert: the driver wedges and
            # ``ray.get()`` hangs looking alive rather than raising.
            #
            # So clamp out-of-range IDs to 0 (pad) for the teacher forward only.
            # The student keeps training on the original ``input_ids`` -- they are
            # restored immediately afterwards, see _restore_ids_after_teacher.
            batch = self._clamp_ids_for_teacher(batch)
            try:
                if not self.ref_in_actor:
                    ref_output = self.ref_policy_wg.compute_ref_log_prob(batch)
                else:
                    ref_output = self.actor_rollout_wg.compute_ref_log_prob(batch)
            finally:
                # Restore whether or not the teacher forward succeeded, so clamped
                # IDs can never leak into student training.
                self._restore_ids_after_teacher(batch)
            teacher_log_probs = ref_output.batch["ref_log_prob"]
            return teacher_log_probs
        else:
            # Original SDAR self-distillation path
            return super()._compute_teacher_log_probs(batch)

    def _clamp_ids_for_teacher(self, batch: DataProto) -> DataProto:
        """Clamp token IDs above the teacher vocabulary to 0, in place on a copy.

        Tensors are only copied when an out-of-range ID is actually present, so
        the common case costs nothing.  The teacher vocab size is read once from
        the ref model config and cached.
        """
        limit = getattr(self, "_teacher_vocab_limit", None)
        if limit is None:
            limit = -1  # -1 == lookup failed; do not retry on later steps
            try:
                from transformers import AutoConfig

                ref_model = self.config.actor_rollout_ref.ref.get("model", {})
                tpath = ref_model.get("path", None) if ref_model else None
                if tpath:
                    tcfg = AutoConfig.from_pretrained(
                        tpath, trust_remote_code=self.config.data.get("trust_remote_code", False)
                    )
                    tv = getattr(tcfg, "vocab_size", None)
                    if tv is None and hasattr(tcfg, "text_config"):
                        tv = getattr(tcfg.text_config, "vocab_size", None)
                    if tv:
                        limit = int(tv)
                        print(f"[SOD] teacher vocab limit for forward-pass clamp: {limit}")
            except Exception as exc:  # unreadable -> do not clamp, keep prior behaviour
                print(f"[SOD] teacher vocab limit unavailable ({exc}); skip clamp")
            self._teacher_vocab_limit = limit
        if limit is None or limit <= 0:
            return batch

        changed = {}
        for key in ("input_ids", "responses"):
            if key not in batch.batch.keys():
                continue
            ids = batch.batch[key]
            bad = ids >= limit
            n_bad = int(bad.sum().item())
            if n_bad:
                fixed = ids.clone()
                fixed[bad] = 0
                changed[key] = fixed
                print(f"[SOD] clamped {n_bad} out-of-teacher-vocab ids in '{key}' (>= {limit})")
        if not changed:
            return batch

        # Mutate in place rather than cloning.  An earlier version built a copy
        # with copy.copy + TensorDict.clone(), but clone() inherits the locked
        # state of the original, so writing teacher_log_probs back onto the batch
        # after the teacher forward raised "Cannot modify locked TensorDict".
        # Instead: unlock in place -> swap in clamped IDs -> teacher forward ->
        # restore the original IDs -> restore the lock state.  The student always
        # sees the original IDs; only the teacher forward sees clamped ones.
        was_locked = bool(getattr(batch.batch, "is_locked", False))
        if was_locked:
            batch.batch.unlock_()
        originals = {}
        for key, val in changed.items():
            originals[key] = batch.batch[key]
            batch.batch[key] = val
        # Record what to undo; the caller invokes _restore_ids_after_teacher.
        batch._sod_clamp_restore = (originals, was_locked)
        return batch

    def _restore_ids_after_teacher(self, batch: DataProto) -> None:
        """Restore the original IDs and lock state after the teacher forward."""
        info = getattr(batch, "_sod_clamp_restore", None)
        if not info:
            return
        originals, was_locked = info
        for key, val in originals.items():
            batch.batch[key] = val
        if was_locked:
            batch.batch.lock_()
        try:
            delattr(batch, "_sod_clamp_restore")
        except AttributeError:
            pass

    def fit(self):
        """
        The training loop of SOD.

        Key differences from SkillSD/SDAR:
        - When use_external_teacher=True:
          * Teacher log-probs come from RefPolicy (not same actor with skills)
          * Distillation is done by modifying advantages (not auxiliary loss)
        - When use_external_teacher=False:
          * Falls back to original SkillSD/SDAR behavior
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self._load_checkpoint()
        self._load_gtl_state()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        desc = "SOD Training" if self.use_external_teacher else "SDAR Training (fallback)"
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc=desc)
        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids", "data_source"]
                if "multi_modal_data" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("multi_modal_data")
                if "raw_prompt" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("raw_prompt")
                if "tools_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("tools_kwargs")
                if "env_kwargs" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("env_kwargs")
                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    with _timer("gen", timing_raw):
                        self.traj_collector.set_trajectory_step(self.global_steps)
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                            gen_batch=gen_batch,
                            actor_rollout_wg=self.actor_rollout_wg,
                            envs=self.envs,
                            is_train=True,
                        )

                    del batch
                    batch = gen_batch_output

                    batch = adjust_batch(self.config, batch)
                    batch.batch["response_mask"] = compute_response_mask(batch)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with _timer("reward", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # Compute student log probs (old_log_probs)
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                    # ---- SOD: Teacher forward pass ----
                    # Once the outcome-gap handoff has fired, the teacher is gone
                    # for good (lambda_t == 0 for the rest of training), so the
                    # forward is SKIPPED rather than computed-and-multiplied-by-0.
                    # This is where the cost claim of the method is actually paid
                    # out; ``timing_s/teacher_forward`` drops to ~0 from that step
                    # on and is the measurement.  The stand-in tensor is the
                    # student's own old_log_probs (delta == 0, zero divergence),
                    # so any downstream diagnostic that reads teacher_log_probs
                    # stays well-defined instead of seeing garbage.
                    teacher_handed_off = (
                        self.gtl_enabled and not self.gtl_freeze_q and self.gtl_schedule.is_handed_off()
                    )
                    with _timer("teacher_forward", timing_raw):
                        if teacher_handed_off:
                            teacher_log_probs = batch.batch["old_log_probs"].detach().clone()
                        else:
                            teacher_log_probs = self._compute_teacher_log_probs(batch)
                        batch.batch["teacher_log_probs"] = teacher_log_probs
                    if self.gtl_enabled:
                        metrics["gtl/teacher_forward_skipped"] = float(teacher_handed_off)

                    # Standard KL ref policy (if enabled separately for KL penalty/loss)
                    if self.use_reference_policy and not self.use_external_teacher:
                        # Only compute ref separately if NOT already used as teacher
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        print(f"{list(reward_extra_infos_dict.keys())=}")
                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        if self.config.actor_rollout_ref.actor.get('use_invalid_action_penalty', True):
                            batch, invalid_metrics = apply_invalid_action_penalty(
                                batch,
                                invalid_action_penalty_coef=self.config.actor_rollout_ref.actor.invalid_action_penalty_coef,
                            )
                            metrics.update(invalid_metrics)

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute standard GRPO advantages
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        compute_mean_std_cross_steps = self.config.algorithm.get("compute_mean_std_cross_steps", False)
                        zero_variance_advantage = self.config.algorithm.get("zero_variance_advantage", False)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            compute_mean_std_cross_steps=compute_mean_std_cross_steps,
                            zero_variance_advantage=zero_variance_advantage,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                            step_advantage_w=self.config.algorithm.gigpo.step_advantage_w,
                            gigpo_mode=self.config.algorithm.gigpo.mode,
                            gigpo_enable_similarity=self.config.algorithm.gigpo.enable_similarity,
                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,
                        )

                        # ---- SOD: Modify advantages with OPD signal ----
                        if self.use_external_teacher:
                            response_mask = batch.batch["response_mask"]
                            student_log_probs = batch.batch["old_log_probs"]
                            teacher_lp = batch.batch["teacher_log_probs"]
                            grpo_adv = batch.batch["advantages"]

                            # Extract trajectory grouping info (used by stepwise mode)
                            traj_uids = batch.non_tensor_batch.get("traj_uid", None)
                            turn_steps = batch.non_tensor_batch.get("turn_step", None)
                            if traj_uids is not None:
                                traj_uids = list(traj_uids)
                            if turn_steps is not None:
                                turn_steps = list(turn_steps)

                            # Capability-gate inputs: per-sample terminal reward
                            # (outcome label) and task/prompt uid (groups trajectories).
                            traj_outcomes = batch.batch["token_level_scores"].detach().sum(-1)
                            task_uids = batch.non_tensor_batch.get("uid", None)
                            if task_uids is not None:
                                task_uids = list(task_uids)

                            if self.gtl_enabled:
                                terminal_score = batch.batch["token_level_scores"].detach().sum(-1)
                                # freeze_q pins the global gate open so a local-component
                                # ablation measures the local term alone (the schedule is
                                # still advanced elsewhere, it just does not modulate here).
                                q_applied = (
                                    self.gtl_lambda_max
                                    if self.gtl_freeze_q
                                    else self.gtl_schedule.value() * self.gtl_lambda_max
                                )
                                if self.gtl_use_gate or self.gtl_use_shape:
                                    from verl.trainer.ppo.gtl_gated_soft import modulated_row_weights

                                    mod_result = modulated_row_weights(
                                        student_log_probs=student_log_probs,
                                        teacher_log_probs=teacher_lp,
                                        response_mask=response_mask,
                                        terminal_outcome=terminal_score,
                                        traj_uids=traj_uids,
                                        task_uids=task_uids,
                                        turn_steps=turn_steps,
                                        q_applied=q_applied,
                                        use_gate=self.gtl_use_gate,
                                        use_shape=self.gtl_use_shape,
                                        cap_kappa=self.gtl_cap_kappa,
                                        cap_gate_level=self.gtl_cap_gate_level,
                                        cap_gate_default=self.gtl_cap_gate_default,
                                        cap_success_thresh=self.gtl_cap_success_thresh,
                                        dbar_eps=self.gtl_dbar_eps,
                                        shape_mode=self.gtl_shape_mode,
                                        shape_c=self.gtl_shape_c,
                                        shape_normalize=self.gtl_shape_normalize,
                                        shape_shuffle=self.gtl_shape_shuffle,
                                        cap_residualize_turn=self.gtl_cap_residualize_turn,
                                        cap_turn_bucket=self.gtl_cap_turn_bucket,
                                        keep_pass_rate=self.gtl_keep_pass_rate,
                                        row_uid=batch.non_tensor_batch.get("uid", None),
                                        lambda_max=self.gtl_lambda_max,
                                        score_mode=self.gtl_score_mode,
                                        teacher_score=self.gtl_teacher_score,
                                        score_temp=self.gtl_score_temp,
                                        return_per_turn=self.gtl_dump_per_turn,
                                    )
                                    batch.batch["gtl_kd_row_w"] = mod_result["row_weight"].to(
                                        batch.batch["responses"].device, dtype=torch.float32
                                    )
                                    metrics["gtl/q_applied"] = q_applied
                                    metrics.update(mod_result["metrics"])
                                    if self.gtl_dump_per_turn and "per_turn" in mod_result:
                                        self._dump_gtl_per_turn(mod_result["per_turn"])
                                else:
                                    from verl.trainer.ppo.gtl_gated_soft import gated_soft_weights

                                    gtl_result = gated_soft_weights(
                                        batch.non_tensor_batch["uid"],
                                        batch.non_tensor_batch["traj_uid"],
                                        terminal_score,
                                        q_applied=q_applied,
                                        lambda_max=self.gtl_lambda_max,
                                        score_mode=self.gtl_score_mode,
                                        teacher_score=self.gtl_teacher_score,
                                        score_temp=self.gtl_score_temp,
                                    )
                                    row_w = gtl_result["row_weight"]
                                    if self.gtl_score_mode != "legacy":
                                        # Pure per-group local term: apply the global gate here.
                                        row_w = row_w * float(q_applied)
                                        metrics["gtl/local_score_mean"] = (
                                            gtl_result["group_score"].mean().item()
                                        )
                                        metrics["gtl/local_zero_frac"] = (
                                            (gtl_result["group_score"] <= 1e-9).double().mean().item()
                                        )
                                    batch.batch["gtl_kd_row_w"] = row_w.to(
                                        batch.batch["responses"].device, dtype=torch.float32
                                    )
                                    metrics["gtl/q_applied"] = q_applied
                                    metrics["gtl/group_weight_mean"] = gtl_result["group_weight"].mean().item()
                                    metrics["gtl/group_pass_rate_mean"] = gtl_result["group_pass_rate"].mean().item()
                                # After the handoff the KD term must be EXACTLY zero,
                                # not "zero because q happens to multiply through".
                                # Enforce it on the tensor so no local mode can leak a
                                # nonzero weight against the stand-in teacher.
                                if teacher_handed_off:
                                    batch.batch["gtl_kd_row_w"] = torch.zeros_like(
                                        batch.batch["gtl_kd_row_w"]
                                    )
                                    metrics["gtl/q_applied"] = 0.0
                            else:
                                modified_adv, sod_metrics = compute_opd_advantage(
                                    grpo_advantages=grpo_adv,
                                    student_log_probs=student_log_probs,
                                    teacher_log_probs=teacher_lp,
                                    response_mask=response_mask,
                                    mode=self.sod_mode,
                                    gamma=self.sod_gamma,
                                    beta_min=self.sod_beta_min,
                                    beta_max=self.sod_beta_max,
                                    opd_coef=self.sod_opd_coef,
                                    epsilon=self.sod_epsilon,
                                    delta=self.sod_delta,
                                    opd_only=self.sod_opd_only,
                                    tau=self.sod_tau,
                                    use_outcome_factor=self.sod_use_outcome_factor,
                                    cap_kappa=self.sod_cap_kappa,
                                    cap_gate_level=self.sod_cap_gate_level,
                                    cap_gate_default=self.sod_cap_gate_default,
                                    cap_success_thresh=self.sod_cap_success_thresh,
                                    traj_outcomes=traj_outcomes,
                                    task_uids=task_uids,
                                    traj_uids=traj_uids,
                                    turn_steps=turn_steps,
                                )
                                batch.batch["advantages"] = modified_adv
                                metrics.update(sod_metrics)

                            # Log teacher-student gap
                            delta_t = (teacher_lp - student_log_probs) * response_mask
                            metrics["sod/teacher_student_gap_mean"] = masked_mean(delta_t, response_mask).item()
                            metrics["sod/teacher_student_gap_std"] = masked_mean(delta_t ** 2, response_mask).sqrt().item()

                            # ---- Per-turn disagreement proxy d_k & entropy proxies h_k ----
                            metrics.update(compute_per_turn_disagreement_entropy(
                                student_log_probs=student_log_probs,
                                teacher_log_probs=teacher_lp,
                                response_mask=response_mask,
                                turn_steps=turn_steps,
                                prefix="sod_turn",
                            ))
                        else:
                            # Fallback: SDAR self-distillation (keep advantages unchanged,
                            # distillation via auxiliary loss in update_policy)
                            response_mask = batch.batch["response_mask"]
                            student_log_probs = batch.batch["old_log_probs"]
                            teacher_lp = batch.batch["teacher_log_probs"]
                            delta_t = (teacher_lp - student_log_probs) * response_mask
                            metrics["sdar/teacher_student_gap_mean"] = masked_mean(delta_t, response_mask).item()
                            metrics["sdar/teacher_student_gap_std"] = masked_mean(delta_t ** 2, response_mask).sqrt().item()

                            # ---- Per-turn disagreement proxy d_k & entropy proxies h_k ----
                            fb_turn_steps = batch.non_tensor_batch.get("turn_step", None)
                            if fb_turn_steps is not None:
                                fb_turn_steps = list(fb_turn_steps)
                            metrics.update(compute_per_turn_disagreement_entropy(
                                student_log_probs=student_log_probs,
                                teacher_log_probs=teacher_lp,
                                response_mask=response_mask,
                                turn_steps=fb_turn_steps,
                                prefix="sdar_turn",
                            ))

                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    test_start_step = self.config.trainer.get("test_start_step", 0)
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or (self.global_steps >= test_start_step and self.global_steps % self.config.trainer.test_freq == 0)):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                })
                data_metrics = compute_data_metrics(batch=batch, use_critic=self.use_critic)
                metrics.update(data_metrics)
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                if self.gtl_enabled:
                    record = self.gtl_schedule.observe(
                        data_metrics.get("episode/success_rate"), step=self.global_steps
                    )
                    metrics["gtl/q_next"] = record["q_next"] * self.gtl_lambda_max
                    metrics["gtl/train_metric_missing"] = float(record["status"] != "OK")
                    metrics["gtl/handed_off"] = float(record["handed_off"])
                    if record.get("p_student") is not None:
                        metrics["gtl/p_student"] = record["p_student"]
                    metrics["gtl/teacher_score"] = self.gtl_schedule.teacher_score
                    if self.gtl_schedule.handoff_step is not None:
                        metrics["gtl/handoff_step"] = float(self.gtl_schedule.handoff_step)
                    # The latch is a permanent decision: ``handed_off`` and the
                    # trailing window both go into gtl_state.json on the normal save
                    # cadence, so a resume from step N restores the controller exactly
                    # as it stood at step N (a resume can never un-latch a checkpoint
                    # taken after the handoff).  gtl_handoff.json is a separate durable
                    # record of WHEN the teacher was dropped, for the cost accounting.
                    just_handed_off = record["handed_off"] and self.gtl_schedule.handoff_step == self.global_steps
                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        step_path = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}" / "gtl_state.json"
                        self._write_gtl_state(step_path)
                    if just_handed_off:
                        self._write_gtl_state(
                            Path(self.config.trainer.default_local_dir) / "gtl_handoff.json"
                        )

                logger.log(data=metrics, step=self.global_steps)
                # Also dump key step metrics to a local JSONL file so they are
                # readable mid-run for offline wandb runs that don't stream to
                # cloud. Stdout may be buffered/buried by tqdm, so write to disk.
                try:
                    import json as _json
                    import os as _os
                    _out = _os.environ.get("GTL_ROOT") or _os.getcwd()
                    _mp = _os.path.join(
                        _out, "logs", "search", "_step_metrics",
                        _os.path.basename(self.config.trainer.default_local_dir) + ".jsonl"
                    )
                    _os.makedirs(_os.path.dirname(_mp), exist_ok=True)
                    _row = {"step": self.global_steps}
                    for _k in ("episode/success_rate", "episode/nq_success_rate",
                             "episode/hotpotqa_success_rate", "episode/reward/mean",
                             "opd/coef", "opd/raw_kl_mean", "opd/grpo_mean",
                             "opd/opd_grpo_ratio", "critic/score/mean", "actor/grad_norm",
                             "gtl/q_applied", "gtl/q_next", "gtl/p_student",
                             "gtl/teacher_score", "gtl/handed_off", "gtl/handoff_step",
                             "gtl/teacher_forward_skipped", "gtl/kd_loss",
                             "timing_s/teacher_forward"):
                        if _k in metrics:
                            _row[_k] = metrics[_k]
                    with open(_mp, "a") as _f:
                        _f.write(_json.dumps(_row) + "\n")
                        _f.flush()
                except Exception:
                    pass

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
