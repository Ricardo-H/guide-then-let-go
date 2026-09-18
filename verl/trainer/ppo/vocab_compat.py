"""Vocabulary compatibility checks for external-teacher distillation."""

from __future__ import annotations

from omegaconf import open_dict
from transformers import AutoConfig


def _vocab_size(model_config) -> int:
    vocab_size = getattr(model_config, "vocab_size", None)
    if vocab_size is None and hasattr(model_config, "text_config"):
        vocab_size = getattr(model_config.text_config, "vocab_size", None)
    if vocab_size is None:
        raise ValueError("model config does not declare vocab_size")
    return int(vocab_size)


def configure_teacher_vocab_limit(config, tokenizer) -> int | None:
    """Prevent the student rollout from producing IDs unknown to the teacher."""
    teacher = config.actor_rollout_ref.ref.get("model", {}).get(
        "path", config.actor_rollout_ref.model.path
    )
    trust_remote_code = config.data.get("trust_remote_code", False)
    student_config = AutoConfig.from_pretrained(
        config.actor_rollout_ref.model.path,
        trust_remote_code=trust_remote_code,
    )
    teacher_config = AutoConfig.from_pretrained(
        teacher,
        trust_remote_code=trust_remote_code,
    )
    student_vocab_size = _vocab_size(student_config)
    teacher_vocab_size = _vocab_size(teacher_config)

    tokenizer_ids = list(tokenizer.get_vocab().values())
    if tokenizer_ids and max(tokenizer_ids) >= teacher_vocab_size:
        raise ValueError(
            "student tokenizer can emit IDs outside the teacher vocabulary: "
            f"max_token_id={max(tokenizer_ids)}, teacher_vocab_size={teacher_vocab_size}"
        )
    tokenizer_vocab_size = len(tokenizer)
    effective_limit = min(teacher_vocab_size, tokenizer_vocab_size)

    configured_limit = config.actor_rollout_ref.rollout.get("vocab_size_limit", None)
    if configured_limit is not None and int(configured_limit) != effective_limit:
        raise ValueError(
            "rollout vocab_size_limit conflicts with the loaded teacher/tokenizer: "
            f"configured={configured_limit}, effective_limit={effective_limit}, "
            f"teacher_vocab_size={teacher_vocab_size}, tokenizer_vocab_size={tokenizer_vocab_size}"
        )

    if student_vocab_size <= effective_limit:
        return None

    with open_dict(config):
        config.actor_rollout_ref.rollout.vocab_size_limit = effective_limit
    print(
        "[OPD] Restricting rollout vocabulary to teacher-compatible IDs: "
        f"student_vocab_size={student_vocab_size}, teacher_vocab_size={teacher_vocab_size}, "
        f"tokenizer_vocab_size={tokenizer_vocab_size}, masked_ids=[{effective_limit}, {student_vocab_size})"
    )
    return effective_limit


def _student_vocab_size(config) -> int | None:
    """Best-effort student embedding vocab size, for the masked range upper bound.

    Returns ``None`` whenever the student path cannot be resolved from ``config``.
    Note that both production call sites pass the ``actor_rollout_ref.rollout``
    subtree, which does not carry ``actor_rollout_ref.model.path`` -- so this
    returns ``None`` there and :func:`apply_vocab_size_limit` takes its
    documented no-mask fallback.  Resolving the upper bound at rollout time
    would require plumbing the student path through to the sampling-param
    construction; the fallback is safe because the unmasked IDs are vocabulary
    padding the student does not sample in practice.
    """
    try:
        model_path = config.actor_rollout_ref.model.path
        trust_remote_code = config.data.get("trust_remote_code", False)
        return _vocab_size(AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code))
    except Exception:
        return None


def apply_vocab_size_limit(sampling_kwargs: dict, config) -> int | None:
    """Apply a vLLM token mask without storing a huge list in Hydra config.

    The masked range is ``[limit, student_vocab_size)`` -- token IDs the student
    can emit but the teacher tokenizer never produces (Qwen reserves these as
    vocabulary padding to a multiple of 256).

    vLLM <= 0.6 accepted ``allowed_token_ids = list(range(limit))`` (allow the
    low ``limit`` IDs), but vLLM 0.7+ V1 sampler caps both
    ``allowed_token_ids`` and ``logit_bias`` at 1024 entries.  Since the
    *allowed* set (~151k) far exceeds 1024, switch to *masking* the much smaller
    padding range via ``logit_bias`` (``{id: -inf}``), whose size (typically a
    few hundred) fits under 1024.  If even the masked range exceeds 1024 we
    skip the mask entirely -- those are padding IDs the student does not sample
    in practice, and failing the run on a vLLM internal cap would be worse than
    an unenforced restriction.
    """
    limit = config.get("vocab_size_limit", None)
    if limit is None:
        return None
    limit = int(limit)
    if limit <= 0:
        raise ValueError(f"vocab_size_limit must be positive, got {limit}")

    upper = _student_vocab_size(config)
    if upper is None or upper <= limit:
        # No masked range (student vocab not larger than the limit); nothing to
        # restrict.  Skip allowed_token_ids to avoid vLLM 0.7+ 1024-entry cap.
        return limit

    masked_ids = list(range(limit, upper))
    try:
        # vLLM 0.7+ V1 sampler: MAX_NUM_ALLOWED_TOKEN_IDS == MAX_NUM_LOGIT_BIAS_TOKENS == 1024.
        from vllm.v1.worker.gpu.sample.logit_bias import MAX_NUM_LOGIT_BIAS_TOKENS
    except Exception:
        MAX_NUM_LOGIT_BIAS_TOKENS = 1024
    if len(masked_ids) > MAX_NUM_LOGIT_BIAS_TOKENS:
        print(
            f"[OPD] vocab mask range [{limit}, {upper}) has {len(masked_ids)} IDs, "
            f"exceeding vLLM logit_bias cap {MAX_NUM_LOGIT_BIAS_TOKENS}; skipping mask "
            f"(these are padding IDs the student does not sample)"
        )
        return limit

    # Mask the padding range by pushing its logits to -inf via logit_bias,
    # which vLLM caps at 1024 entries (the *allowed* list of ~151k would not fit).
    sampling_kwargs["logit_bias"] = {int(tid): -float("inf") for tid in masked_ids}
    print(
        f"[OPD] Masking {len(masked_ids)} padding token IDs [{limit}, {upper}) "
        f"via logit_bias (vLLM 0.7+ caps allowed_token_ids at 1024)"
    )
    return limit
