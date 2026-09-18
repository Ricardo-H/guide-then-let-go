from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf, open_dict

from verl.trainer.ppo.vocab_compat import apply_vocab_size_limit, configure_teacher_vocab_limit


class FakeTokenizer:
    def __init__(self, max_token_id, vocab_size=None):
        self.max_token_id = max_token_id
        self.vocab_size = vocab_size if vocab_size is not None else max_token_id + 1

    def get_vocab(self):
        return {"token": self.max_token_id}

    def __len__(self):
        return self.vocab_size


def config():
    return OmegaConf.create({
        "data": {"trust_remote_code": False},
        "actor_rollout_ref": {
            "model": {"path": "student"},
            "ref": {"model": {"path": "teacher"}},
            "rollout": {"vocab_size_limit": None},
        },
    })


def test_larger_student_vocab_sets_teacher_limit(monkeypatch):
    sizes = {"student": 152064, "teacher": 151936}
    monkeypatch.setattr(
        "verl.trainer.ppo.vocab_compat.AutoConfig.from_pretrained",
        lambda path, **_: SimpleNamespace(vocab_size=sizes[path]),
    )
    cfg = config()

    assert configure_teacher_vocab_limit(cfg, FakeTokenizer(151935)) == 151936
    assert cfg.actor_rollout_ref.rollout.vocab_size_limit == 151936

    # Called the way the rollout workers call it: with the rollout subtree, which
    # cannot resolve the student vocab size, so the documented no-mask fallback
    # applies and the limit is still reported.
    sampling_kwargs = {}
    assert apply_vocab_size_limit(sampling_kwargs, cfg.actor_rollout_ref.rollout) == 151936
    assert sampling_kwargs == {}


def test_tokenizer_smaller_than_teacher_uses_tokenizer_limit(monkeypatch):
    sizes = {"student": 152064, "teacher": 151936}
    monkeypatch.setattr(
        "verl.trainer.ppo.vocab_compat.AutoConfig.from_pretrained",
        lambda path, **_: SimpleNamespace(vocab_size=sizes[path]),
    )
    cfg = config()

    assert configure_teacher_vocab_limit(cfg, FakeTokenizer(151664, vocab_size=151665)) == 151665
    assert cfg.actor_rollout_ref.rollout.vocab_size_limit == 151665

    sampling_kwargs = {}
    assert apply_vocab_size_limit(sampling_kwargs, cfg.actor_rollout_ref.rollout) == 151665


def test_resolvable_student_vocab_masks_the_padding_range(monkeypatch):
    """When the upper bound IS resolvable, the padding range is masked.

    vLLM 0.7+ caps both ``allowed_token_ids`` and ``logit_bias`` at 1024
    entries, so the mask must cover the small padding range rather than allow
    the ~151k-entry low range.
    """
    sizes = {"student": 152064, "teacher": 151936}
    monkeypatch.setattr(
        "verl.trainer.ppo.vocab_compat.AutoConfig.from_pretrained",
        lambda path, **_: SimpleNamespace(vocab_size=sizes[path]),
    )
    cfg = config()
    with open_dict(cfg):
        cfg.actor_rollout_ref.rollout.vocab_size_limit = 151936
        # A config that does carry the student path, unlike the rollout subtree.
        cfg.actor_rollout_ref.rollout.data = cfg.data
        cfg.actor_rollout_ref.rollout.actor_rollout_ref = cfg.actor_rollout_ref

    sampling_kwargs = {}
    assert apply_vocab_size_limit(sampling_kwargs, cfg.actor_rollout_ref.rollout) == 151936
    assert "allowed_token_ids" not in sampling_kwargs
    masked = sampling_kwargs["logit_bias"]
    assert len(masked) == 152064 - 151936
    assert min(masked) == 151936 and max(masked) == 152063
    assert set(masked.values()) == {-float("inf")}


def test_oversized_mask_range_is_skipped(monkeypatch):
    """A padding range above the vLLM cap is left unmasked rather than fatal."""
    sizes = {"student": 160000, "teacher": 151936}
    monkeypatch.setattr(
        "verl.trainer.ppo.vocab_compat.AutoConfig.from_pretrained",
        lambda path, **_: SimpleNamespace(vocab_size=sizes[path]),
    )
    cfg = config()
    with open_dict(cfg):
        cfg.actor_rollout_ref.rollout.vocab_size_limit = 151936
        cfg.actor_rollout_ref.rollout.data = cfg.data
        cfg.actor_rollout_ref.rollout.actor_rollout_ref = cfg.actor_rollout_ref

    sampling_kwargs = {}
    assert apply_vocab_size_limit(sampling_kwargs, cfg.actor_rollout_ref.rollout) == 151936
    assert sampling_kwargs == {}


def test_incompatible_tokenizer_is_rejected(monkeypatch):
    sizes = {"student": 152064, "teacher": 151936}
    monkeypatch.setattr(
        "verl.trainer.ppo.vocab_compat.AutoConfig.from_pretrained",
        lambda path, **_: SimpleNamespace(vocab_size=sizes[path]),
    )

    with pytest.raises(ValueError, match="outside the teacher vocabulary"):
        configure_teacher_vocab_limit(config(), FakeTokenizer(151936))


def test_equal_vocab_needs_no_mask(monkeypatch):
    monkeypatch.setattr(
        "verl.trainer.ppo.vocab_compat.AutoConfig.from_pretrained",
        lambda path, **_: SimpleNamespace(vocab_size=151936),
    )
    cfg = config()

    assert configure_teacher_vocab_limit(cfg, FakeTokenizer(151935)) is None
    assert cfg.actor_rollout_ref.rollout.vocab_size_limit is None
