from unittest.mock import patch

import numpy as np
import torch
from tensordict import TensorDict

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.ray_trainer import AdvantageEstimator, compute_advantage


def _batch(include_loss_mask: bool) -> DataProto:
    batch = {
        "responses": torch.tensor([[1, 2, 0], [3, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1], [1, 0, 0]]),
        "response_mask": torch.tensor([[1, 1, 0], [1, 0, 0]]),
        "token_level_rewards": torch.zeros(2, 3),
    }
    if include_loss_mask:
        batch["loss_mask"] = torch.tensor([[0, 1, 0], [1, 0, 0]])
    return DataProto(
        batch=TensorDict(batch, batch_size=[2]),
        non_tensor_batch={
            "uid": np.array(["group", "group"], dtype=object),
            "traj_uid": np.array(["traj-0", "traj-1"], dtype=object),
        },
    )


def _run(data: DataProto, compute_mean_std_cross_steps=False):
    captured = {}

    def fake_grpo(*, token_level_rewards, response_mask, **kwargs):
        captured["mask"] = response_mask.clone()
        captured["compute_mean_std_cross_steps"] = kwargs["compute_mean_std_cross_steps"]
        return torch.zeros_like(token_level_rewards), torch.zeros_like(token_level_rewards)

    with patch("verl.trainer.ppo.ray_trainer.core_algos.compute_grpo_outcome_advantage", fake_grpo):
        compute_advantage(
            data,
            AdvantageEstimator.GRPO,
            multi_turn=True,
            compute_mean_std_cross_steps=compute_mean_std_cross_steps,
        )
    return captured


def test_multi_turn_grpo_derives_loss_mask_from_response_mask():
    data = _batch(include_loss_mask=False)

    captured = _run(data)

    assert torch.equal(captured["mask"], data.batch["response_mask"])
    assert torch.equal(data.batch["loss_mask"], data.batch["response_mask"])


def test_multi_turn_grpo_prefers_explicit_loss_mask():
    data = _batch(include_loss_mask=True)

    assert torch.equal(_run(data)["mask"], data.batch["loss_mask"])


def test_multi_turn_grpo_forwards_episode_baseline_mode():
    data = _batch(include_loss_mask=False)

    assert _run(data, compute_mean_std_cross_steps=False)["compute_mean_std_cross_steps"] is False
    assert _run(data, compute_mean_std_cross_steps=True)["compute_mean_std_cross_steps"] is True


def _advantages(rewards, traj_uids, *, cross_steps, normalize=False):
    token_rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1)
    mask = torch.ones_like(token_rewards)
    advantages, _ = core_algos.compute_grpo_outcome_advantage(
        token_level_rewards=token_rewards,
        response_mask=mask,
        index=np.array(["group"] * len(rewards), dtype=object),
        traj_index=np.array(traj_uids, dtype=object),
        norm_adv_by_std_in_grpo=normalize,
        compute_mean_std_cross_steps=cross_steps,
    )
    return advantages.squeeze(-1)


def test_single_turn_grpo_modes_are_equivalent():
    rewards = [0.0, 0.25, 0.5, 1.0]
    traj_uids = ["a", "b", "c", "d"]

    episode = _advantages(rewards, traj_uids, cross_steps=False)
    legacy = _advantages(rewards, traj_uids, cross_steps=True)

    assert torch.equal(episode, legacy)


def test_episode_level_baseline_weights_each_trajectory_once():
    # The first trajectory has three turn rows and reward 1; the second has one
    # row and reward 0. Episode-level mean is 0.5, while legacy row pooling is 0.75.
    rewards = [1.0, 1.0, 1.0, 0.0]
    traj_uids = ["long", "long", "long", "short"]

    episode = _advantages(rewards, traj_uids, cross_steps=False)
    legacy = _advantages(rewards, traj_uids, cross_steps=True)

    assert torch.allclose(episode, torch.tensor([0.5, 0.5, 0.5, -0.5]))
    assert torch.allclose(legacy, torch.tensor([0.25, 0.25, 0.25, -0.75]))


def test_episode_level_baseline_removes_turn_count_preference_for_equal_outcomes():
    # Repeating the same zero-outcome trajectory across more search turns must
    # not change the group baseline solely because that trajectory is longer.
    rewards = [0.0, 0.0, 0.0, 0.0, 1.0]
    traj_uids = ["search-fail"] * 4 + ["direct-success"]

    episode = _advantages(rewards, traj_uids, cross_steps=False)
    legacy = _advantages(rewards, traj_uids, cross_steps=True)

    assert torch.allclose(episode, torch.tensor([-0.5, -0.5, -0.5, -0.5, 0.5]))
    assert torch.allclose(legacy, torch.tensor([-0.2, -0.2, -0.2, -0.2, 0.8]))


def test_episode_level_std_normalization_uses_trajectory_distribution():
    rewards = [0.0, 0.0, 1.0]
    traj_uids = ["long", "long", "short"]

    advantages = _advantages(rewards, traj_uids, cross_steps=False, normalize=True)

    expected = torch.tensor([-0.7071058, -0.7071058, 0.7071058])
    assert torch.allclose(advantages, expected, atol=1e-5)
