from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector


class Tokenizer:
    def decode(self, value, skip_special_tokens=True):
        if isinstance(value, torch.Tensor):
            value = value.tolist()
        return " ".join(str(item) for item in value)


def test_trajectory_dump_writes_complete_episode(tmp_path, monkeypatch):
    monkeypatch.setenv("GTL_ROOT", str(tmp_path))
    config = OmegaConf.create({
        "trainer": {
            "trajectory_data_dir": str(tmp_path / "trajectories"),
            "trajectory_context": {"dataset": "alfworld", "method": "grpo"},
        }
    })
    collector = TrajectoryCollector(config, Tokenizer())
    step = {
        "active_masks": True,
        "input_ids": torch.tensor([1, 2]),
        "responses": torch.tensor([3]),
        "rewards": 10.0,
    }
    info = {
        "observation": "room",
        "model_response": "go north",
        "parsed_action": "go north",
        "is_action_valid": True,
        "task": "put apple",
        "extra.gamefile": "valid_unseen/task/trial/game.tw-pddl",
        "done": True,
    }
    collector._dump_trajectories(
        [[step]],
        [[info]],
        np.array([10.0]),
        np.array([1]),
        {"success_rate": np.array([1.0])},
        np.array(["trajectory-1"], dtype=object),
        np.array([1.0]),
        is_train=False,
    )
    path = tmp_path / "trajectories" / "validation" / "step-00000000-batch-00000001.jsonl"
    text = path.read_text(encoding="utf-8")
    assert '"traj_uid":"trajectory-1"' in text
    assert '"task_identity":"valid_unseen/task/trial/game.tw-pddl"' in text
    assert '"response":"go north"' in text
    assert '"termination_reason":"done"' in text


def test_trajectory_dump_uses_webshop_task_id(tmp_path, monkeypatch):
    monkeypatch.setenv("GTL_ROOT", str(tmp_path))
    config = OmegaConf.create({
        "trainer": {
            "trajectory_data_dir": str(tmp_path / "trajectories"),
            "trajectory_context": {"dataset": "webshop", "method": "grpo"},
        }
    })
    collector = TrajectoryCollector(config, Tokenizer())
    step = {
        "active_masks": True,
        "input_ids": torch.tensor([1]),
        "responses": torch.tensor([2]),
        "rewards": 0.0,
    }
    info = {
        "observation": "search page",
        "model_response": "search[tea]",
        "parsed_action": "search[tea]",
        "is_action_valid": True,
        "task": "buy tea",
        "task_id": 123,
        "done": False,
    }
    collector._dump_trajectories(
        [[step]], [[info]], np.array([0.0]), np.array([1]),
        {"success_rate": np.array([0.0])},
        np.array(["trajectory-ws"], dtype=object), np.array([1.0]),
        is_train=False,
    )
    path = tmp_path / "trajectories" / "validation" / "step-00000000-batch-00000001.jsonl"
    assert '"task_identity":123' in path.read_text(encoding="utf-8")


def test_trajectory_dump_rejects_outside_share(tmp_path, monkeypatch):
    monkeypatch.setenv("GTL_ROOT", str(tmp_path / "allowed"))
    config = OmegaConf.create({"trainer": {"trajectory_data_dir": str(tmp_path / "outside")}})
    collector = TrajectoryCollector(config, Tokenizer())
    try:
        collector._dump_trajectories([], [], np.array([]), np.array([]), {}, np.array([]), np.array([]), is_train=True)
    except ValueError as exc:
        assert "must be inside" in str(exc)
    else:
        raise AssertionError("outside trajectory path was accepted")
