import json

import pytest

# The microbatch writer is a static method on RayPPOTrainer; importing it pulls
# in the full verl stack (pandas/omegaconf/tensordict/ray).  Skip when those are
# unavailable so this unit test only runs in the full trainer environment.
pytest.importorskip("pandas")
pytest.importorskip("omegaconf")
pytest.importorskip("tensordict")
pytest.importorskip("ray")

from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # noqa: E402


def test_write_val_microbatch_metrics_emits_jsonl(tmp_path):
    records = [
        {"index": 0, "n_episodes": 2, "metrics": {"val/alfworld/test_score": 0.5},
         "episode_rewards": [0.0, 1.0], "traj_uids": ["a", "b"]},
        {"index": 1, "n_episodes": 1, "metrics": {"val/alfworld/test_score": 1.0},
         "episode_rewards": [1.0], "traj_uids": ["c"]},
    ]
    out = tmp_path / "eval-cell"
    RayPPOTrainer._write_val_microbatch_metrics(out, records)

    lines = (out / "val_microbatch_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert first["index"] == 0
    assert first["n_episodes"] == 2
    assert first["episode_rewards"] == [0.0, 1.0]
    assert first["traj_uids"] == ["a", "b"]
    assert first["metrics"]["val/alfworld/test_score"] == 0.5


def test_write_val_microbatch_metrics_creates_dir(tmp_path):
    out = tmp_path / "nested" / "eval-cell"
    RayPPOTrainer._write_val_microbatch_metrics(out, [])
    assert (out / "val_microbatch_metrics.jsonl").is_file()
    assert (out / "val_microbatch_metrics.jsonl").read_text() == ""
