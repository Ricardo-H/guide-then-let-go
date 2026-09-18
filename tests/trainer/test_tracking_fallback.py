import sys
from types import SimpleNamespace

from verl.utils.tracking import Tracking


def test_wandb_online_failure_falls_back_offline(monkeypatch):
    calls = []

    def init(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise RuntimeError("network unavailable")

    fake_wandb = SimpleNamespace(init=init, log=lambda **_: None, finish=lambda **_: None)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setenv("WANDB_MODE", "online")

    tracking = Tracking("project", "experiment", default_backend="wandb", config={"x": 1})

    assert tracking.logger["wandb"] is fake_wandb
    assert len(calls) == 2
    assert calls[1]["mode"] == "offline"
