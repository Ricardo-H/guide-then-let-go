from types import SimpleNamespace

import pytest

from agent_system.multi_turn_rollout.rollout_loop import TrajectoryCollector
from verl.workers.fsdp_workers import ActorRolloutRefWorker


class ShardingManager:
    def __init__(self):
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.exited += 1


class WorkerGroup:
    def __init__(self):
        self.started = 0
        self.stopped = 0

    def start_rollout_generation_session(self):
        self.started += 1

    def stop_rollout_generation_session(self):
        self.stopped += 1


def collector(reuse):
    instance = object.__new__(TrajectoryCollector)
    instance.config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout={"reuse_weights_across_turns": reuse},
        )
    )
    return instance


def test_worker_generation_session_is_reentrant():
    worker = object.__new__(ActorRolloutRefWorker)
    worker._is_rollout = True
    worker._rollout_generation_session_depth = 0
    worker.rollout_sharding_manager = ShardingManager()

    start = ActorRolloutRefWorker.start_rollout_generation_session.__wrapped__
    stop = ActorRolloutRefWorker.stop_rollout_generation_session.__wrapped__

    assert start(worker) == 1
    assert start(worker) == 2
    assert worker.rollout_sharding_manager.entered == 1
    assert stop(worker) == 1
    assert worker.rollout_sharding_manager.exited == 0
    assert stop(worker) == 0
    assert worker.rollout_sharding_manager.exited == 1
    assert stop(worker) == 0
    assert worker.rollout_sharding_manager.exited == 1


def test_collector_session_gate_and_fallback():
    group = WorkerGroup()
    enabled = collector(True)
    assert enabled._start_rollout_generation_session(group)
    enabled._stop_rollout_generation_session(group, True)
    assert (group.started, group.stopped) == (1, 1)

    disabled = collector(False)
    assert not disabled._start_rollout_generation_session(group)
    disabled._stop_rollout_generation_session(group, False)
    assert (group.started, group.stopped) == (1, 1)

    assert not enabled._start_rollout_generation_session(object())


def test_collector_cleans_up_failed_session_start():
    class FailingGroup(WorkerGroup):
        def start_rollout_generation_session(self):
            self.started += 1
            raise RuntimeError("start failed")

    group = FailingGroup()
    instance = collector(True)
    with pytest.raises(RuntimeError, match="start failed"):
        instance._start_rollout_generation_session(group)
    assert (group.started, group.stopped) == (1, 1)
