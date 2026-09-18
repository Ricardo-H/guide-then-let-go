import pytest
from omegaconf import OmegaConf

from agent_system.environments.env_package.search.projection import search_projection
from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv
from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.utils import (
    compute_score,
    normalize_answer,
)


class ToolGroup:
    def __init__(self):
        self.queries = []

    def execute_tool(self, tool_name, tool_input):
        self.queries.append((tool_name, tool_input))
        return '{"result": "Doc 1: Paris\\nParis is the capital of France."}'

    def close(self):
        return None


def search_config():
    return OmegaConf.create({
        "search_url": "http://127.0.0.1:8000/retrieve",
        "topk": 3,
        "timeout": 5,
        "log_requests": False,
    })


def test_search_projection_extracts_search_and_answer():
    projected, valid = search_projection([
        "<think>x</think><search>capital of France</search>",
        "<answer>Paris</answer>",
        "invalid",
    ])
    assert projected == ["<search>capital of France</search>", "<answer>Paris</answer>", ""]
    assert valid == [1, 1, 0]


def test_search_exact_match_normalization():
    assert normalize_answer("The Paris!") == "paris"
    assert compute_score("<answer>The Paris!</answer>", {"target": ["Paris"]}) == 1.0
    assert compute_score("<answer>London</answer>", {"target": ["Paris"]}) == 0.0


def test_search_env_search_then_answer(monkeypatch):
    env = SearchEnv(search_config())
    tool_group = ToolGroup()
    tool_group.name = "SearchToolGroup"
    monkeypatch.setattr(env, "tool_groups", [tool_group])
    env.reset({"ground_truth": {"target": ["Paris"]}, "max_turns": 4, "data_source": "nq"})

    output = env.step("<search>capital of France</search>")
    assert "<information>" in output["observations"][0]["content"]
    assert output["reward"] == 0 and not output["done"]
    assert output["metadata"]["tool_input"] == ["capital of France"]

    output = env.step("<answer>Paris</answer>")
    assert output["observations"] == []
    assert output["reward"] == 1 and output["done"]
    assert output["metadata"]["data_source"] == "nq"
