"""Registry of agents available to the rlbot tools (watch, play_local, play_online, ...).

Each entry maps a CLI name to an `Agent` class constructed as `cls(id=name)`.
An agent's `act(observation, key) -> int32[5]` must be JAX-traceable.
"""
from generals.agents import ExpanderAgent, HunterAgent, RandomAgent
from generals.agents.harvester_agent import HarvesterAgent  # not exported from generals.agents
from generals.agents.qlearning_agent import QLearningAgent
from functools import partial

AGENTS = {
    "random": RandomAgent,
    "expander": ExpanderAgent,
    "hunter": HunterAgent,
    "harvester": HarvesterAgent,
}

AGENTS["sarsa"] = partial(QLearningAgent, weights_path="qcnn.eqx")
AGENTS["qlearning"] = partial(QLearningAgent, weights_path="qcnn.eqx")
