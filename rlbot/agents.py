"""Agents for the rlbot tools (arena, watch, play_local, play_online).

`make_agent(name)` builds an agent from its name. Every agent has the upstream
interface `act(observation, key) -> int32[5]`, JAX-traceable.
"""
from generals.agents import Agent, ExpanderAgent, HunterAgent, RandomAgent
from generals.agents.harvester_agent import HarvesterAgent  # not exported from generals.agents

AGENTS = {
    "random": RandomAgent,
    "expander": ExpanderAgent,
    "hunter": HunterAgent,
    "harvester": HarvesterAgent,
}


def make_agent(name: str) -> Agent:
    if name in AGENTS:
        return AGENTS[name](id=name)
    raise ValueError(f"unknown agent {name!r}: use one of {list(AGENTS)}")
