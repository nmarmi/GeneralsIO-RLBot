"""Agents for the rlbot tools (arena, watch, play_local, play_online).

`make_agent(name)` takes a scripted bot name or a trained run: `runs/<name>` (its
model.eqx) or a path to a .eqx file next to its config.json. Every agent has the
upstream interface `act(observation, key) -> int32[5]`, JAX-traceable.
"""
from pathlib import Path

import equinox as eqx

from generals.agents import Agent, ExpanderAgent, HunterAgent, RandomAgent
from generals.agents.harvester_agent import HarvesterAgent  # not exported from generals.agents
from rlbot import config
from rlbot.net import Net, sample

AGENTS = {
    "random": RandomAgent,
    "expander": ExpanderAgent,
    "hunter": HunterAgent,
    "harvester": HarvesterAgent,
}


class NetAgent(Agent):
    def __init__(self, net: Net, truncation: int, greedy: bool = False, id: str = "net"):
        super().__init__(id)
        self.net, self.truncation, self.greedy = net, truncation, greedy

    def act(self, observation, key):
        return _act(self.net, observation, key, self.truncation, self.greedy)


@eqx.filter_jit
def _act(net, obs, key, truncation, greedy):
    return sample(net, obs, key, truncation, greedy)[0]


def load_net(path) -> tuple[Net, config.Config]:
    path = Path(path)
    file = path / "model.eqx" if path.is_dir() else path
    cfg = config.load(file.parent / "config.json")
    skeleton = Net(cfg.channels, cfg.blocks, key=__import__("jax").random.PRNGKey(0))
    return eqx.tree_deserialise_leaves(file, skeleton), cfg


def make_agent(name: str, greedy: bool = False) -> Agent:
    if name in AGENTS:
        return AGENTS[name](id=name)
    if Path(name).exists():
        net, cfg = load_net(name)
        return NetAgent(net, cfg.truncation, greedy, id=Path(name).stem)
    raise ValueError(f"unknown agent {name!r}: use one of {list(AGENTS)} or a run directory / .eqx file")
