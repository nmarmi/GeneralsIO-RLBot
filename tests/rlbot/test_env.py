"""Config, batched env and arena."""
import pytest

from rlbot import config, env
from rlbot.agents import make_agent
from rlbot.arena import as_act, match

SMALL = config.make(None, ["grid=6,6", "cities=0,1", "spawn_min=4", "truncation=20", "pool_size=64"])


def test_overrides_and_round_trip(tmp_path):
    cfg = config.make("stage2", ["grid=10,10", "perfect_info=true", "mountains=0,1", "max_size=none",
                                 "opponent=self", "eval_opponents=random,hunter", "lr=1"])
    assert cfg.grid == (10, 10) and cfg.perfect_info and cfg.max_size is None and cfg.opponent == "self"
    assert cfg.mountains == (0.0, 1.0) and cfg.eval_opponents == ("random", "hunter") and cfg.lr == 1.0
    config.save(cfg, tmp_path / "c.json")
    assert config.load(tmp_path / "c.json") == cfg
    with pytest.raises(KeyError):
        config.make(None, ["gird=1,1"])


def test_reset_gives_distinct_boards():
    _, pool = env.make_env(SMALL)
    states, obs = env.reset(SMALL, pool, 8)
    assert len({states.armies[i].tobytes() + states.mountains[i].tobytes() for i in range(8)}) == 8
    assert obs.armies.shape == (8, 2, 6, 6)


def test_fog_setting_respected():
    _, pool = env.make_env(SMALL)
    assert not bool(env.reset(SMALL, pool, 4)[1].fog_cells.any())   # default perfect_info=True
    cfg = config.make(None, ["grid=6,6", "spawn_min=4", "pool_size=8", "perfect_info=false"])
    assert bool(env.reset(cfg, env.make_env(cfg)[1], 4)[1].fog_cells.any())


def test_expander_beats_random():
    cfg = config.make("stage1", ["pool_size=128"])
    genv, pool = env.make_env(cfg)
    r = match(cfg, genv, pool, as_act(make_agent("expander")), as_act(make_agent("random")), 64)
    assert r["games"] == 128 and r["score"] > 0.9
