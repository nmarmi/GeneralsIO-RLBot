"""One tiny PPO run end to end, then the saved model loads as an agent."""
import json

import jax
import jax.random as jr

from rlbot import config, env
from rlbot.agents import make_agent
from rlbot.train import train


def test_tiny_training_run_and_reload(tmp_path):
    cfg = config.make(None, ["grid=6,6", "spawn_min=4", "truncation=30", "pool_size=64", "num_envs=8",
                             "rollout=16", "iterations=2", "eval_every=2", "eval_games=8", "channels=8",
                             "blocks=1", "minibatches=2", "epochs=1", "name=tiny", "opponent=self",
                             "snapshot_every=1"])
    train(cfg, out_root=tmp_path)
    agent = make_agent(str(tmp_path / "tiny"))
    _, obs = env.reset(cfg, env.make_env(cfg)[1], 1)
    a = agent.act(jax.tree.map(lambda x: x[0, 0], obs), jr.PRNGKey(0))
    assert a.shape == (5,)


def test_replays_saved_during_training(tmp_path):
    import json

    import numpy as np

    from rlbot.replay import load_replay
    cfg = config.make(None, ["grid=6,6", "spawn_min=4", "truncation=30", "pool_size=64", "num_envs=8",
                             "rollout=16", "iterations=2", "eval_every=2", "eval_games=4", "channels=8",
                             "blocks=1", "minibatches=2", "epochs=1", "name=rep", "replay_every=1",
                             "replay_games=2", "replay_opponents=random,self"])
    train(cfg, out_root=tmp_path)
    rows = [json.loads(l) for l in (tmp_path / "rep" / "replays" / "index.jsonl").read_text().splitlines()]
    assert [(r["iter"], r["opponent"]) for r in rows] == [(i, o) for i in (0, 1, 2) for o in ("random", "self")
                                                         for _ in range(2)]
    states, actions, meta = load_replay(tmp_path / "rep" / "replays" / rows[-1]["file"])
    assert len(states) == len(actions) + 1 == meta["length"] + 1 and actions.shape[1:] == (2, 5)
    assert meta["iter"] == 2 and meta["opponent"] == "self" and meta["result"] in ("win", "loss", "draw")
    # the first state is the untouched board, and play actually happened
    assert int(states[0].time) == 0 and int(states[-1].time) == len(actions)
    assert not np.array_equal(np.asarray(states[0].armies), np.asarray(states[-1].armies))


def test_trained_run_as_fixed_opponent(tmp_path):
    base = ["grid=6,6", "spawn_min=4", "truncation=30", "pool_size=64", "num_envs=8", "rollout=16",
            "eval_games=4", "channels=8", "blocks=1", "minibatches=2", "epochs=1", "replay_every=0"]
    train(config.make(None, base + ["iterations=1", "eval_every=1", "name=base"]), out_root=tmp_path)
    # a trained run is a valid training opponent and eval opponent
    cfg = config.make(None, base + ["iterations=1", "eval_every=1", "name=vsrun", f"opponent={tmp_path / 'base'}",
                                    f"eval_opponents=random,{tmp_path / 'base'}"])
    train(cfg, out_root=tmp_path)
    ev = json.loads((tmp_path / "vsrun" / "eval.jsonl").read_text().splitlines()[0])
    assert str(tmp_path / "base") in ev


def test_self_play_with_scripted_mix_and_snapshot_pool(tmp_path):
    import csv
    cfg = config.make(None, ["grid=6,6", "spawn_min=4", "truncation=30", "pool_size=64", "num_envs=8",
                             "rollout=16", "iterations=4", "eval_every=4", "eval_games=4", "channels=8",
                             "blocks=1", "minibatches=2", "epochs=1", "name=mix", "opponent=self",
                             "snapshot_every=1", "latest_prob=0.0", "scripted_frac=0.25", "mix_opponent=expander",
                             "replay_every=0"])
    train(cfg, out_root=tmp_path)
    rows = list(csv.DictReader(open(tmp_path / "mix" / "log.csv")))
    assert {"win_bot", "loss_snap", "opp_iter"} <= set(rows[0])
    # latest_prob=0: every refresh picks an *earlier* snapshot, never the one just added
    assert all(float(r["opp_iter"]) < int(r["iter"]) for r in rows)


def test_hours_cap_stops_early_with_a_final_eval(tmp_path):
    cfg = config.make(None, ["grid=6,6", "spawn_min=4", "truncation=30", "pool_size=64", "num_envs=8",
                             "rollout=16", "iterations=50", "eval_every=100", "eval_games=4", "channels=8",
                             "blocks=1", "minibatches=2", "epochs=1", "name=cap", "replay_every=0", "hours=1e-9"])
    train(cfg, out_root=tmp_path)
    evals = (tmp_path / "cap" / "eval.jsonl").read_text().splitlines()
    assert len(evals) == 1 and json.loads(evals[0])["iter"] == 1
    assert (tmp_path / "cap" / "model_1.eqx").exists()
