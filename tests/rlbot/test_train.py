"""One tiny PPO run end to end, then the saved model loads as an agent."""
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
