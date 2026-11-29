"""Network features, action encoding and legal sampling."""
import jax
import jax.numpy as jnp
import jax.random as jr

from rlbot import config, env
from rlbot.net import Net, decode, features, legal_mask, sample

SMALL = config.make(None, ["grid=6,6", "cities=0,1", "spawn_min=4", "truncation=20", "pool_size=64"])


def test_decode_matches_mask_layout():
    h, w = 6, 6
    assert decode(jnp.int32(8 * h * w), h, w).tolist() == [1, 0, 0, 0, 0]
    # k = split * 4 + dir; cell = r * w + c
    assert decode(jnp.int32((1 * 4 + 3) * h * w + 2 * w + 5), h, w).tolist() == [0, 2, 5, 3, 1]


def test_net_samples_legal_moves():
    _, pool = env.make_env(SMALL)
    _, obs = env.reset(SMALL, pool, 4)
    o = jax.tree.map(lambda x: x[0, 0], obs)
    net = Net(8, 1, key=jr.PRNGKey(0))
    assert features(o, 20).shape == (14, 6, 6)
    mask = legal_mask(o)
    for i in range(20):
        a, idx, logp, v = sample(net, o, jr.PRNGKey(i), 20)
        assert bool(mask[idx]) and jnp.isfinite(logp) and v.shape == ()


def test_saved_net_loads_as_agent(tmp_path):
    import equinox as eqx
    from rlbot.agents import make_agent
    cfg = config.make(None, ["channels=8", "blocks=1", "truncation=20"])
    config.save(cfg, tmp_path / "config.json")
    eqx.tree_serialise_leaves(tmp_path / "model.eqx", Net(8, 1, key=jr.PRNGKey(0)))
    _, pool = env.make_env(SMALL)
    _, obs = env.reset(SMALL, pool, 1)
    agent = make_agent(str(tmp_path))
    assert agent.act(jax.tree.map(lambda x: x[0, 0], obs), jr.PRNGKey(0)).shape == (5,)
