"""Batched classic 1v1 games built from a Config, plus a jitted game loop for evaluation.

Fixes the upstream pool trap: upstream states all start at pool_idx 0, so batched games
auto-reset into the same boards. Here game i starts at its own stretch of the pool.

    genv, pool = make_env(cfg)
    states, obs = reset(cfg, pool, n=256)        # obs fields: (n, 2, ...) = [game, seat]
    ts, states = step(genv, pool, states, actions)   # actions (n, 2, 5)
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from generals import GeneralsEnv
from generals.core import game


def make_env(cfg, seed: int = 0):
    size = (dict(min_grid_size=cfg.grid[0], max_grid_size=cfg.max_size, pad_to=cfg.max_size)
            if cfg.max_size else dict(grid_dims=tuple(cfg.grid)))
    genv = GeneralsEnv(**size, truncation=cfg.truncation, perfect_info=cfg.perfect_info,
                       num_castles_range=tuple(cfg.cities), castle_val_range=tuple(cfg.city_army),
                       mountain_density_range=tuple(cfg.mountains), min_generals_distance=cfg.spawn_min,
                       pool_size=cfg.pool_size)
    pool, _ = genv.reset(jr.PRNGKey(seed))
    return genv, pool


def observe(perfect_info: bool, states):
    return jax.vmap(game.get_full_observations if perfect_info else game.get_observations)(states)


def reset(cfg, pool, n: int):
    size = pool.armies.shape[0]
    assert size >= n, f"pool_size {size} < {n} games: games would share boards"
    idx = jnp.arange(n) * (size // n)
    # pool_idx = next board on auto-reset (idx itself is the board being played now)
    states = jax.tree.map(lambda x: x[idx], pool)._replace(pool_idx=(idx + 1).astype(jnp.int32))
    return states, observe(cfg.perfect_info, states)


def step(genv, pool, states, actions):
    return jax.vmap(genv.step, in_axes=(0, 0, None))(states, actions, pool)


def seat(tree, i):
    return jax.tree.map(lambda x: x[:, i], tree)


@eqx.filter_jit
def play(cfg, genv, pool, key, act0, act1, n, params=None):
    """Play the first game on each of n boards. act_i(params, obs, key) -> action (unbatched);
    `params` (e.g. a net) is a jit argument so new weights don't recompile.
    Returns per game: winner seat (-1 = draw) and length in ticks."""
    states, obs = reset(cfg, pool, n)

    def body(carry, _):
        states, obs, key, done, winner, length = carry
        key, k0, k1 = jr.split(key, 3)
        a = jnp.stack([jax.vmap(act0, (None, 0, 0))(params, seat(obs, 0), jr.split(k0, n)),
                       jax.vmap(act1, (None, 0, 0))(params, seat(obs, 1), jr.split(k1, n))], axis=1)
        ts, states = step(genv, pool, states, a)
        first = (ts.terminated | ts.truncated) & ~done
        winner = jnp.where(first, jnp.where(ts.terminated, ts.info.winner, -1), winner)
        length = jnp.where(first, ts.last_state.time, length)
        return (states, ts.observation, key, done | first, winner, length), None

    init = (states, obs, key, jnp.zeros(n, bool), jnp.full(n, -1, jnp.int32), jnp.zeros(n, jnp.int32))
    (*_, done, winner, length), _ = jax.lax.scan(body, init, None, length=cfg.truncation + 1)
    return winner, length
