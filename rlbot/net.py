"""Policy/value network and the action encoding.

Input: 14 planes from the observation (log-scaled armies). Fully convolutional, so one
net plays any board size. Output: 8 logits per cell (4 directions x {all, half}) + 1 pass
logit, and a scalar value.

Flat action index: k * H * W + r * W + c with k = split * 4 + direction; pass = 8 * H * W.
"""
from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from generals.core.action import compute_valid_move_mask

N_PLANES = 14


def features(obs, truncation: int) -> jnp.ndarray:
    """One observation → (14, H, W) float32."""
    shape = obs.armies.shape
    area = shape[0] * shape[1]
    planes = [jnp.log1p(obs.armies.astype(jnp.float32)) / 4]
    planes += [x.astype(jnp.float32) for x in (obs.generals, obs.castles, obs.mountains, obs.neutral_cells,
                                                obs.owned_cells, obs.opponent_cells, obs.fog_cells,
                                                obs.structures_in_fog)]
    scalars = [obs.owned_land_count / area, jnp.log1p(obs.owned_army_count) / 6,
               obs.opponent_land_count / area, jnp.log1p(obs.opponent_army_count) / 6,
               obs.timestep / truncation]
    planes += [jnp.full(shape, s, jnp.float32) for s in scalars]
    return jnp.stack(planes)


def legal_mask(obs) -> jnp.ndarray:
    """(8 * H * W + 1,) bool, aligned with the flat logits. Pass is always legal."""
    m = jnp.transpose(compute_valid_move_mask(obs.armies, obs.owned_cells, obs.mountains), (2, 0, 1))
    return jnp.concatenate([m.reshape(-1), m.reshape(-1), jnp.ones(1, bool)])


def decode(idx: jnp.ndarray, h: int, w: int) -> jnp.ndarray:
    """Flat index → [pass, row, col, direction, split]."""
    is_pass = idx == 8 * h * w
    k, cell = idx // (h * w), idx % (h * w)
    a = jnp.stack([is_pass, cell // w, cell % w, k % 4, k // 4]).astype(jnp.int32)
    return jnp.where(is_pass, jnp.array([1, 0, 0, 0, 0], jnp.int32), a)


class Block(eqx.Module):
    c1: eqx.nn.Conv2d
    c2: eqx.nn.Conv2d

    def __init__(self, ch, key):
        k1, k2 = jr.split(key)
        self.c1 = eqx.nn.Conv2d(ch, ch, 3, padding=1, key=k1)
        self.c2 = eqx.nn.Conv2d(ch, ch, 3, padding=1, key=k2)

    def __call__(self, x):
        return jax.nn.relu(x + self.c2(jax.nn.relu(self.c1(x))))


class Net(eqx.Module):
    stem: eqx.nn.Conv2d
    blocks: list[Block]
    policy: eqx.nn.Conv2d
    pass_head: eqx.nn.Linear
    value: eqx.nn.MLP

    def __init__(self, channels: int = 32, blocks: int = 4, *, key):
        ks = jr.split(key, blocks + 4)
        self.stem = eqx.nn.Conv2d(N_PLANES, channels, 3, padding=1, key=ks[0])
        self.blocks = [Block(channels, k) for k in ks[1:blocks + 1]]
        self.policy = eqx.nn.Conv2d(channels, 8, 1, key=ks[-3])
        self.pass_head = eqx.nn.Linear(2 * channels, 1, key=ks[-2])
        self.value = eqx.nn.MLP(2 * channels, 1, 64, 1, key=ks[-1])

    def __call__(self, x):
        """(14, H, W) → flat logits (8 * H * W + 1,), value ()."""
        h = jax.nn.relu(self.stem(x))
        for b in self.blocks:
            h = b(h)
        pooled = jnp.concatenate([h.mean((1, 2)), h.max((1, 2))])
        logits = jnp.concatenate([self.policy(h).reshape(-1), self.pass_head(pooled)])
        return logits, self.value(pooled)[0]


def masked(logits, mask):
    return jnp.where(mask, logits, -1e9)


def sample(net: Net, obs, key, truncation: int, greedy: bool = False):
    """One observation → (action[5], flat index, log-prob, value)."""
    logits, v = net(features(obs, truncation))
    logits = masked(logits, legal_mask(obs))
    idx = jnp.argmax(logits) if greedy else jr.categorical(key, logits)
    logp = jax.nn.log_softmax(logits)[idx]
    h, w = obs.armies.shape
    return decode(idx, h, w), idx, logp, v
