import jax
import jax.numpy as jnp


"""Fully convolutional Q-network for Generals.io (Equinox).

Adapted from the Equinox MNIST CNN example. Differences from the classifier:
  - padded convolutions keep the board size (one output per cell)
  - no flatten / Linear layers
  - a 1x1 conv head outputs 9 values per cell (the paper's action layout)
  - no softmax: outputs are Q-values, not probabilities

Uses helpers from AverageJoe's networks/common.py (add attribution when you copy it).
"""

import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float

from .common import normalize_observations, prepare_action_mask


class QCNN(eqx.Module):
    convs: list
    head: eqx.nn.Conv2d
    pad_to: int = eqx.field(static=True)

    def __init__(self, key, in_channels=38, width=64, n_actions=9, pad_to=8):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.pad_to = pad_to
        self.convs = [
            eqx.nn.Conv2d(in_channels, width, kernel_size=3, padding=1, key=k1),
            eqx.nn.Conv2d(width, width, kernel_size=3, padding=1, key=k2),
            eqx.nn.Conv2d(width, width, kernel_size=3, padding=1, key=k3),
        ]
        self.head = eqx.nn.Conv2d(width, n_actions, kernel_size=1, key=k4)

    def __call__(self, obs):
        x = normalize_observations(obs.astype(jnp.float32))
        for conv in self.convs:
            x = jax.nn.relu(conv(x))      # activation applied here, not stored in the list
        return self.head(x).reshape(-1)   # (9 * p * p,) raw Q-values


def masked_q(q, mask, pad_to):
    """Pass exists once per cell (p*p identical copies), which makes random exploration
    pick pass most of the time. So pass is only allowed when no other move is legal."""
    no_pass = prepare_action_mask(mask, pad_to, allow_pass=False).reshape(-1)
    with_pass = prepare_action_mask(mask, pad_to, allow_pass=True).reshape(-1)
    penalty = jnp.where(jnp.any(mask > 0), no_pass, with_pass)
    return q + penalty


def select_action(q, mask, pad_to, key, eps=None):
    """Choose a flat action index from one board's Q-values.

    eps:         epsilon-greedy (uniform over legal moves with prob eps)
    temperature: softmax exploration (use one or the other; neither = greedy)
    """
    mq = masked_q(q, mask, pad_to)
    greedy = jnp.argmax(mq)
    if eps is None:
        return greedy
    k1, k2 = jax.random.split(key)
    legal = (mq > -1e8).astype(jnp.float32)
    random_idx = jax.random.categorical(k1, jnp.log(legal + 1e-20))
    explore = jax.random.uniform(k2) < eps
    return jnp.where(explore, random_idx, greedy)


if __name__ == "__main__":
    # Shape check on dummy data -- run this before touching the simulator.
    p, C = 8, 38
    key = jax.random.PRNGKey(0)
    model = QCNN(key, in_channels=C, pad_to=p)

    obs = jnp.zeros((C, p, p))
    q = model(obs)
    assert q.shape == (9 * p * p,), q.shape

    # Batch of 4 boards via vmap (the model itself handles a single board)
    batch = jnp.zeros((4, C, p, p))
    qb = jax.vmap(model)(batch)
    assert qb.shape == (4, 9 * p * p), qb.shape
    print("ok", q.shape, qb.shape)