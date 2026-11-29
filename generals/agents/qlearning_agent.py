"""Agent wrapper that plays Generals using a trained QCNN.

Replaces the hand-written ExpanderAgent scoring with:
    observation -> augment_obs (memory/history) -> QCNN -> mask -> pick move

This class is for PLAYING / EVALUATING one game at a time against other agents.
The training loop should call the pure functions directly (vmapped over many games),
not this class.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from generals.core.action import compute_valid_move_mask_obs
from generals.core.observation import Observation

from .agent import Agent
from ..networks.common import augment_obs, init_obs_state, obs_to_array, decode_action
from ..networks.my_agent import select_action, QCNN

import os


@eqx.filter_jit
def _act(model, observation, valid_mask, obs_state, key, eps, pad_to):
    """Pure function: (model, obs, memory) -> (action, new_memory).

    eqx.filter_jit (not jax.jit) because the model holds non-array leaves
    such as jax.nn.relu.
    """
    obs_arr = obs_to_array(observation)                  # (14, H, W)
    aug_obs, new_obs_state = augment_obs(obs_arr, obs_state)  # (38, p, p)

    q = model(aug_obs)                                   # (9*p*p,)
    idx = select_action(q, valid_mask, pad_to, key, eps=eps)
    action = decode_action(idx, pad_to)                  # [is_pass, row, col, dir, is_half]
    return action, new_obs_state


class QLearningAgent(Agent):
    stateful = True    # play_local checks this flag, so it does not wrap act() in jax.jit

    def __init__(self, id: str = "QLearning", model=None, pad_to: int = 4,
                 eps: float = 0.0, weights_path: str | None = "qcnn_sarsa.eqx",
                 seed: int = 0):
        super().__init__(id)
        self.pad_to = pad_to
        self.eps = eps
        self.obs_state = init_obs_state(pad_to, pad_to)

        # Build a network with the right shape; load trained weights if a file exists.
        template = QCNN(jax.random.PRNGKey(seed), in_channels=38, pad_to=pad_to)
        if model is None:
            if weights_path and os.path.exists(weights_path):
                model = eqx.tree_deserialise_leaves(weights_path, template)
            else:
                print(f"WARNING: {weights_path} not found, using an UNTRAINED network")
                model = template
        self.model = model

    def reset(self):
        # The fog memory (seen cells, last-seen enemy army, history) must be
        # cleared at the start of every game.
        self.obs_state = init_obs_state(self.pad_to, self.pad_to)

    def act(self, observation: Observation, key: jnp.ndarray) -> jnp.ndarray:
        valid_mask = compute_valid_move_mask_obs(observation)   # (H, W, 4)
        action, self.obs_state = _act(
            self.model, observation, valid_mask, self.obs_state,
            key, jnp.float32(self.eps), self.pad_to,
        )
        return action.astype(jnp.int32)