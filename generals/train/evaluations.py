"""Evaluation functions: play network vs random or vs opponent."""

import jax
import jax.numpy as jnp
import jax.random as jrandom
import equinox as eqx
from typing import NamedTuple

from generals.core.game import get_observation
from generals.core.action import compute_valid_move_mask

from networks.common import (
    obs_to_array,
    random_action,
    reset_done_envs,
    decode_action,
    masked_q
)



@jax.jit(static_argnames=["env", "truncation", "n_maps", "grid_size", "augment_fn", "reset_fn", "greedy_fn"])
def evaluate(env, network, key, truncation, n_maps, grid_size,
             obs_state, augment_fn, reset_fn, greedy_fn, pool=None):
    """Play n_maps maps as both player positions vs random.

    Each map is played twice: once with network as p0, once as p1.
    Returns (wins, losses, draws, finished, won_both, lost_both, split, key).
    """
    step_fn = (lambda s, a: env.step(s, a, pool)) if pool is not None else env.step
    key, key_fwd, key_rev = jrandom.split(key, 3)
    key, *init_keys = jrandom.split(key, n_maps + 1)
    init_keys_arr = jnp.stack(init_keys)

    # ---- Forward: network=p0, random=p1 ----
    states_fwd = jax.vmap(env.init_state)(init_keys_arr)

    def scan_fwd(carry, _):
        states, rng, finished, net_won, net_lost, drew, obs_st = carry
        obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(states)
        obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(states)

        obs_arr = jax.vmap(obs_to_array)(obs_p0)
        masks = jax.vmap(lambda o: compute_valid_move_mask(o.armies, o.owned_cells, o.mountains))(obs_p0)
        obs_aug, obs_st = jax.vmap(augment_fn)(obs_arr, obs_st)
        temporal = jnp.stack([obs_st.opponent_army_history, obs_st.opponent_land_history], axis=1)
        a0 = jax.vmap(greedy_fn, in_axes=(None, 0, 0, 0))(network, obs_aug, masks, temporal)

        rng, *ks = jrandom.split(rng, n_maps + 1)
        a1 = jax.vmap(random_action)(jnp.stack(ks), obs_p1)

        actions = jnp.stack([a0, a1], axis=1)
        timesteps, new_states = jax.vmap(step_fn)(states, actions)

        dones = timesteps.terminated | timesteps.truncated
        new_done = dones & ~finished
        net_won = net_won | (new_done & (timesteps.info.winner == 0))
        net_lost = net_lost | (new_done & (timesteps.info.winner == 1))
        drew = drew | (new_done & timesteps.truncated & ~timesteps.terminated)
        finished = finished | dones
        obs_st = reset_done_envs(obs_st, dones)

        return (new_states, rng, finished, net_won, net_lost, drew, obs_st), None

    z = jnp.zeros(n_maps, jnp.bool_)
    (_, _, fwd_fin, fwd_won, fwd_lost, fwd_drew, _), _ = jax.lax.scan(
        scan_fwd, (states_fwd, key_fwd, z, z, z, z, obs_state), None, length=truncation)

    # ---- Reverse: random=p0, network=p1 ----
    states_rev = jax.vmap(env.init_state)(init_keys_arr)

    def scan_rev(carry, _):
        states, rng, finished, net_won, net_lost, drew, obs_st = carry
        obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(states)
        obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(states)

        obs_arr = jax.vmap(obs_to_array)(obs_p1)
        masks = jax.vmap(lambda o: compute_valid_move_mask(o.armies, o.owned_cells, o.mountains))(obs_p1)
        obs_aug, obs_st = jax.vmap(augment_fn)(obs_arr, obs_st)
        temporal = jnp.stack([obs_st.opponent_army_history, obs_st.opponent_land_history], axis=1)
        a1 = jax.vmap(greedy_fn, in_axes=(None, 0, 0, 0))(network, obs_aug, masks, temporal)

        rng, *ks = jrandom.split(rng, n_maps + 1)
        a0 = jax.vmap(random_action)(jnp.stack(ks), obs_p0)

        actions = jnp.stack([a0, a1], axis=1)
        timesteps, new_states = jax.vmap(step_fn)(states, actions)

        dones = timesteps.terminated | timesteps.truncated
        new_done = dones & ~finished
        net_won = net_won | (new_done & (timesteps.info.winner == 1))
        net_lost = net_lost | (new_done & (timesteps.info.winner == 0))
        drew = drew | (new_done & timesteps.truncated & ~timesteps.terminated)
        finished = finished | dones
        obs_st = reset_done_envs(obs_st, dones)

        return (new_states, rng, finished, net_won, net_lost, drew, obs_st), None

    z = jnp.zeros(n_maps, jnp.bool_)
    (_, _, rev_fin, rev_won, rev_lost, rev_drew, _), _ = jax.lax.scan(
        scan_rev, (states_rev, key_rev, z, z, z, z, obs_state), None, length=truncation)

    # ---- Aggregate ----
    total_wins = jnp.sum(fwd_won) + jnp.sum(rev_won)
    total_losses = jnp.sum(fwd_lost) + jnp.sum(rev_lost)
    total_draws = jnp.sum(fwd_drew) + jnp.sum(rev_drew)
    total_finished = jnp.sum(fwd_fin) + jnp.sum(rev_fin)

    # Paired map stats (maps where both games had decisive outcomes)
    both_decisive = (fwd_won | fwd_lost) & (rev_won | rev_lost)
    won_both = jnp.sum(both_decisive & fwd_won & rev_won)
    lost_both = jnp.sum(both_decisive & fwd_lost & rev_lost)
    split = jnp.sum(both_decisive & ((fwd_won & rev_lost) | (fwd_lost & rev_won)))

    return total_wins, total_losses, total_draws, total_finished, won_both, lost_both, split, key

def greedy_fn_qcnn(network, obs_aug, mask, temporal):
    del temporal
    q = network(obs_aug)
    idx = jnp.argmax(masked_q(q, mask, network.pad_to))
    return decode_action(idx, network.pad_to)