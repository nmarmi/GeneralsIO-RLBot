"""Rollout collection for Q-learning / SARSA with pluggable opponents.

Player 0 is always the learning network. Player 1 is, per environment, either the
same network (self-play) or a fixed opponent function. Which envs get which
opponent is set by the static `opp_plan`:

    opp_plan = ()                                   all envs self-play
    opp_plan = ((random_fn, 1.0),)                  all envs vs random
    opp_plan = ((random_fn, .25), (expander_fn, .25))
                                                    25% random, 25% expander, 50% self-play

An opponent function has the signature fn(observation, key) -> action (5,) int32.

Samples whose action was NOT chosen by the network (player 1 in envs with a fixed
opponent) must not be trained on. `learner_sample_mask` gives the (2N,) mask for that.
"""

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jrandom

from generals.core.game import get_observation
from generals.core.action import compute_valid_move_mask
from generals.networks.common import obs_to_array, reset_done_envs, decode_action
from generals.networks.my_agent import masked_q, select_action


def q_act(network, obs, mask, key, eps):
    """One board -> (action array, Q of taken action, masked max Q)."""
    p = network.pad_to
    q = network(obs)                                   # Q-value for every (action type, cell)
    idx = select_action(q, mask, p, key, eps=eps)      # epsilon-greedy over legal moves
    max_q = jnp.max(masked_q(q, mask, p))
    return decode_action(idx, p), q[idx], max_q


def learner_sample_mask(n, opp_plan):
    """(2n,) float mask: 1.0 where the stored action was chosen by the network.

    Layout matches the rollout's env dimension: [player 0 envs, player 1 envs].
    """
    p1 = np.ones(n, dtype=np.float32)
    start = 0
    for _, frac in opp_plan:
        cnt = int(round(n * frac))
        p1[start:start + cnt] = 0.0
        start += cnt
    assert start <= n, "opponent fractions in opp_plan must sum to at most 1"
    return np.concatenate([np.ones(n, dtype=np.float32), p1])


@jax.jit(static_argnames=["env", "num_steps", "grid_size", "reward_fn", "augment_fn",
                          "reset_fn", "method", "opp_plan"])
def collect_rollout(states, env, network, key, num_steps, obs_state_p0, obs_state_p1,
                    grid_size, reward_fn, augment_fn, reset_fn, gamma, eps,
                    pool=None, method="qlearning", opp_plan=()):
    """Collect a rollout. Env dimension of the returned data is 2*N (both seats)."""
    n = states.armies.shape[0]
    step_fn = (lambda s, a: env.step(s, a, pool)) if pool is not None else env.step
    cat = lambda a, b: jax.tree.map(lambda x, y: jnp.concatenate([x, y]), a, b)

    osp_init = cat(obs_state_p0, obs_state_p1)

    def scan_body(carry, _):
        states, key, osp, _, _ = carry

        obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(states)
        obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(states)

        obs_both = cat(obs_p0, obs_p1)
        obs_arr = jax.vmap(obs_to_array)(obs_both)
        masks = jax.vmap(lambda o: compute_valid_move_mask(o.armies, o.owned_cells, o.mountains))(obs_both)
        obs_aug, new_osp = jax.vmap(augment_fn)(obs_arr, osp)

        keys = jrandom.split(key, 3 * n + 1)
        key = keys[0]
        net_keys = keys[1:2 * n + 1]
        opp_keys = keys[2 * n + 1:]

        actions, vals, max_q = jax.vmap(
            lambda o, m, k: q_act(network, o, m, k, eps)
        )(obs_aug, masks, net_keys)

        a0, a1 = actions[:n], actions[n:]

        # Replace player 1's action with the fixed opponent's in the assigned envs.
        start = 0
        for fn, frac in opp_plan:
            cnt = int(round(n * frac))
            if cnt > 0:
                sl = slice(start, start + cnt)
                obs_sl = jax.tree.map(lambda x: x[sl], obs_p1)
                a1 = a1.at[sl].set(jax.vmap(fn)(obs_sl, opp_keys[sl]))
            start += cnt
        actions = jnp.concatenate([a0, a1])        # store the actions actually played

        env_actions = jnp.stack([a0, a1], axis=1)
        timesteps, new_states = jax.vmap(step_fn)(states, env_actions)

        terminated = timesteps.terminated
        truncated = timesteps.truncated
        dones = terminated | truncated
        winners = timesteps.info.winner

        next_obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(timesteps.last_state)
        next_obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(timesteps.last_state)
        rewards_p0 = reward_fn(obs_p0, a0, next_obs_p0, winners, truncated=truncated, gamma=gamma)
        winners_p1 = jnp.where(winners >= 0, 1 - winners, winners)
        rewards_p1 = reward_fn(obs_p1, a1, next_obs_p1, winners_p1, truncated=truncated, gamma=gamma)

        dones_both = jnp.concatenate([dones, dones])
        osp = reset_done_envs(new_osp, dones_both)

        owned_cities_p0 = (obs_p0.cities * obs_p0.owned_cells).sum()

        data = (
            obs_aug,                                                  # (2N, C, H, W)
            masks,                                                    # (2N, H, W, 4)
            jnp.zeros((2 * n,)),                                      # temporal placeholder (unused by the CNN)
            actions,                                                  # (2N, 5)
            max_q,                                                    # (2N,)
            vals,                                                     # (2N,)
            jnp.concatenate([rewards_p0, rewards_p1]),                # (2N,)
            jnp.concatenate([terminated, terminated]),                # (2N,)
            jnp.concatenate([truncated, truncated]),                  # (2N,)
            jnp.concatenate([winners, winners_p1]),                   # (2N,)
            owned_cities_p0,                                          # scalar
        )

        return (new_states, key, osp, timesteps.last_state, new_osp), data

    (final_states, final_key, final_osp,
     last_pre_reset, last_osp), rollout_data = jax.lax.scan(
        scan_body,
        (states, key, osp_init, states, osp_init),
        None, length=num_steps
    )

    obs, masks, temporal, actions, max_q, vals, rews, terminated, truncated, winners, owned_cities = rollout_data

    # Bootstrap quantities for the state after the final step
    boot_obs_p0 = jax.vmap(lambda s: get_observation(s, 0))(last_pre_reset)
    boot_obs_p1 = jax.vmap(lambda s: get_observation(s, 1))(last_pre_reset)
    boot_obs = cat(boot_obs_p0, boot_obs_p1)
    boot_arr = jax.vmap(obs_to_array)(boot_obs)
    boot_masks = jax.vmap(lambda o: compute_valid_move_mask(o.armies, o.owned_cells, o.mountains))(boot_obs)
    boot_aug, _ = jax.vmap(augment_fn)(boot_arr, last_osp)

    boot_keys = jrandom.split(final_key, 2 * n)
    _, final_q, final_max_q = jax.vmap(
        lambda o, m, k: q_act(network, o, m, k, eps)
    )(boot_aug, boot_masks, boot_keys)

    if method == "sarsa":
        next_vals = jnp.concatenate([vals[1:], final_q[None]], axis=0)
    elif method == "qlearning":
        next_vals = jnp.concatenate([max_q[1:], final_max_q[None]], axis=0)
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'qlearning' or 'sarsa'.")

    rollout_data = (obs, masks, temporal, actions, max_q, vals, next_vals, rews,
                    terminated, truncated, winners, owned_cities)
    final_osp0 = jax.tree.map(lambda x: x[:n], final_osp)
    final_osp1 = jax.tree.map(lambda x: x[n:], final_osp)
    return final_states, rollout_data, final_key, final_osp0, final_osp1