"""train/train_qlearning.py -- Q-learning / SARSA with staged opponents.

Stages (default): random -> expander -> mix (25% random, 25% expander, 50% self-play).
The trainer evaluates the greedy network against BOTH random and expander every
`eval_every` iterations, and advances to the next stage when the win rate against the
current stage's opponent stays above its threshold for `advance_patience` evals in a row.

Use opponent_stages=("self",) for pure self-play, or ("random",) to stay on random.

Run:  python -m generals.train.train_qlearning
"""

import time
from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jrandom
import equinox as eqx
import optax

from generals.core.env import GeneralsEnv
from generals.core.game import get_observation
from generals.core.action import compute_valid_move_mask
from generals.agents import ExpanderAgent                        # adjust if needed
from generals.networks.common import (
    init_obs_state, augment_obs, reset_obs_state, reset_done_envs,
    obs_to_array, decode_action, random_action,
)
from generals.networks.my_agent import QCNN, masked_q
from generals.train.rollout_selfplay import collect_rollout, learner_sample_mask
from generals.train.update import q_update, epsilon_schedule


# ---------------------------------------------------------------- config

@dataclass
class Config:
    seed: int = 0
    method: str = "sarsa"        # "qlearning" or "sarsa"

    pad_to: int = 4                  # >= board size; must match env_kwargs
    history_size: int = 7            # in_channels = 24 + 2 * history_size = 38

    num_iters: int = 1500
    num_envs: int = 64
    num_steps: int = 100
    minibatch_size: int = 256
    num_epochs: int = 1
    lr: float = 1e-4
    grad_clip: float = 1.0
    gamma: float = 0.99
    gae_lambda: float = 0        # 0 = one-step TD; >0 = TD(lambda)

    # exploration: epsilon restarts at stage_eps_start whenever the stage changes
    eps_start: float = 1.0
    stage_eps_start: float = 0.3
    eps_end: float = 0.05
    eps_decay_iters: int = 300

    # opponent curriculum
    opponent_stages: tuple = ("random", "expander", "mix")
    advance_threshold: dict = field(default_factory=lambda: {"random": 0.85, "expander": 0.55})
    advance_patience: int = 2

    eval_every: int = 20
    eval_games: int = 50             # per seat, per opponent
    save_every: int = 100
    ckpt_path: str = "qcnn.eqx"

    # PLACEHOLDERS: match to your GeneralsEnv. Short games finish often -> reward signal.
    env_kwargs: dict = field(default_factory=lambda: dict(
        min_grid_size=4, max_grid_size=4, pad_to=4,
        min_generals_distance=3, max_generals_distance=4,
        truncation=100,
        castle_val_range=(10, 50), num_cities_range=(0, 2),
    ))


# ---------------------------------------------------------------- opponents
# Module-level functions so they are hashable static arguments for jit.

def random_opponent(obs, key):
    return random_action(key, obs)


_EXPANDER = ExpanderAgent()


def expander_opponent(obs, key):
    return _EXPANDER.act(obs, key)


def make_plan(stage):
    if stage == "self":
        return ()
    if stage == "random":
        return ((random_opponent, 1.0),)
    if stage == "expander":
        return ((expander_opponent, 1.0),)
    if stage == "mix":
        return ((random_opponent, 0.25), (expander_opponent, 0.25))   # rest: self-play
    raise ValueError(f"Unknown stage '{stage}'")


# ---------------------------------------------------------------- helpers

def win_lose_reward(prior_obs, action, next_obs, winners, truncated=False, gamma=1.0):
    """+1 if this player won, -1 if lost, 0 otherwise (rollout flips winners for p1)."""
    return jnp.where(winners == 0, 1.0, jnp.where(winners == 1, -1.0, 0.0))

def shaped_reward(prior_obs, action, next_obs, winners, truncated=False, gamma=1.0):
    terminal = jnp.where(winners == 0, 1.0, jnp.where(winners == 1, -1.0, 0.0))
    phi = lambda o: (o.owned_land_count - o.opponent_land_count) / 16.0   # 16 = board cells
    return terminal + 0.5 * (gamma * phi(next_obs) - phi(prior_obs))


@jax.jit
def compute_gae(rewards, values, next_values, terminated, truncated, gamma, gae_lambda):
    """Fed with Q-values, `adv + vals` is the lambda-return target."""
    _, N = rewards.shape

    def scan_fn(last_adv, inputs):
        reward, value, next_value, term, trunc = inputs
        done = (term | trunc).astype(jnp.float32)
        bootstrap = jnp.where(term, 0.0, next_value)
        delta = reward + gamma * bootstrap - value
        adv = delta + gamma * gae_lambda * (1.0 - done) * last_adv
        carry = jnp.where(trunc, 0.0, adv)
        return carry, adv

    inputs = (rewards[::-1], values[::-1], next_values[::-1], terminated[::-1], truncated[::-1])
    _, advs_rev = jax.lax.scan(scan_fn, jnp.zeros(N), inputs)
    return advs_rev[::-1]


def tile_obs_state(single, n):
    return jax.tree.map(lambda x: jnp.tile(x, (n, *([1] * x.ndim))), single)


def greedy_action(network, aug, mask):
    q = network(aug)
    idx = jnp.argmax(masked_q(q, mask, network.pad_to))
    return decode_action(idx, network.pad_to)


# ---------------------------------------------------------------- evaluation

@eqx.filter_jit
def _play_vs_opponent(network, env, pool, key, n_games, net_slot, opp_fn):
    """Greedy network in seat `net_slot` vs a fixed opponent. Returns (wins, losses)."""
    pad_to = network.pad_to
    opp_slot = 1 - net_slot
    k_init, key = jrandom.split(key)
    states = jax.vmap(env.init_state)(jrandom.split(k_init, n_games))
    osp = tile_obs_state(init_obs_state(pad_to, pad_to), n_games)
    z = jnp.zeros(n_games, jnp.bool_)

    def body(carry, _):
        states, osp, key, finished, won, lost = carry
        obs_net = jax.vmap(lambda s: get_observation(s, net_slot))(states)
        obs_opp = jax.vmap(lambda s: get_observation(s, opp_slot))(states)

        arr = jax.vmap(obs_to_array)(obs_net)
        masks = jax.vmap(lambda o: compute_valid_move_mask(
            o.armies, o.owned_cells, o.mountains))(obs_net)
        aug, osp = jax.vmap(augment_obs)(arr, osp)
        a_net = jax.vmap(lambda o, m: greedy_action(network, o, m))(aug, masks)

        key, sub = jrandom.split(key)
        a_opp = jax.vmap(opp_fn)(obs_opp, jrandom.split(sub, n_games))
        pair = [a_net, a_opp] if net_slot == 0 else [a_opp, a_net]
        actions = jnp.stack(pair, axis=1)

        timesteps, states = jax.vmap(lambda s, a: env.step(s, a, pool))(states, actions)
        dones = timesteps.terminated | timesteps.truncated
        new_done = dones & ~finished
        winner = timesteps.info.winner
        won = won | (new_done & timesteps.terminated & (winner == net_slot))
        lost = lost | (new_done & timesteps.terminated & (winner == opp_slot))
        finished = finished | dones
        osp = reset_done_envs(osp, dones)
        return (states, osp, key, finished, won, lost), None

    (_, _, _, _, won, lost), _ = jax.lax.scan(
        body, (states, osp, key, z, z, z), None, length=env.truncation)
    return won.sum(), lost.sum()


def evaluate(network, env, pool, key, n_games, opp_fn):
    """Win rate against `opp_fn`, playing both seats. Returns (win_rate, W, L, D)."""
    k0, k1 = jrandom.split(key)
    w0, l0 = _play_vs_opponent(network, env, pool, k0, n_games, 0, opp_fn)
    w1, l1 = _play_vs_opponent(network, env, pool, k1, n_games, 1, opp_fn)
    wins, losses, total = int(w0 + w1), int(l0 + l1), 2 * n_games
    return wins / total, wins, losses, total - wins - losses


# ---------------------------------------------------------------- training

def train(cfg: Config):
    key = jrandom.PRNGKey(cfg.seed)
    key, k_env, k_net, k_init = jrandom.split(key, 4)

    env = GeneralsEnv(**cfg.env_kwargs)
    pool, _ = env.reset(k_env)
    states = jax.vmap(env.init_state)(jrandom.split(k_init, cfg.num_envs))

    network = QCNN(k_net, in_channels=24 + 2 * cfg.history_size, pad_to=cfg.pad_to)
    bad = [x for x in jax.tree.leaves(network) if not eqx.is_array(x)]
    assert not bad, "QCNN has non-array leaves; apply activations inside __call__."

    optimizer = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adam(cfg.lr))
    opt_state = optimizer.init(eqx.filter(network, eqx.is_array))

    @eqx.filter_jit
    def update_step(network, opt_state, batch, key, sample_idx):
        return q_update(network, opt_state, batch, optimizer, key,
                        cfg.minibatch_size, sample_idx)

    single = init_obs_state(cfg.pad_to, cfg.pad_to)
    osp0 = tile_obs_state(single, cfg.num_envs)
    osp1 = tile_obs_state(single, cfg.num_envs)

    def setup_stage(name):
        """Opponent plan, learner-sample mask, and the indices of trainable samples."""
        plan = make_plan(name)
        lm = learner_sample_mask(cfg.num_envs, plan)              # (2N,)
        flat = np.tile(lm, cfg.num_steps)                         # flat index = t * 2N + j
        idx = np.flatnonzero(flat)
        n_use = (len(idx) // cfg.minibatch_size) * cfg.minibatch_size
        assert n_use > 0, "not enough learner samples per iteration for one minibatch"
        return plan, jnp.asarray(lm), jnp.asarray(idx[:n_use])

    stages = cfg.opponent_stages
    stage_idx, stage_start, streak = 0, 0, 0
    plan, learner_mask, sample_idx = setup_stage(stages[0])
    print(f"Training {cfg.method}, stage '{stages[0]}', {len(sample_idx)} samples/iter")
    start = time.time()

    for it in range(cfg.num_iters):
        t0 = time.time()
        stage = stages[stage_idx]
        eps_begin = cfg.eps_start if stage_idx == 0 else cfg.stage_eps_start
        eps = epsilon_schedule(it - stage_start, eps_begin, cfg.eps_end, cfg.eps_decay_iters)

        # 1. play
        states, data, key, osp0, osp1 = collect_rollout(
            states, env, network, key, cfg.num_steps, osp0, osp1,
            cfg.pad_to, shaped_reward, augment_obs, reset_obs_state,
            jnp.float32(cfg.gamma), jnp.float32(eps),
            pool=pool, method=cfg.method, opp_plan=plan)
        (obs, _masks, _temporal, actions, _max_q, vals, next_vals,
         rews, terminated, truncated, winners, _owned) = data

        # 2. targets (do not normalize); skip timeouts and non-learner samples
        advs = compute_gae(rews, vals, next_vals, terminated, truncated,
                           cfg.gamma, cfg.gae_lambda)
        targets = jnp.clip(advs + vals, -1.0, 1.0)
        train_mask = (1.0 - truncated.astype(jnp.float32)) * learner_mask[None, :]
        batch = (obs.astype(jnp.float32), actions, targets, train_mask)

        # 3. update
        for _ in range(cfg.num_epochs):
            key, uk = jrandom.split(key)
            network, opt_state, stats = update_step(network, opt_state, batch, uk, sample_idx)

        # logging (player-0 seat only: it is always the learner)
        n = cfg.num_envs
        fin0 = int((terminated[:, :n] | truncated[:, :n]).sum())
        win0 = int((terminated[:, :n] & (winners[:, :n] == 0)).sum())
        pass_frac = float(actions[:, :n, 0].mean())
        line = (f"[{stage}] iter {it + 1:5d} | eps {eps:.2f} | p0 games {fin0:4d} wins {win0:4d} "
                f"| td_abs {float(stats['td_abs']):.3f} q_mean {float(stats['q_mean']):+.3f} "
                f"| pass {pass_frac:.2f} | {time.time() - t0:.1f}s")

        # 4. evaluate against both fixed opponents; maybe advance the stage
        if (it + 1) % cfg.eval_every == 0:
            key, e1, e2 = jrandom.split(key, 3)
            wr_r, w_r, l_r, d_r = evaluate(network, env, pool, e1, cfg.eval_games, random_opponent)
            wr_e, w_e, l_e, d_e = evaluate(network, env, pool, e2, cfg.eval_games, expander_opponent)
            line += (f"\n    EVAL vs random {wr_r:.0%} ({w_r}W/{l_r}L/{d_r}D) "
                     f"| vs expander {wr_e:.0%} ({w_e}W/{l_e}L/{d_e}D)")

            current = {"random": wr_r, "expander": wr_e}.get(stage)
            thr = cfg.advance_threshold.get(stage)
            if current is not None and thr is not None and stage_idx < len(stages) - 1:
                streak = streak + 1 if current >= thr else 0
                if streak >= cfg.advance_patience:
                    eqx.tree_serialise_leaves(cfg.ckpt_path.replace(".eqx", f"_{stage}.eqx"), network)
                    stage_idx, stage_start, streak = stage_idx + 1, it + 1, 0
                    plan, learner_mask, sample_idx = setup_stage(stages[stage_idx])
                    line += f"\n    >>> advancing to stage '{stages[stage_idx]}'"
        print(line)

        if (it + 1) % cfg.save_every == 0:
            eqx.tree_serialise_leaves(cfg.ckpt_path, network)

    eqx.tree_serialise_leaves(cfg.ckpt_path, network)
    print(f"Done in {time.time() - start:.0f}s. Saved {cfg.ckpt_path}")
    return network


if __name__ == "__main__":
    train(Config(num_iters=300,eps_decay_iters=100,gamma=0.97))