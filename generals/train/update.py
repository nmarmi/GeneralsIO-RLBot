"""Q-learning / SARSA(lambda) update, a drop-in replacement for ppo_update in train/ppo.py.

Same structure as ppo_update: flatten (time, env) -> shuffle sample indices ->
lax.scan over minibatches -> pmean grads across devices -> optimizer step.

What changed:
  - the loss is a regression of Q(s, a_taken) toward a precomputed target
    (the lambda-return, i.e. `advs + vals` from compute_gae fed with Q-values)
  - no clipping, no entropy / magnet term, no value head
  - the batch no longer needs masks or temporal data (the loss only looks at the
    action that was actually taken, which was legal by construction)
"""

import jax
import jax.numpy as jnp
import jax.random as jrandom
import equinox as eqx

from generals.networks.common import encode_action  # adjust path to your layout


def huber(err, delta=1.0):
    a = jnp.abs(err)
    return jnp.where(a <= delta, 0.5 * err**2, delta * (a - 0.5 * delta))


def q_update(network, opt_state, batch, optimizer, key, minibatch_size, sample_idx,
             axis_name=None):
    """One epoch over the batch.

    axis_name: pass "devices" when called inside jax.pmap(..., axis_name="devices");
               leave as None for single-device use (no cross-device averaging).

    batch = (obs, actions, targets, train_mask), each shaped (num_steps, N, ...)
      obs:        augmented observations, (num_steps, N, C, p, p)
      actions:    5-element action arrays, (num_steps, N, 5)
      targets:    lambda-returns (do NOT normalize these), (num_steps, N)
      train_mask: 1.0 for usable steps, 0.0 for truncated steps, (num_steps, N)
    """
    obs, actions, targets, train_mask = batch
    total = obs.shape[0] * obs.shape[1]

    obs_f = obs.reshape(total, *obs.shape[2:])
    actions_f = actions.reshape(total, -1)
    targets_f = targets.reshape(-1)
    mask_f = train_mask.reshape(-1)

    n_samples = sample_idx.shape[0]
    num_batches = n_samples // minibatch_size
    perm = jrandom.permutation(key, n_samples)
    shuffled = sample_idx[perm][: num_batches * minibatch_size]
    idx_mb = shuffled.reshape(num_batches, minibatch_size)

    def scan_body(carry, mb_idx):
        network, opt_state = carry
        mb_obs = obs_f[mb_idx]
        mb_act = actions_f[mb_idx]
        mb_tgt = targets_f[mb_idx]
        mb_mask = mask_f[mb_idx]

        def loss_fn(net):
            def single(o, a, tgt):
                q = net(o)                                   # (9*p*p,) raw Q-values
                q_sa = q[encode_action(a, net.pad_to)]       # Q of the action taken
                return huber(q_sa - tgt), q_sa

            losses, q_sa = jax.vmap(single)(mb_obs, mb_act, mb_tgt)
            denom = jnp.maximum(mb_mask.sum(), 1.0)
            loss = (losses * mb_mask).sum() / denom
            stats = {
                "total_loss": loss,
                "q_mean": (q_sa * mb_mask).sum() / denom,
                "target_mean": (mb_tgt * mb_mask).sum() / denom,
                "td_abs": (jnp.abs(q_sa - mb_tgt) * mb_mask).sum() / denom,
            }
            return loss, stats

        (loss, stats), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(network)
        if axis_name is not None:
            grads = jax.lax.pmean(grads, axis_name=axis_name)

        leaves = jax.tree.leaves(eqx.filter(grads, eqx.is_array))
        stats["grad_norm"] = jnp.sqrt(sum(jnp.sum(g**2) for g in leaves))

        updates, opt_state = optimizer.update(grads, opt_state, network)
        network = eqx.apply_updates(network, updates)
        return (network, opt_state), stats

    (network, opt_state), stacked = jax.lax.scan(scan_body, (network, opt_state), idx_mb)
    result = {k: jnp.mean(v) for k, v in stacked.items()}
    return network, opt_state, result


def epsilon_schedule(it, eps_start=1.0, eps_end=0.05, decay_iters=2000):
    """Linear epsilon decay by training iteration."""
    t = min(it / max(decay_iters, 1), 1.0)
    return eps_start + t * (eps_end - eps_start)