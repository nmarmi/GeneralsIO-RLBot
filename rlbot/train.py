"""PPO for generals.io. The learner sits in seat 0; seat 1 is a scripted bot, a frozen trained run, or
(opponent=self) a snapshot from the self-play pool, optionally with a share of envs playing a scripted bot.

    python -m rlbot.train --preset stage0 opponent=random iterations=200 name=s0_random
    python -m rlbot.train --preset stage0 opponent=expander lr=1e-4
    python -m rlbot.train --preset stage1 --init runs/s0_random opponent=self latest_prob=0.5 scripted_frac=0.25

Settings are the fields of `rlbot.config.Config`. Each iteration collects num_envs x rollout
steps inside one jitted lax.scan, then runs `epochs` passes of `minibatches` PPO updates.
Writes runs/<name>/{config.json, meta.json, log.csv, eval.jsonl, model.eqx, model_<iter>.eqx} and
sample games runs/<name>/replays/it<iter>_<opponent>_g<k>.npz + index.jsonl every `replay_every`
iterations (view one with `python -m rlbot.replay FILE`).

Reward (seat 0): +1 win / -1 loss at the end, plus potential-based shaping
  shaping * (gamma * phi(s') - phi(s)),  phi = mean of relative land and army leads in [-1, 1],
with phi = 0 at a terminal state. Truncation is bootstrapped (with V(s_t)), not a draw.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from rlbot import config, env
from rlbot.agents import load_net, make_agent
from rlbot.arena import wilson
from rlbot.net import Net, decode, features, legal_mask, masked, sample
from rlbot.replay import save_replay


# ----- pieces -----

def potential(states) -> jnp.ndarray:
    """Seat 0's lead in land and army, each as (a - b) / (a + b), averaged. Shape (n,)."""
    own = states.ownership.astype(jnp.float32)                       # (n, 2, H, W)
    land = own.sum((-2, -1))
    army = (own * states.armies[:, None]).sum((-2, -1))
    rel = lambda x: (x[:, 0] - x[:, 1]) / jnp.maximum(x[:, 0] + x[:, 1], 1.0)
    return 0.5 * rel(land) + 0.5 * rel(army)


def scripted_act(name):
    """A fixed opponent: a scripted bot name or a trained run (dir / .eqx), ignoring params."""
    agent = make_agent(name)
    return lambda params, obs, key: agent.act(obs, key)


def n_scripted(cfg) -> int:
    """Envs [0, k) play cfg.mix_opponent in seat 1; the rest play the opponent snapshot."""
    return round(cfg.scripted_frac * cfg.num_envs) if cfg.opponent == "self" else 0


def net_act(truncation):
    return lambda net, obs, key: sample(net, obs, key, truncation)[0]


def policy(net, x, mask):
    logits, v = jax.vmap(net)(x)
    return jax.nn.log_softmax(masked(logits, mask)), v


# ----- one iteration: rollout + GAE + PPO update, all jitted -----

def rollout(cfg, genv, opp_act, mix_act, net, opp_net, pool, states, obs, key):
    n, T = cfg.num_envs, cfg.truncation
    h, w = obs.armies.shape[-2:]
    k = n_scripted(cfg)

    def opponent(o1, keys):
        part = lambda f, p, sl: jax.vmap(f, (None, 0, 0))(p, jax.tree.map(lambda x: x[sl], o1), keys[sl])
        if k == 0:
            return part(opp_act, opp_net, slice(None))
        if k == n:
            return part(mix_act, None, slice(None))
        return jnp.concatenate([part(mix_act, None, slice(0, k)), part(opp_act, opp_net, slice(k, n))])

    def body(carry, _):
        states, obs, key = carry
        key, k0, k1 = jr.split(key, 3)
        o0 = env.seat(obs, 0)
        x = jax.vmap(features, (0, None))(o0, T)
        mask = jax.vmap(legal_mask)(o0)
        logp_all, v = policy(net, x, mask)
        idx = jr.categorical(k0, logp_all)
        logp = jnp.take_along_axis(logp_all, idx[:, None], 1)[:, 0]
        a0 = jax.vmap(decode, (0, None, None))(idx, h, w)
        a1 = opponent(env.seat(obs, 1), jr.split(k1, n))
        ts, next_states = env.step(genv, pool, states, jnp.stack([a0, a1], 1))

        term, trunc = ts.terminated, ts.truncated
        r = (ts.reward[:, 0]
             + cfg.shaping * (cfg.gamma * potential(ts.last_state) * ~term - potential(states))
             + trunc * cfg.gamma * v)
        done = term | trunc
        out = dict(x=x, mask=mask, idx=idx, logp=logp, v=v, r=r, done=done,
                   win=term & (ts.info.winner == 0), loss=term & (ts.info.winner == 1),
                   length=jnp.where(done, ts.last_state.time, 0))
        return (next_states, ts.observation, key), out

    (states, obs, key), data = jax.lax.scan(body, (states, obs, key), None, length=cfg.rollout)
    last_v = policy(net, jax.vmap(features, (0, None))(env.seat(obs, 0), T), jax.vmap(legal_mask)(env.seat(obs, 0)))[1]
    return states, obs, data, last_v


def gae(cfg, r, v, done, last_v):
    def body(carry, t):
        adv_next, v_next = carry
        r, v, d = t
        nd = 1.0 - d
        adv = r + cfg.gamma * v_next * nd - v + cfg.gamma * cfg.lam * nd * adv_next
        return (adv, v), adv

    _, adv = jax.lax.scan(body, (jnp.zeros_like(last_v), last_v), (r, v, done.astype(jnp.float32)), reverse=True)
    return adv, adv + v


def ppo_loss(net, cfg, b):
    logp_all, v = policy(net, b["x"], b["mask"])
    logp = jnp.take_along_axis(logp_all, b["idx"][:, None], 1)[:, 0]
    ratio = jnp.exp(logp - b["logp"])
    adv = (b["adv"] - b["adv"].mean()) / (b["adv"].std() + 1e-8)
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
    vl = 0.5 * ((v - b["ret"]) ** 2).mean()
    ent = -(jnp.exp(logp_all) * logp_all).sum(-1).mean()
    stats = dict(pg=pg, vl=vl, ent=ent, kl=((ratio - 1) - jnp.log(ratio)).mean(),
                 clipfrac=(jnp.abs(ratio - 1) > cfg.clip).mean())
    return pg + cfg.vf_coef * vl - cfg.ent_coef * ent, stats


@eqx.filter_jit
def collect(cfg, genv, opp_act, mix_act, net, opp_net, pool, states, obs, key):
    """Rollout + GAE → (states, obs, flat batch, rollout stats)."""
    states, obs, data, last_v = rollout(cfg, genv, opp_act, mix_act, net, opp_net, pool, states, obs, key)
    adv, ret = gae(cfg, data["r"], data["v"], data["done"], last_v)
    batch = {k: data[k] for k in ("x", "mask", "idx", "logp")} | dict(adv=adv, ret=ret)
    batch = jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:]), batch)
    games = data["done"].sum()
    per_game = lambda x: x.sum() / jnp.maximum(games, 1)
    info = dict(games=games, win=per_game(data["win"]), loss=per_game(data["loss"]),
                length=per_game(data["length"]), reward=data["r"].mean(), value=data["v"].mean())
    k = n_scripted(cfg)
    if 0 < k < cfg.num_envs:   # the same stats split by opponent: scripted envs [0, k), snapshot envs [k, n)
        for tag, sl in (("bot", slice(0, k)), ("snap", slice(k, None))):
            g = jnp.maximum(data["done"][:, sl].sum(), 1)
            info |= {f"win_{tag}": data["win"][:, sl].sum() / g, f"loss_{tag}": data["loss"][:, sl].sum() / g}
    return states, obs, batch, info


@eqx.filter_jit
def update(cfg, optim, net, opt_state, batch, idx):
    """One PPO gradient step on batch[idx]."""
    b = jax.tree.map(lambda a: a[idx], batch)
    grads, stats = eqx.filter_grad(lambda n: ppo_loss(n, cfg, b), has_aux=True)(net)
    updates, opt_state = optim.update(grads, opt_state, eqx.filter(net, eqx.is_array))
    return eqx.apply_updates(net, updates), opt_state, stats


def iteration(cfg, genv, opp_act, mix_act, optim, net, opt_state, opp_net, pool, states, obs, key):
    # The epoch/minibatch loop runs in Python: nested lax.scans around the conv gradient
    # ran ~15x slower on CPU XLA than these separately jitted steps.
    key, k_roll, k_perm = jr.split(key, 3)
    states, obs, batch, info = collect(cfg, genv, opp_act, mix_act, net, opp_net, pool, states, obs, k_roll)
    size = batch["idx"].shape[0]
    mb = size // cfg.minibatches
    stats = []
    for k in jr.split(k_perm, cfg.epochs):
        perm = jr.permutation(k, size)
        for i in range(cfg.minibatches):
            net, opt_state, st = update(cfg, optim, net, opt_state, batch, perm[i * mb:(i + 1) * mb])
            stats.append(st)
    info |= jax.tree.map(lambda *x: jnp.mean(jnp.stack(x)), *stats)
    return net, opt_state, states, obs, key, info


# ----- driver -----

def evaluate(cfg, net, genv, pool, act, opp_acts, key) -> dict:
    out = {}
    for name, opp in opp_acts.items():
        key, k = jr.split(key)
        winner, length = env.play(cfg, genv, pool, k, act, opp, cfg.eval_games, net)
        wins, losses = int((winner == 0).sum()), int((winner == 1).sum())
        n = cfg.eval_games
        lo, hi = wilson(wins + 0.5 * (n - wins - losses), n)
        out[name] = dict(W=wins, D=n - wins - losses, L=losses, score=(wins + 0.5 * (n - wins - losses)) / n,
                         ci=(round(lo, 3), round(hi, 3)), length=float(length.mean()))
    return out


def replay_acts(cfg) -> dict:
    """Seat functions for recorded games, built once so `env.record` compiles once per opponent.
    params = (learner net, opponent net); "self" plays the snapshot (or the net itself if the
    run isn't self-play)."""
    me = net_act(cfg.truncation)

    def seats(o):
        opp = scripted_act(o) if o != "self" else None
        return (lambda p, obs, k: me(p[0], obs, k),
                (lambda p, obs, k: me(p[1], obs, k)) if o == "self" else (lambda p, obs, k: opp(None, obs, k)))

    acts = {o: seats(o) for o in cfg.replay_opponents or cfg.eval_opponents}
    return acts


def save_replays(cfg, run: Path, it: int, net, opp_net, genv, pool, acts) -> None:
    """Play cfg.replay_games per opponent on the first held-out boards (the same boards and
    sampling key every time, so iterations are comparable) and save them under run/replays/."""
    out = run / "replays"
    for o, (a0, a1) in acts.items():
        states, actions, ends = env.record(cfg, genv, pool, jr.PRNGKey(cfg.seed + 1), a0, a1,
                                           cfg.replay_games, (net, opp_net))
        for g in range(cfg.replay_games):
            st, ac = env.trim(states, actions, ends, g)
            winner = int(st.winner[-1])                  # -1 = truncated (draw)
            result = {0: "win", 1: "loss"}.get(winner, "draw")
            f = save_replay(out / f"it{it:05d}_{o}_g{g}.npz", st, ac, names=[f"{run.name}@{it}", o],
                            human_seat=0, agent=str(run), seed=g, grid=cfg.grid, result=result,
                            iter=it, steps=it * cfg.num_envs * cfg.rollout, opponent=o, winner=winner,
                            length=len(ac))
            with open(out / "index.jsonl", "a") as fh:
                fh.write(json.dumps(dict(iter=it, steps=it * cfg.num_envs * cfg.rollout, opponent=o, game=g,
                                         file=f.name, result=result, length=len(ac))) + "\n")


def train(cfg: config.Config, init: str | None = None, out_root: str = "runs") -> Net:
    name = cfg.name or time.strftime("%Y%m%d_%H%M%S")
    run = Path(out_root) / name
    config.save(cfg, run / "config.json")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    (run / "meta.json").write_text(json.dumps(dict(commit=commit, init=init, start=time.ctime()), indent=2))

    key = jr.PRNGKey(cfg.seed)
    key, k_net = jr.split(key)
    net = load_net(init)[0] if init else Net(cfg.channels, cfg.blocks, key=k_net)
    optim = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr, eps=1e-5))
    opt_state = optim.init(eqx.filter(net, eqx.is_array))
    opp_net = net
    opp_act = net_act(cfg.truncation) if cfg.opponent == "self" else scripted_act(cfg.opponent)
    mix_act = scripted_act(cfg.mix_opponent) if n_scripted(cfg) else None
    snapshots = [(0, net)]          # self-play pool: (iteration, net); 0 = the init net
    opp_iter = 0
    pick = random.Random(cfg.seed)

    genv, pool = env.make_env(cfg, cfg.seed)
    states, obs = env.reset(cfg, pool, cfg.num_envs)
    eval_genv, eval_pool = env.make_env(cfg, cfg.seed + 10_000)   # held-out boards
    my_act = net_act(cfg.truncation)
    eval_acts = {o: scripted_act(o) for o in cfg.eval_opponents}
    rep_acts = replay_acts(cfg) if cfg.replay_every else {}

    n_params = sum(x.size for x in jax.tree.leaves(eqx.filter(net, eqx.is_array)))
    print(f"run {run}  commit {commit}  params {n_params:,}  device {jax.devices()[0]}")
    print(f"{cfg}\n")
    log = open(run / "log.csv", "w", newline="")
    writer = None
    steps_per_iter = cfg.num_envs * cfg.rollout
    if rep_acts:
        save_replays(cfg, run, 0, net, net, eval_genv, eval_pool, rep_acts)   # the untrained net

    start = time.perf_counter()
    for it in range(1, cfg.iterations + 1):
        t = time.perf_counter()
        net, opt_state, states, obs, key, info = iteration(cfg, genv, opp_act, mix_act, optim, net, opt_state,
                                                           opp_net, pool, states, obs, key)
        info = {k: float(v) for k, v in info.items()}
        if cfg.opponent == "self":
            info["opp_iter"] = opp_iter
        dt = time.perf_counter() - t
        last = it == cfg.iterations or (cfg.hours > 0 and time.perf_counter() - start > cfg.hours * 3600)
        row = dict(iter=it, steps=it * steps_per_iter, sps=round(steps_per_iter / dt)) | {k: round(v, 4) for k, v in info.items()}
        if writer is None:
            writer = csv.DictWriter(log, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        log.flush()
        print(f"it {it:4d}  {row['sps']:6d} sps  games {info['games']:4.0f}  W {info['win']:.2f} L {info['loss']:.2f}  "
              f"len {info['length']:5.0f}  ent {info['ent']:.2f}  kl {info['kl']:.4f}  vl {info['vl']:.4f}  "
              f"v {info['value']:+.2f}"
              + (f"  bot W {info['win_bot']:.2f} L {info['loss_bot']:.2f}  snap@{info['opp_iter']:.0f} "
                 f"W {info['win_snap']:.2f} L {info['loss_snap']:.2f}" if "win_bot" in info else ""), flush=True)

        if cfg.opponent == "self" and it % cfg.snapshot_every == 0:
            snapshots.append((it, net))
            if pick.random() >= cfg.latest_prob:
                opp_iter, opp_net = pick.choice(snapshots[:-1])
            else:
                opp_iter, opp_net = snapshots[-1]
        if it % cfg.eval_every == 0 or last:
            eqx.tree_serialise_leaves(run / "model.eqx", net)
            eqx.tree_serialise_leaves(run / f"model_{it}.eqx", net)
            key, k = jr.split(key)
            res = evaluate(cfg, net, eval_genv, eval_pool, my_act, eval_acts, k)
            with open(run / "eval.jsonl", "a") as f:
                f.write(json.dumps(dict(iter=it, steps=it * steps_per_iter) | res) + "\n")
            print("  eval " + "  ".join(f"{o}: {r['W']}-{r['D']}-{r['L']} score {r['score']:.3f} {r['ci']}"
                                        for o, r in res.items()), flush=True)
        if rep_acts and (it % cfg.replay_every == 0 or last):
            save_replays(cfg, run, it, net, opp_net if cfg.opponent == "self" else net, eval_genv, eval_pool, rep_acts)
        if last:
            break
    log.close()
    print(f"saved {run / 'model.eqx'}")
    return net


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=list(config.PRESETS), default=None)
    p.add_argument("--init", default=None, help="start from a trained run dir or .eqx file")
    p.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = p.parse_args()
    train(config.make(args.preset, args.overrides), init=args.init)


if __name__ == "__main__":
    main()
