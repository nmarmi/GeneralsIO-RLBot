"""Head-to-head evaluation: every map is played twice with seats swapped. Prints W-D-L,
score and a 95% Wilson CI; saves JSON to runs/.

    python -m rlbot.arena                                     # round robin of the scripted bots, stage1 boards
    python -m rlbot.arena --agents runs/s0_random expander --games 512
    python -m rlbot.arena --preset 10x10 truncation=800
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from pathlib import Path

import jax.random as jr

from rlbot import config, env
from rlbot.agents import AGENTS, make_agent


def wilson(successes: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def as_act(agent):
    return lambda params, obs, key: agent.act(obs, key)


def match(cfg, genv, pool, a, b, games: int, seed: int = 0) -> dict:
    """a, b: act functions. Each of `games` maps played from both seats."""
    k1, k2 = jr.split(jr.PRNGKey(seed))
    w_ab, len_ab = env.play(cfg, genv, pool, k1, a, b, games)
    w_ba, len_ba = env.play(cfg, genv, pool, k2, b, a, games)
    wins = int((w_ab == 0).sum() + (w_ba == 1).sum())
    losses = int((w_ab == 1).sum() + (w_ba == 0).sum())
    n = 2 * games
    draws = n - wins - losses
    lo, hi = wilson(wins + 0.5 * draws, n)
    return dict(games=n, W=wins, D=draws, L=losses, score=(wins + 0.5 * draws) / n, ci=(lo, hi),
                length=float((len_ab.mean() + len_ba.mean()) / 2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--agents", nargs="+", default=list(AGENTS))
    p.add_argument("--games", type=int, default=256, help="maps per pairing (each played from both seats)")
    p.add_argument("--preset", default="stage1", choices=list(config.PRESETS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("overrides", nargs="*", metavar="KEY=VALUE", help="config overrides, e.g. grid=10,10")
    args = p.parse_args()

    cfg = config.make(args.preset, args.overrides)
    genv, pool = env.make_env(cfg, args.seed)
    acts = {n: as_act(make_agent(n)) for n in args.agents}
    print(f"{cfg.grid} perfect_info={cfg.perfect_info} cities={cfg.cities} truncation={cfg.truncation}  "
          f"games/pairing={2 * args.games}\n")
    results = []
    for a, b in itertools.combinations(args.agents, 2):
        t = time.perf_counter()
        r = match(cfg, genv, pool, acts[a], acts[b], args.games, args.seed + 1)
        results.append(dict(a=a, b=b) | r)
        print(f"{a:>12} vs {b:<12} {r['W']}-{r['D']}-{r['L']:<5} score {r['score']:.3f} "
              f"[{r['ci'][0]:.3f},{r['ci'][1]:.3f}]  len {r['length']:4.0f}  {time.perf_counter() - t:5.1f}s",
              flush=True)

    out = Path("runs") / f"arena_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(config=vars(args), results=results), indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
