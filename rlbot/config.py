"""All settings in one flat dataclass, plus named presets and `key=value` overrides.

    cfg = make("stage0", ["opponent=expander", "lr=1e-3", "grid=10,10"])
    save(cfg, "runs/x/config.json"); load("runs/x/config.json") == cfg
"""
from __future__ import annotations

import ast
import dataclasses
import json
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Config:
    # --- env (classic 1v1) ---
    grid: tuple[int, int] = (8, 8)       # board size (H, W)
    max_size: int | None = None          # if set: every size in [grid[0], max_size], padded to max_size
    perfect_info: bool = True
    cities: tuple[int, int] = (0, 1)     # neutral city count range (upstream default (9, 11) doesn't scale)
    city_army: tuple[int, int] = (40, 51)
    mountains: tuple[float, float] = (0.18, 0.26)
    spawn_min: int = 6                   # min distance between generals (upstream default 3 is too close)
    truncation: int = 800
    pool_size: int = 4096                # pre-generated boards for auto-reset

    # --- net ---
    channels: int = 32
    blocks: int = 4                      # residual blocks of two 3x3 convs

    # --- ppo ---
    opponent: str = "random"             # a scripted agent name, a trained run (dir / .eqx), or "self" (snapshot pool)
    snapshot_every: int = 20             # self-play: refresh the opponent snapshot every N iterations
    latest_prob: float = 1.0             # self-play: chance a refresh picks the newest snapshot; else a uniform
                                         #   pick from all earlier ones (the init net included). 1.0 = no pool
    scripted_frac: float = 0.0           # self-play: share of envs whose seat 1 is `mix_opponent` instead
    mix_opponent: str = "hunter"         #   (keeps the scripted bots in the training mix)
    num_envs: int = 256
    rollout: int = 128                   # steps per env per iteration
    iterations: int = 500
    hours: float = 0.0                   # wall-clock cap: stop (save + final eval) after this long; 0 = none
    lr: float = 3e-4
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatches: int = 8
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    shaping: float = 1.0                 # weight of the potential-based land/army shaping

    # --- eval / logging ---
    eval_every: int = 25
    eval_games: int = 256
    eval_opponents: tuple[str, ...] = ("random", "expander")   # scripted names or trained runs (dir / .eqx)
    replay_every: int = 25               # save sample games every N iterations (and at iter 0); 0 = off
    replay_games: int = 2                # games per opponent; same held-out boards every time
    replay_opponents: tuple[str, ...] = ()   # scripted names and/or "self" (current snapshot), no run paths; () = eval_opponents
    name: str = ""                       # run dir is runs/<name> (default: a timestamp)
    seed: int = 0

    @property
    def pad(self) -> int:
        return self.max_size or max(self.grid)


PRESETS: dict[str, dict] = {
    "stage0": dict(grid=(8, 8), perfect_info=True, cities=(0, 1), truncation=800),
    "stage1": dict(grid=(8, 8), perfect_info=False, cities=(2, 4), truncation=800),
    "stage2": dict(grid=(8, 8), max_size=10, perfect_info=False, cities=(3, 5), truncation=1200),
    "10x10": dict(grid=(10, 10), perfect_info=False, cities=(4, 6), spawn_min=8, truncation=1200),
}

_FIELDS = {f.name: f for f in dataclasses.fields(Config)}


def _parse(key: str, text: str):
    if key not in _FIELDS:
        raise KeyError(f"unknown setting {key!r}; settings: {sorted(_FIELDS)}")
    default = _FIELDS[key].default
    if isinstance(default, str):
        return text
    low = text.strip().lower()
    if low in ("true", "false", "none"):
        return {"true": True, "false": False, "none": None}[low]
    try:
        v = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        v = text  # e.g. eval_opponents=random,expander
    if isinstance(default, tuple):
        v = tuple(v) if isinstance(v, (list, tuple)) else tuple(text.split(","))
        if default and isinstance(default[0], float):
            v = tuple(float(x) for x in v)
    elif isinstance(default, float):
        v = float(v)
    return v


def make(preset: str | None = None, overrides=()) -> Config:
    cfg = Config(**PRESETS[preset]) if preset else Config()
    kw = {}
    for item in overrides:
        k, sep, v = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not key=value")
        kw[k.strip()] = _parse(k.strip(), v)
    return replace(cfg, **kw)


def save(cfg: Config, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(dataclasses.asdict(cfg), indent=2))


def load(path) -> Config:
    d = json.loads(Path(path).read_text())
    return Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items() if k in _FIELDS})
