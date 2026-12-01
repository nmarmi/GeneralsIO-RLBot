"""Build the static website: everything runs in the browser, so any free static host works.

    python -m rlbot.web.export [--out site]          # then: python -m http.server -d site 7860

Writes to OUT:
    index.html, app.js, engine.js, style.css     the page (rlbot/web/static)
    data/models/<run>.json                       net weights (float32, base64) + channels/blocks/truncation
    data/maps.json                               starting boards per size, made by the Python map generator
    data/replays/index.json, <run>/<file>.json   training replays, cropped, stored as per-tick cell diffs
    REPORT.md, rlbot/docs/{img,arch}, icons/     the report (README.md) and the cell icons
runs/ is git-ignored: models and replays come from this machine.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
from pathlib import Path

import jax
import jax.random as jr
import numpy as np

from generals import GeneralsEnv
from rlbot.agents import load_net

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).parent / "static"
AGENTS = [("s3_mix18 (final agent)", "s3_mix18"), ("s2_hunter12", "s2_hunter12"),
          ("s1_hunter (8×8 stage)", "s1_hunter"), ("s0_random (first stage)", "s0_random")]
REPLAY_RUNS = ["s0_random", "s1_hunter", "s2_hunter12", "s2_self12", "s3_mix18"]
SIZES = range(8, 21)
MAPS_PER_SIZE = 40
TRUNCATION = 2000  # turn limit of a game on the site (ticks)


def map_settings(n: int) -> dict:
    """Board settings scaled like the final arenas: 12 → 5–8 cities, spawn ≥ 10; 15 → 7–10, 12; 18 → 8–12, 14."""
    return dict(num_castles_range=(max(0, round(n / 2) - 1), round(0.67 * n) + 1),
                min_generals_distance=max(4, round(0.8 * n)))


def export_net(run: str) -> dict:
    net, cfg = load_net(ROOT / "runs" / run)
    return {"run": run, **net_json(net, cfg.channels, cfg.blocks, cfg.truncation)}


def net_json(net, channels: int, blocks: int, truncation: int) -> dict:
    leaves = jax.tree_util.tree_leaves_with_path(net)
    tensors = {}
    for path, x in leaves:
        name = ".".join(str(getattr(p, "name", getattr(p, "idx", getattr(p, "key", p)))) for p in path)
        if name.startswith("value"):
            continue  # value head: not needed to play
        a = np.asarray(x, np.float32)
        tensors[name] = {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}
    return {"channels": channels, "blocks": blocks, "truncation": truncation, "tensors": tensors}


def export_maps() -> dict:
    out = {}
    for n in SIZES:
        env = GeneralsEnv(grid_dims=(n, n), truncation=TRUNCATION, pool_size=MAPS_PER_SIZE, **map_settings(n))
        pool, _ = env.reset(jr.PRNGKey(n))
        maps = []
        for k in range(MAPS_PER_SIZE):
            m = np.asarray(pool.mountains[k]).ravel()
            c = np.asarray(pool.castles[k]).ravel()
            a = np.asarray(pool.armies[k]).ravel()
            own = np.asarray(pool.ownership[k]).reshape(2, -1)
            maps.append({"n": n, "mountains": np.flatnonzero(m).tolist(),
                         "castles": [[int(i), int(a[i])] for i in np.flatnonzero(c)],
                         "generals": [int(np.flatnonzero(own[p])[0]) for p in (0, 1)]})
        out[n] = maps
    return out


def export_replay(path: Path) -> dict:
    """Crop the mountain padding and store frame 0 in full, then only the cells that change each tick
    as flat [cell, army, owner, terrain] quadruples (owner -1/0/1; terrain 0 land, 2 city, 3 general)."""
    z = np.load(path)
    m = z["state_mountains"][0]
    H = int(np.max(np.nonzero(~m.all(1))[0])) + 1
    W = int(np.max(np.nonzero(~m.all(0))[0])) + 1
    crop = lambda a: a[..., :H, :W]
    armies = crop(z["state_armies"]).reshape(len(z["state_armies"]), -1).astype(int)
    own = crop(z["state_ownership"])
    owner = np.where(own[:, 0], 0, np.where(own[:, 1], 1, -1)).reshape(len(armies), -1)
    terrain = np.where(crop(z["state_generals"]), 3, np.where(crop(z["state_castles"]), 2, 0)).reshape(len(armies), -1)
    diffs = []
    for t in range(1, len(armies)):
        ch = np.flatnonzero((armies[t] != armies[t - 1]) | (owner[t] != owner[t - 1]) | (terrain[t] != terrain[t - 1]))
        diffs.append(np.stack([ch, armies[t, ch], owner[t, ch], terrain[t, ch]], 1).ravel().tolist())
    return {"h": H, "w": W, "frames": len(armies), "mountains": np.flatnonzero(crop(m)).tolist(),
            "armies": armies[0].tolist(), "owner": owner[0].tolist(), "terrain": terrain[0].tolist(),
            "diffs": diffs, "names": [str(n) for n in z["names"]], "result": str(z["result"])}


def build(out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(STATIC, out)
    data = out / "data"
    (data / "models").mkdir(parents=True)
    dump = lambda obj, f: f.write_text(json.dumps(obj, separators=(",", ":")))

    agents = []
    for label, run in AGENTS:
        if (ROOT / "runs" / run / "model.eqx").exists():
            dump(export_net(run), data / "models" / f"{run}.json")
            agents.append({"label": label, "file": f"data/models/{run}.json"})
    maps = export_maps()
    dump({"agents": agents, "sizes": list(SIZES), "truncation": TRUNCATION}, data / "agents.json")
    dump(maps, data / "maps.json")

    index = []
    for run in REPLAY_RUNS:
        idx = ROOT / "runs" / run / "replays" / "index.jsonl"
        if not idx.exists():
            continue
        (data / "replays" / run).mkdir(parents=True)
        for line in idx.read_text().splitlines():
            if line.strip():
                e = {"run": run, **json.loads(line)}
                dump(export_replay(ROOT / "runs" / run / "replays" / e["file"]),
                     data / "replays" / run / e["file"].replace(".npz", ".json"))
                index.append(e)
    dump(index, data / "replays" / "index.json")

    shutil.copy(ROOT / "README.md", out / "REPORT.md")
    for d in ("rlbot/docs/img", "rlbot/docs/arch"):
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, out / d)
    shutil.copytree(ROOT / "generals/assets/images", out / "icons", ignore=shutil.ignore_patterns("*.py", "__pycache__", "*.webp"))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="site")
    a = p.parse_args()
    out = build(Path(a.out))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"site: {out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
