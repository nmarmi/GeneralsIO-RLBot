"""Open a saved local game (from `rlbot.play_local`) in the replay viewer.

    python -m rlbot.replay                                  # most recent file in runs/replays/
    python -m rlbot.replay runs/replays/20261112-153000_you-vs-hunter_seed0.npz
    python -m rlbot.replay FILE --fog                       # start from the human's fog of war

Controls: SPACE play/pause | ←/→ or H/L step (hold to run) | R restart | Q quit
Click a name in the scoreboard to toggle that player's view.

File format (.npz): `state_<field>` arrays stacked over time for each GameState field
(T+1 states), `actions` (T, 2, 5) indexed by player, plus `names`, `human_seat`, `agent`,
`seed`, `grid`, `result`. Use `load_replay` to get the states back as GameState objects.
Replays recorded during training (runs/<name>/replays/, see `replay_every` in Config) also
store `iter`, `steps`, `opponent`, `winner`, `length`; there `human_seat` = 0 is the learner,
so `--fog` shows what the learner saw. runs/<name>/replays/index.jsonl lists them all.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from generals.core.game import GameState, get_info
from generals.gui import ReplayGUI
from generals.gui.properties import GuiMode


def save_replay(path: str | Path, states: GameState, actions, *, names, human_seat: int, agent: str,
                seed: int, grid, result: str, **extra) -> Path:
    """Write one game. `states` is a GameState whose fields are stacked over time (T+1, ...);
    `actions` is (T, 2, 5). `extra` keys (e.g. iter, opponent) are stored as-is."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{"state_" + k: np.asarray(getattr(states, k)) for k in GameState._fields},
                        actions=np.asarray(actions), names=np.array(names), human_seat=human_seat,
                        agent=agent, seed=seed, grid=np.array(grid), result=result, **extra)
    return path


def load_replay(path: str | Path):
    """Return (states, actions, meta) for a saved game. meta also holds any extra keys
    (training replays add iter, steps, opponent, winner, length)."""
    z = np.load(path)
    T = z["state_armies"].shape[0]
    states = [GameState(**{k: jnp.asarray(z["state_" + k][t]) for k in GameState._fields}) for t in range(T)]
    meta = {k: z[k].tolist() for k in z.files if k != "actions" and not k.startswith("state_")}
    return states, z["actions"], meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", nargs="?", help="replay .npz (default: newest in runs/replays/)")
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--fog", action="store_true", help="start with only the human's view")
    args = p.parse_args()

    path = args.file
    if path is None:
        files = sorted(Path("runs/replays").glob("*.npz"))
        if not files:
            raise SystemExit("No replays in runs/replays/ yet; play one with `python -m rlbot.play_local AGENT`.")
        path = files[-1]
    states, actions, meta = load_replay(path)
    print(f"{path}: {meta['names'][0]} vs {meta['names'][1]}, {len(actions)} turns, {meta['result']}")

    gui = ReplayGUI(states[0], agent_ids=meta["names"], fps=args.fps, mode=GuiMode.REPLAY, start_paused=True)
    if args.fog:
        for i, n in enumerate(gui.agent_ids):
            gui._gui.properties.agent_fov[n] = i == meta["human_seat"]
    gui.play(states, [get_info(s) for s in states])


if __name__ == "__main__":
    main()
