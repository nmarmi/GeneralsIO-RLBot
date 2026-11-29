"""Training curves for one run (task T19).

    python -m rlbot.plot runs/s0_random                 # writes runs/s0_random/curves.png
    python -m rlbot.plot runs/s0_random --smooth 20 --show
    python -m rlbot.plot runs/a runs/b                  # one figure per run

Reads runs/<name>/log.csv (one row per PPO iteration, written by rlbot.train) and, if present,
runs/<name>/eval.jsonl (one line per eval, with W/D/L, score and the 95% Wilson CI per opponent).
Panels, all against environment steps:
  win / loss rate in training games   (games-weighted rolling mean over --smooth iterations)
  eval score per opponent, 95% CI band, 0.5 = even
  policy entropy, value loss, approximate KL, mean game length
It also prints the last eval as a table, so the numbers are readable without the figure.
Safe to run while training is still writing the files.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

# Reference palette (dataviz skill), validated light mode; fixed order, colour follows the entity.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def read_log(run: Path) -> dict[str, list[float]]:
    """log.csv as columns. A half-written last line (training in progress) is dropped."""
    cols: dict[str, list[float]] = {}
    with open(run / "log.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        try:
            vals = {k: float(v) for k, v in row.items()}
        except (TypeError, ValueError):
            continue
        for k, v in vals.items():
            cols.setdefault(k, []).append(v)
    return cols


def read_eval(run: Path) -> list[dict]:
    path = run / "eval.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:   # partial line while training writes
            pass
    return out


def rolling(x: list[float], w: int) -> list[float]:
    """Trailing mean over the last w values (shorter at the start)."""
    out, s = [], 0.0
    for i, v in enumerate(x):
        s += v
        if i >= w:
            s -= x[i - w]
        out.append(s / min(i + 1, w))
    return out


def weighted_rolling(rate: list[float], games: list[float], w: int) -> list[float]:
    """Rolling rate weighted by games finished per iteration; NaN until a game has finished."""
    num, den = rolling([r * g for r, g in zip(rate, games)], w), rolling(games, w)
    return [n / d if d > 0 else float("nan") for n, d in zip(num, den)]


def _style(ax, title: str, ylabel: str | None = None):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_fmt_steps))
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def _fmt_steps(x, _pos=None) -> str:
    for unit, div in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(x) >= div:
            return f"{x / div:g}{unit}"
    return f"{x:g}"


def _end_label(ax, x, y, text, color):
    """Direct label at the series' last finite point (identity never by colour alone)."""
    pts = [(a, b) for a, b in zip(x, y) if b == b]
    if pts:
        ax.plot(*pts[-1], "o", color=color, markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(text, pts[-1], xytext=(-4, 7), textcoords="offset points", ha="right", va="bottom",
                    fontsize=9, color=INK)


def plot_run(run: Path, smooth: int = 10, out: Path | None = None):
    import matplotlib.pyplot as plt

    log, evals = read_log(run), read_eval(run)
    if not log:
        raise SystemExit(f"{run / 'log.csv'} has no complete rows yet")
    steps = log["steps"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), facecolor=SURFACE,
                             sharex=True, constrained_layout=True)
    (a_win, a_eval, a_len), (a_ent, a_vl, a_kl) = axes
    meta = run / "meta.json"
    commit = json.loads(meta.read_text()).get("commit", "?") if meta.exists() else "?"
    fig.suptitle(f"{run.name}   ·   {len(steps)} iterations, {_fmt_steps(steps[-1])} steps   ·   commit {commit}",
                 x=0.01, ha="left", fontsize=12, color=INK)

    # Training win / loss rate (vs the training opponent).
    _style(a_win, f"Training games: win / loss rate (rolling {smooth} it.)")
    for i, (k, name) in enumerate((("win", "win"), ("loss", "loss"))):
        y = weighted_rolling(log[k], log["games"], smooth)
        a_win.plot(steps, y, color=SERIES[i], linewidth=2, label=name)
        _end_label(a_win, steps, y, name, SERIES[i])
    a_win.set_ylim(0, 1)
    a_win.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)

    # Eval score per opponent with 95% Wilson CI.
    _style(a_eval, "Eval score vs scripted bots (95% CI)")
    a_eval.axhline(0.5, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    if evals:
        opps = [k for k in evals[0] if isinstance(evals[0][k], dict)]   # first-seen order = fixed colours
        for i, o in enumerate(opps):
            pts = [(e["steps"], e[o]) for e in evals if o in e]
            x = [p[0] for p in pts]
            y = [p[1]["score"] for p in pts]
            c = SERIES[i % len(SERIES)]
            a_eval.fill_between(x, [p[1]["ci"][0] for p in pts], [p[1]["ci"][1] for p in pts],
                                color=c, alpha=0.15, linewidth=0)
            a_eval.vlines(x, [p[1]["ci"][0] for p in pts], [p[1]["ci"][1] for p in pts],   # visible with 1 point
                          color=c, linewidth=1.5, alpha=0.6)
            a_eval.plot(x, y, color=c, linewidth=2, marker="o", markersize=5,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, label=o)
            _end_label(a_eval, x, y, f"{o} {y[-1]:.2f}", c)
        a_eval.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    else:
        a_eval.text(0.5, 0.5, "no eval.jsonl yet", transform=a_eval.transAxes, ha="center", color=INK2)
    a_eval.set_ylim(0, 1)

    # Single-series diagnostics: raw values faint, rolling mean on top; the title names the series.
    for ax, key, title in ((a_len, "length", "Mean game length (ticks)"), (a_ent, "ent", "Policy entropy"),
                           (a_vl, "vl", "Value loss"), (a_kl, "kl", "Approx. KL per update")):
        _style(ax, title)
        if key not in log:
            continue
        y = log[key]
        if key == "length":   # 0 when no game finished in the iteration
            y = weighted_rolling(y, log["games"], smooth)
        else:
            ax.plot(steps, y, color=SERIES[0], linewidth=1, alpha=0.25)
            y = rolling(y, smooth)
        ax.plot(steps, y, color=SERIES[0], linewidth=2)
    if all(v > 0 for v in log.get("vl", [0])):
        a_vl.set_yscale("log")
    for ax in axes[1]:
        ax.set_xlabel("environment steps", color=INK2, fontsize=9)

    out = out or run / "curves.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    return fig, out


def print_last_eval(run: Path):
    evals = read_eval(run)
    if not evals:
        return
    e = evals[-1]
    print(f"last eval: iter {e['iter']}, {_fmt_steps(e['steps'])} steps")
    print(f"  {'opponent':<12}{'W-D-L':>14}{'score':>8}  95% CI")
    for o, r in e.items():
        if isinstance(r, dict):
            wdl = f"{r['W']}-{r['D']}-{r['L']}"
            print(f"  {o:<12}{wdl:>14}{r['score']:>8.3f}  [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="run directories under runs/")
    p.add_argument("--smooth", type=int, default=10, help="rolling window in iterations")
    p.add_argument("--out", type=Path, default=None, help="output file (single run only); default <run>/curves.png")
    p.add_argument("--show", action="store_true", help="also open a window")
    args = p.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for run in args.runs:
        _, out = plot_run(run, args.smooth, args.out if len(args.runs) == 1 else None)
        print(f"saved {out}")
        print_last_eval(run)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
