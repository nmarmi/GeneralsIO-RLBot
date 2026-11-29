import csv
import json

import matplotlib

matplotlib.use("Agg")

from rlbot import plot


def _fake_run(tmp_path, n=30, partial=True):
    run = tmp_path / "fake"
    run.mkdir()
    cols = ["iter", "steps", "sps", "clipfrac", "ent", "games", "kl", "length", "loss", "pg", "reward", "value", "vl", "win"]
    with open(run / "log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(1, n + 1):
            g = 0.0 if i == 1 else 4.0
            w.writerow([i, i * 1000, 100, 0.02, 3 - i / n, g, 0.004, 150 if g else 0, 0.25, 0, 0, 0, 0.01 / i, 0.5])
    lines = [json.dumps(dict(iter=i, steps=i * 1000, random=dict(W=50, D=10, L=4, score=0.86, ci=[0.76, 0.92], length=300.0),
                             expander=dict(W=10, D=4, L=50, score=0.19, ci=[0.11, 0.3], length=400.0)))
             for i in (10, 20, 30)]
    text = "\n".join(lines) + "\n" + ('{"iter": 4' if partial else "")
    (run / "eval.jsonl").write_text(text)
    return run


def test_weighted_rolling():
    assert plot.weighted_rolling([1.0, 0.0, 0.5], [2, 0, 2], 2)[1:] == [1.0, 0.5]
    assert plot.weighted_rolling([0.0], [0], 3)[0] != plot.weighted_rolling([0.0], [0], 3)[0]  # NaN


def test_plot_run(tmp_path, capsys):
    run = _fake_run(tmp_path)
    assert len(plot.read_eval(run)) == 3          # partial line skipped
    _, out = plot.plot_run(run, smooth=5)
    assert out.exists() and out.stat().st_size > 10_000
    plot.print_last_eval(run)
    assert "expander" in capsys.readouterr().out


def test_plot_without_eval(tmp_path):
    run = _fake_run(tmp_path)
    (run / "eval.jsonl").unlink()
    _, out = plot.plot_run(run)
    assert out.exists()
