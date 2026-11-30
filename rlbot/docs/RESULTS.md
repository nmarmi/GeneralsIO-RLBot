
## 2026-11-16 — scripted-bot game lengths (to pick truncation)

Truncation 1500, 256 maps × 2 seats = 512 games per pairing, default mountain density.
"Decided by T" = share of all 512 games won by someone by tick T. Script: one-off, not in the repo.

| board | cities | generals ≥ | pairing | drawn at 1500 | decisive length p50 / p90 / p99 | decided by T=300 / 500 / 800 |
|---|---|---|---|---|---|---|
| 8×8 | 0–1 | 6 | random v expander | 0.00 | 248 / 485 / 736 | 0.63 / 0.91 / 1.00 |
| 8×8 | 0–1 | 6 | expander v hunter | 0.00 | 175 / 573 / 978 | 0.63 / 0.84 / 0.96 |
| 8×8 | 0–1 | 6 | expander v harvester | 0.00 | 169 / 572 / 958 | 0.63 / 0.84 / 0.97 |
| 8×8 | 0–1 | 6 | hunter v harvester | 0.37 | 312 / 453 / 734 | 0.17 / 0.59 / 0.63 |
| 8×8 | 2–4 | 6 | random v expander | 0.00 | 235 / 472 / 657 | 0.66 / 0.93 / 1.00 |
| 8×8 | 2–4 | 6 | expander v hunter | 0.00 | 156 / 583 / 873 | 0.65 / 0.83 / 0.97 |
| 8×8 | 2–4 | 6 | expander v harvester | 0.00 | 156 / 571 / 873 | 0.66 / 0.85 / 0.98 |
| 8×8 | 2–4 | 6 | hunter v harvester | 0.26 | 312 / 437 / 709 | 0.22 / 0.70 / 0.74 |
| 10×10 | 4–6 | 8 | random v expander | 0.00 | 379 / 710 / 906 | 0.35 / 0.70 / 0.96 |
| 10×10 | 4–6 | 8 | expander v hunter | 0.00 | 251 / 745 / 1207 | 0.54 / 0.74 / 0.92 |
| 10×10 | 4–6 | 8 | expander v harvester | 0.00 | 242 / 745 / 1152 | 0.55 / 0.74 / 0.92 |
| 10×10 | 4–6 | 8 | hunter v harvester | 0.26 | 365 / 607 / 829 | 0.14 / 0.59 / 0.72 |

Most draws in the tables above come from truncation being too short; only Hunter vs Harvester truly stalemates.
Chosen truncation: 800 at 8×8, 1200 at 10×10 (see `RLAGENT_ARCH_PROPOSAL.md`, Decisions).

## Trained agents (2026-11-29)

Score = (wins + ½·draws) / games, with a 95% Wilson CI on the score. Draw = nobody captured a general before truncation.
"Trainer eval" = the learner in seat 0 on 256 held-out boards (pool seed + 10000), sampled policy.
"Arena" = `rlbot.arena`, every map played from both seats, sampled policy. All runs: net 32 ch × 4 blocks (82.6k params), seed 0.
A trained agent normalizes its time plane by its own run's truncation (800 for s0/s1), so on boards with truncation
1200/1500 that plane exceeds 1.

### s0_random: stage 0 (8×8, perfect info, 0–1 cities, truncation 800) vs RandomAgent

`python -m rlbot.train --preset stage0 opponent=random iterations=150 name=s0_random` · commit 7164700 · from scratch ·
150 iterations, 4.9M env steps, about 1h30 (~1,300 steps/s). Details: `runs/s0_random/notes.md`.

| opponent | W-D-L (it150, 256 games) | score [95% CI] |
|---|---|---|
| random   | 248-8-0  | 0.984 [0.961, 0.994] |
| expander | 224-1-31 | 0.877 [0.831, 0.912] (never trained against) |

- Stage 0 gate (expander CI lower bound > 0.5) passed at it75: 0.662 [0.602, 0.717].
- Weakest on far spawns. With path distance 12+ between generals (20 of 256 boards), win/draw/loss was .70/.30/.00 vs random and
  .59/.10/.31 vs expander (1,024 sampled games per checkpoint, `runs/eval_by_distance.py`). Most draws vs random are on these boards.
- Zero-shot on stage 1 boards (8×8 fog, 2–4 cities; arena, 256 games each): random 0.992 [0.972, 0.998], expander 0.660 [0.600, 0.715],
  hunter 0.629 [0.568, 0.686], harvester 0.623 [0.562, 0.680] (`runs/arena_20261129_030908.json`).

### s1_hunter: stage 1 (8×8 fog, 2–4 cities, truncation 800) vs HunterAgent, init s0_random

`python -m rlbot.train --preset stage1 --init runs/s0_random opponent=hunter iterations=300 eval_opponents=random,expander,hunter,harvester name=s1_hunter`
· commit 7164700 · 300 iterations, 9.8M env steps, 2h57. Details: `runs/s1_hunter/notes.md`.

| opponent | trainer eval it300 W-D-L (256) | score [95% CI] | distance eval it300, 1,024 sampled games |
|---|---|---|---|
| random    | 254-2-0  | 0.996 [0.978, 0.999] | 0.994 [0.987, 0.997] |
| expander  | 242-1-13 | 0.947 [0.913, 0.969] | 0.955 [0.941, 0.966] |
| hunter    | 245-2-9  | 0.961 [0.930, 0.979] | 0.978 [0.967, 0.985] |
| harvester | 247-1-8  | 0.967 [0.937, 0.983] | 0.973 [0.961, 0.981] |

- Most of the gain came by it75 (0.93–0.96 vs every bot); after that eval is flat within the CIs. The scripted bots are saturated on 8×8.
- Far spawns (distance 12+, 16 of 256 boards) are still the weakest bin: 81–88% wins. Under distance 12 it wins 93–100%.
- Hunter ≈ harvester on 8×8 (identical replays; scores within the CI).

### s1_hunter zero-shot on bigger fog boards (arena, both seats)

| board | cities | spawn ≥ | truncation | opponent | games | W-D-L | score [95% CI] | JSON |
|---|---|---|---|---|---|---|---|---|
| 10×10 | 4–6 | 8 | 1200 | random    | 512 | 506-6-0   | 0.994 [0.983, 0.998] | `arena_20261129_120707` |
| 10×10 | 4–6 | 8 | 1200 | expander  | 512 | 481-1-30  | 0.940 [0.916, 0.958] | `arena_20261129_121152` |
| 10×10 | 4–6 | 8 | 1200 | hunter    | 512 | 482-11-19 | 0.952 [0.930, 0.968] | `arena_20261129_121638` |
| 10×10 | 4–6 | 8 | 1200 | harvester | 512 | 490-2-20  | 0.959 [0.938, 0.973] | `arena_20261129_124548` |
| 12×12 | 5–8 | 10 | 1500 | expander | 256 | 224-1-31  | 0.877 [0.831, 0.912] | `arena_20261129_174837` |
| 12×12 | 5–8 | 10 | 1500 | hunter   | 256 | 236-4-16  | 0.930 [0.892, 0.955] | `arena_20261129_180018` |
| 15×15 | 7–10 | 12 | 1500 | expander | 256 | 173-22-61 | 0.719 [0.661, 0.770] | `arena_20261129_175549` |
| 15×15 | 7–10 | 12 | 1500 | hunter   | 256 | 219-7-30  | 0.869 [0.822, 0.905] | `arena_20261129_180737` |

10×10: `python -m rlbot.arena --agents runs/s1_hunter OPP --games 256 --preset 10x10`. 12×12 / 15×15: `runs/zeroshot/run.sh`
(log `runs/zeroshot/log.txt`). JSON files are in `runs/`. Strength falls with board size, mostly past 12×12, and expander suffers most
(0.94 → 0.88 → 0.72). This is why we went to stage 2.

### s2_self12 vs s2_hunter12: self-play mix vs scripted-only on 10–12 boards (2026-11-29)

**Result: the hunter-only control won; self-play did not help at this budget.** Both runs start from s1_hunter on boards
10–12 mixed (every H×W in [10, 12], padded to 12), fog, 4–7 cities, spawn ≥ 8, truncation 1500. They ran in parallel for
3 h each (`runs/phase1_s2.sh`, commit b21b2a8), so each had about half the CPU.

| run | opponent in seat 1 | iterations | env steps |
|---|---|---|---|
| s2_self12 | 75% snapshot pool (`snapshot_every=20 latest_prob=0.5`), 25% hunter (`scripted_frac=0.25`) | 76 | 2.49M |
| s2_hunter12 | hunter | 94 | 3.08M |

Self-play also runs the opponent net every step, so in the same 3 h the control got 24% more env steps.

Arena (128 maps × 2 seats = 256 games per pairing; 12×12: 5–8 cities, spawn ≥ 10; 15×15: 7–10 cities, spawn ≥ 12; truncation 1500):

| match | board | W-D-L | score [95% CI] |
|---|---|---|---|
| s2_hunter12 vs s2_self12 | 12×12 | 171-0-85 | **0.668** [0.608, 0.723] |
| s2_hunter12 vs s1_hunter | 12×12 | 156-1-99 | **0.611** [0.550, 0.669] |
| s2_self12 vs s1_hunter | 12×12 | 120-2-134 | 0.473 [0.412, 0.534] |
| s2_hunter12 vs expander | 15×15 | 230-8-18 | **0.914** [0.873, 0.943] |
| s2_self12 vs expander | 15×15 | 188-16-52 | 0.766 [0.710, 0.813] |
| s1_hunter vs expander (zero-shot, above) | 15×15 | 173-22-61 | 0.719 [0.661, 0.770] |

JSON: `runs/arena_20261129_232839.json` (12×12), the 15×15 matches in `runs/s2_*_15x15_expander.txt`.

Trainer eval (128 held-out games, seat 0) at the last iteration:

| run | expander | hunter | frozen s1_hunter |
|---|---|---|---|
| s2_self12 it76 | 120-0-8 0.938 [0.882, 0.968] | 121-2-5 0.953 [0.902, 0.978] | 63-0-65 0.492 [0.407, 0.578] |
| s2_hunter12 it94 | 125-0-3 0.977 [0.933, 0.992] | 121-1-6 0.949 [0.896, 0.976] | 78-0-50 0.609 [0.523, 0.690] |

What the logs show for s2_self12: snapshot games stayed at about 50% wins (so little to learn from them), the hunter envs stayed
at 0.90–0.97 wins (no forgetting), and policy entropy rose steadily from 1.9 to 2.45 (the control stayed at 1.4–1.7). Likely
causes: a weak learning signal from evenly matched games, the entropy bonus (`ent_coef=0.01`) not tuned for self-play, fewer
steps, and only 25% of games against a punishing fixed opponent. s2_hunter12 gained most where s1_hunter was weakest: 15×15
against expander went from 0.719 to 0.914.

### s3_mix18: 80% hunter, 20% self-play on 12–18 boards (final agent, 2026-11-30)

**Result: s3_mix18 is the final agent.** It beats all three scripted bots at 12, 15 and 18 (0.875–0.953), and beats
s2_hunter12 head to head on 18×18 (0.598 [0.537, 0.656]); on 15×15 the two are even.

Started from s2_hunter12 by `runs/overnight_s3.sh` (commit b21b2a8): boards 12–18 mixed (49 shapes, padded to 18), fog,
6–12 cities, spawn ≥ 10, truncation 2000, `opponent=self scripted_frac=0.8 mix_opponent=hunter snapshot_every=20 latest_prob=0.5`.
It ran alone on the CPU (~220 steps/s, ~170 s per iteration) and stopped at the 7.5 h cap: 159 iterations, 5.2M env steps,
00:15–07:45. Final arenas (`runs/final/`) ran 07:45–10:01.

Final arenas: 128 maps × 2 seats = 256 games each. 12×12: 5–8 cities, spawn ≥ 10, truncation 1500; 15×15: 7–10 cities,
spawn ≥ 12, truncation 1500; 18×18: 8–12 cities, spawn ≥ 14, truncation 2000.

| board | expander | hunter | harvester |
|---|---|---|---|
| 12×12 | 238-2-16 0.934 [0.896, 0.958] | 241-5-10 0.951 [0.917, 0.972] | 244-0-12 0.953 [0.920, 0.973] |
| 15×15 | 235-4-17 0.926 [0.887, 0.952] | 236-1-19 0.924 [0.885, 0.950] | 236-0-20 0.922 [0.882, 0.949] |
| 18×18 | 219-10-27 0.875 [0.829, 0.910] | 231-5-20 0.912 [0.871, 0.941] | 235-1-20 0.920 [0.880, 0.947] |

| match | board | W-D-L | score [95% CI] | JSON |
|---|---|---|---|---|
| s3_mix18 vs s2_hunter12 | 15×15 | 136-0-120 | 0.531 [0.470, 0.591] | `arena_20261130_093753` |
| s3_mix18 vs s2_hunter12 | 18×18 | 148-10-98 | **0.598** [0.537, 0.656] | `arena_20261130_100117` |

Against expander on 15×15, the board size where s1_hunter was weakest: s1_hunter 0.719 → s2_hunter12 0.914 → s3_mix18 0.926.

Trainer eval (128 held-out 12–18 games, seat 0):

| iteration | hunter | frozen s2_hunter12 |
|---|---|---|
| 50  | 119-2-7 0.938 [0.882, 0.968] | 69-2-57 0.547 [0.461, 0.630] |
| 100 | 113-1-14 0.887 [0.820, 0.931] | 54-5-69 0.441 [0.358, 0.528] |
| 150 | 111-2-15 0.875 [0.807, 0.922] | 70-2-56 0.555 [0.468, 0.638] |
| 159 | 119-1-8 0.934 [0.877, 0.965] | 62-2-64 0.492 [0.407, 0.578] |

What the logs show: the hunter envs stayed at 0.82–0.97 wins and snapshot games at about 0.5, as designed. Entropy rose
from 2.2 to a peak of 2.74 near it148, then fell back to about 2.5. This is the same self-play drift as s2_self12, but
milder with only 20% self-play. On the mixed 12–18 eval the head-to-head against s2_hunter12 stayed around 0.5 throughout. The
gain shows on the biggest boards: the 18×18 arena is the only head-to-head whose CI is entirely above 0.5.

### Still to do (final evals, TODO)

- Match against Devyn's agent.
- Human games via `rlbot.play_online`.
