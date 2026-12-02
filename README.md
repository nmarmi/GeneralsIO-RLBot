# A Reinforcement-Learning Agent for generals.io
[GitHub](https://github.com/nmarmi/GeneralsIO-RLBot) | [Live Demo](https://nmarmi-generals-rl.static.hf.space/)

Final project for **CSE352: Artificial Intelligence** (Nicolo Marmi, Devyn Lewis Fall 2026).


We train a **PPO actor-critic** with a small **fully convolutional residual network** to play 1v1
[generals.io](https://generals.io) under fog of war. Training is a curriculum on growing boards (8×8 → 18×18) against
scripted bots, with a share of self-play. The final agent, `s3_mix18`, has 82.6k parameters and was trained for about
15 CPU hours on a laptop. It plays any board size with the same weights. Against the three scripted bots it scores
**0.875–0.953** on 12×12, 15×15 and 18×18 boards. Each result is 256 games with a 95% CI.

The simulator is a fork of [strakam/generals-bots](https://github.com/strakam/generals-bots), a JAX implementation
of generals.io (see [Credits](#credits)). Our code lives in [`rlbot/`](rlbot/), our tests in [`tests/rlbot/`](tests/rlbot/).
The upstream simulator in `generals/` is unchanged.

**Contents:** [The game](#1-the-game) · [Setup](#2-setup) · [Methodology](#3-methodology) · [Results](#4-results) ·
[Discussion](#5-discussion-and-limitations) ·
[Next steps](#6-next-steps) · [Reproducing](#7-reproducing-the-results) · [Code layout](#8-code-layout)

---

## 1. The game

generals.io is a real-time strategy game played on a grid. In the 1v1 version we study:

- **Board.** An H×W grid of empty land, **mountains** (impassable), neutral **cities** (each holds 40–50 neutral army)
  and one **general** per player. Each player starts owning only their general.
- **Moves.** On each tick every player makes at most one move: move the army from one owned cell to an adjacent
  cell, either all but one unit or half. Moving onto a cell you don't own is an attack. The larger army wins and keeps
  the difference, and the cell changes owner if the attacker wins.
- **Growth.** The general and every owned city gain +1 army every 2 ticks (one displayed generals.io "turn").
  Every owned cell gains +1 every 50 ticks. Cities you capture become extra army factories.
- **Fog of war.** You only see cells next to your own land. You also see the opponent's total land and army count.
  In fog, cities and mountains look the same ("obstacle").
- **Winning.** Capture the enemy general. There is no draw in the real game. In our simulations a game that hits
  the tick limit (truncation) is scored as a draw.

The game is a hard RL problem for three reasons:

1. **Large spatial action space.** Every owned cell has 8 possible moves (4 directions × all/half), plus pass.
   That is 513 actions on 8×8 and 2,593 on 18×18, and most are illegal in a given state.
2. **Long credit assignment.** A win can come hundreds of ticks after the moves that set it up.
3. **Partial observability.** The enemy general starts hidden, so the agent must explore to find it.

## 2. Setup

### Formal problem

Classic 1v1 generals.io is a two-player, zero-sum, simultaneous-move, partially observable stochastic game.
Against a **fixed** opponent (a scripted bot or a frozen network) it becomes a **POMDP**: the opponent is part of the
environment's transition function. With perfect information (stage 0 only) it is an **MDP**.

| Element | Our choice |
|---|---|
| State (hidden) | The full board state, not visible to the agent under fog |
| Observation | The agent's own fogged view (Section 3.1) |
| Action | `[pass, row, col, direction, split]`, encoded as 8 logits per cell + 1 pass logit  |
| Time step | One tick = one move per player |
| Reward | +1 win, −1 loss, plus potential-based shaping (Section 3.3) |
| Truncation | 800 ticks (8×8), 1500 (10–15), 2000 (18). For training, a cut-off game bootstraps from the value estimate instead of counting as a draw |
| Score | (W + ½D) / N, reported with a 95% Wilson confidence interval |

### Simulator

The upstream `GeneralsEnv` is pure JAX and stateless, so the whole game loop can be jitted and vectorized with
`vmap`.

We had to work around two upstream issues. Both are fixed in `rlbot/env.py`, without editing upstream code:

- Batched games all reset into the same sequence of boards. We give each game its own offset into the board pool.
- The map generator's defaults (9–11 cities, generals ≥ 3 apart) don't scale with board size. Every config of
  ours sets its own city count and spawn distance.

### Opponents (scripted baselines)

| Bot | Strategy |
|---|---|
| `random` | Random legal move (25% half-splits, 5% passes) |
| `expander` | Greedy land grab: moves its strongest border army onto new territory, prefers enemy cells |
| `hunter` | Keeps a garrison on its general, sends the surplus out as one stack toward the enemy, captures the general on sight |
| `harvester` | Hunter, plus it detours to capture cities it can afford |

All four are upstream bots. Hunter and harvester are much harder than expander because they defend their general and go straight for the enemy's.


## 3. Methodology


We model generals.io as a two-player, zero-sum stochastic game. Against a fixed opponent, this becomes a partially observable Markov decision process (POMDP). The agent learns with PPO, an actor-critic policy-gradient reinforcement-learning method. Its critic is a value network trained on GAE(λ) targets, a form of TD(λ). The win/loss reward is sparse, so we add potential-based shaping (Ng, Harada & Russell, 1999). This is MDP reward design that provably leaves the optimal policy unchanged. Opponents come in three kinds: scripted bots, frozen copies of our earlier agents, and a self-play pool of past snapshots, which ties the project to game playing and self-play. The policy and value function share one convolutional network, so this is RL with function approximation. A curriculum over growing board sizes helps the agent generalize from small maps to large ones. The original design plan, with each part marked as done, revised, dropped (and why) or a next step, is in rlbot/docs/RLAGENT_ARCH_PROPOSAL.md.

### 3.1 Observation: 14 input planes

`rlbot/net.py:features` turns the agent's own observation into a (14, H, W) tensor. 

| Group | Planes |
|---|---|
| Army (1) | log1p(army) / 4 on every visible cell |
| Map (8, binary) | generals, cities, mountains, neutral, owned, opponent, fog, obstacle-in-fog |
| Scalars (5, broadcast to every cell) | my land / cells, my army (log), enemy land / cells, enemy army (log), tick / truncation |

The policy is **stateless**. It sees only the current observation and has no memory of what it saw earlier under fog.

### 3.2 Network

A fully convolutional residual network (`rlbot/net.py:Net`, written in Equinox), with 82.6k parameters:

```
input (14, H, W)
  → 3×3 conv, 32 ch, ReLU                                   (stem)
  → 4 × residual block: x + Conv3×3(ReLU(Conv3×3(x))), ReLU (trunk, 19×19 receptive field)
  ├─ policy head: 1×1 conv → 8 logits per cell (4 directions × all/half)
  │               pass logit = linear(global mean ‖ max pool)
  │               illegal moves masked to −1e9 → softmax over 8·H·W + 1 actions
  └─ value head:  global mean ‖ max pool (64) → Dense 64 → ReLU → Dense 1
```

None of the weights depend on H or W, so **one network plays every board size**. Each curriculum stage starts
from the previous stage's weights. When a batch mixes board sizes, smaller boards are padded with mountains, which the
network already treats as walls.

### 3.3 Reward: potential-based shaping

The true reward (±1 at the end of the game) is too sparse to learn from on its own. We add potential-based shaping,
which by Ng, Harada & Russell (1999) leaves the optimal policy unchanged:

$$r'_t = r_t + \beta\,\big(\gamma\,\Phi(s_{t+1}) - \Phi(s_t)\big), \qquad
\Phi(s) = \tfrac12\cdot\frac{L - L_e}{L + L_e} + \tfrac12\cdot\frac{A - A_e}{A + A_e}, \qquad \Phi(\text{terminal}) = 0$$

L and A are our land and army, L_e and A_e the opponent's, and β = 1. The upstream reward functions drop γ and skip
the final step, which breaks policy invariance, so we wrote our own (`rlbot/train.py:potential`).

### 3.4 PPO

We use the standard clipped PPO objective with GAE advantages, a value loss and an entropy bonus.

| Hyperparameter | Value |
|---|---|
| γ / GAE λ | 0.995 / 0.95 |
| Clip ε | 0.2 |
| Value / entropy coefficient | 0.5 / 0.01 |
| Optimizer | Adam, lr 3e-4, gradient clip 0.5 |
| Batch per iteration | 256 envs × 128 ticks = 32,768 samples |
| Epochs × minibatches | 4 × 8 |

**Why PPO:** the action space is large and mostly masked, and with self-play the opponent keeps changing. An on-policy
actor-critic handles both: masked actions get zero probability, and it never learns from stale games against old
opponents. We ruled out DQN (stale replay buffer and overestimation over 500+ actions). We also ruled out MCTS:
simultaneous moves and fog make tree search awkward, and it is too expensive on a CPU.

**Engineering.** The rollout and GAE run in one jitted `lax.scan`. The 32 minibatch updates are separately jitted
steps called from a Python loop. Nesting them in `lax.scan` too ran about 15× slower on CPU.

### 3.5 Opponents and self-play

Seat 1 is one of three opponents. The learner always plays seat 0; evaluation checks both seats.

1. **A scripted bot**, run inside the same jitted rollout.
2. **A frozen trained agent** (any earlier run).
3. **Self-play.** Every 20 iterations the current network joins a snapshot pool. The next opponent is the newest
   snapshot with probability 0.5, else a uniform pick among the older ones. A fraction `scripted_frac` of the 256
   games plays a scripted bot instead, so the agent keeps meeting a fixed opponent that punishes its mistakes.

### 3.6 Curriculum

| Stage | Run | Boards | Cities | Truncation | Opponent | Training |
|---|---|---|---|---|---|---|
| 0 | `s0_random` | 8×8, **perfect info** | 0–1 | 800 | random | 150 it, 4.9M steps, 1.5 h |
| 1 | `s1_hunter` | 8×8, fog | 2–4 | 800 | hunter | 300 it, 9.8M steps, 3 h |
| 2 | `s2_hunter12` | 10–12 mixed, fog | 4–7 | 1500 | hunter | 94 it, 3.1M steps, 3 h |
| 2′ | `s2_self12` (experiment) | same | same | same | 75% self-play + 25% hunter | 76 it, 2.5M steps, 3 h |
| 3 | **`s3_mix18`** (final) | 12–18 mixed, fog | 6–12 | 2000 | 80% hunter + 20% self-play | 159 it, 5.2M steps, 7.5 h |

"10–12 mixed" means every H×W shape with H, W ∈ [10, 12] appears equally often. Each stage starts from the previous
stage's weights. We moved to the next stage when the bots were saturated on the current boards, or when zero-shot
tests showed the agent getting weaker on larger boards (Section 4.2).

### 3.7 Evaluation protocol

- **Score** = (W + ½D) / N with a **95% Wilson CI**. N is always reported.
- **Held-out boards.** Evaluation maps come from a separate pool (training seed + 10000) that is never trained on.
- **Arena** (`rlbot.arena`). Every map is played twice, once from each seat, to cancel any seat advantage.
  All final numbers come from the arena, with 128 maps × 2 seats = 256 games per pairing and a sampled (stochastic)
  policy.

## 4. Results

Full tables, commands, commits and JSON file names are in [`rlbot/docs/RESULTS.md`](rlbot/docs/RESULTS.md).

### 4.1 Final agent vs the scripted bots

`s3_mix18`, arena, 256 games per cell. Each cell shows W-D-L and the score with its 95% CI.

| Board | expander | hunter | harvester |
|---|---|---|---|
| 12×12 | 238-2-16 · **0.934** [0.896, 0.958] | 241-5-10 · **0.951** [0.917, 0.972] | 244-0-12 · **0.953** [0.920, 0.973] |
| 15×15 | 235-4-17 · **0.926** [0.887, 0.952] | 236-1-19 · **0.924** [0.885, 0.950] | 236-0-20 · **0.922** [0.882, 0.949] |
| 18×18 | 219-10-27 · **0.875** [0.829, 0.910] | 231-5-20 · **0.912** [0.871, 0.941] | 235-1-20 · **0.920** [0.880, 0.947] |

### 4.2 Progress through the curriculum

Each stage improved where the previous one was weakest. On 8×8 the bots were saturated after stage 1. `s1_hunter`
scored 0.95–0.97 against expander, hunter and harvester on held-out boards. Zero-shot on larger boards, though, its
score against expander fell with board size:

| Agent | expander 10×10 | expander 12×12 | expander 15×15 |
|---|---|---|---|
| `s1_hunter` (trained on 8×8 only) | 0.940 [0.916, 0.958] | 0.877 [0.831, 0.912] | 0.719 [0.661, 0.770] |
| `s2_hunter12` (trained on 10–12) | — | — | 0.914 [0.873, 0.943] |
| `s3_mix18` (trained on 12–18) | — | 0.934 [0.896, 0.958] | 0.926 [0.887, 0.952] |

Head to head, each stage beats the one before it on the larger boards:

| Match | Board | W-D-L | Score [95% CI] |
|---|---|---|---|
| `s2_hunter12` vs `s1_hunter` | 12×12 | 156-1-99 | **0.611** [0.550, 0.669] |
| `s3_mix18` vs `s2_hunter12` | 15×15 | 136-0-120 | 0.531 [0.470, 0.591] |
| `s3_mix18` vs `s2_hunter12` | 18×18 | 148-10-98 | **0.598** [0.537, 0.656] |

### 4.3 Experiment: self-play vs scripted-only training

`s2_self12` and `s2_hunter12` started from the same weights, trained on the same boards and got the same wall-clock
time (3 h each, run in parallel). The only difference was the opponent: 75% self-play + 25% hunter, versus hunter only.

| Match | Board | Score [95% CI] |
|---|---|---|
| `s2_hunter12` vs `s2_self12` | 12×12 | **0.668** [0.608, 0.723] |
| `s2_self12` vs `s1_hunter` (its starting point) | 12×12 | 0.473 [0.412, 0.534] |
| `s2_hunter12` vs expander | 15×15 | **0.914** [0.873, 0.943] |
| `s2_self12` vs expander | 15×15 | 0.766 [0.710, 0.813] |

**The scripted-only run won clearly, and the self-play run did not improve on its starting point.** The training logs
suggest why:

- Snapshot games stayed at about 50% wins, which gives a weak learning signal.
- Policy entropy kept rising (1.9 → 2.45, against 1.4–1.7 for the control), so the entropy bonus was too strong for
  self-play.
- Running the opponent network costs compute, so the self-play run got 24% fewer env steps in the same time.

Because of this result, stage 3 trains mostly against hunter and keeps only 20% self-play, enough to see opponents
that adapt but not enough to drift.

### 4.4 Training curves

**Full curriculum.** These are the four runs that count, laid end to end on one axis of cumulative env steps (23M in
total). Each stage starts from the weights the previous stage ended with. Black dots are evals against the previous
stage's frozen agent.

![Training curves across the curriculum](rlbot/docs/img/curriculum_curves.png)

- **S0:** The agent learns the basics. Its score against expander rises from 0.06 to 0.88, games shorten from about
  600 to 140 ticks as it learns to take the enemy general, and entropy falls from 4 to 1.5.
- **S1:** Fog and a stronger opponent cost little. Training wins are back above 0.9 within about 1M steps, and the eval
  ends at 0.95–0.97 against every bot.
- **S2, S3:** On larger boards, the eval against the bots stays around 0.9–0.98. Each new stage edges out the previous
  one (black dots, 0.55–0.62 in S2 and about 0.5 on mixed boards in S3). In S3 the training win rate sits lower
  (0.8–0.9) because it mixes two kinds of games: about 0.92 against hunter and about 0.45 against the agent's own
  snapshots. Entropy also rises again there
  (Section 4.3).
- The dips at the start of each stage come from the first iterations, which finish only a few games each. They are
  not lost skill.

**Final stage alone** (`s3_mix18`, per-iteration detail):

![s3_mix18 training curves](rlbot/docs/img/s3_mix18_curves.png)

Training-game wins against the mix stayed at 0.8–0.9. The eval against hunter on held-out 12–18 boards stayed around
0.9, and the eval against the frozen `s2_hunter12` hovered around 0.5 on mixed boards. The gain over `s2_hunter12`
shows up mainly on the largest boards (18×18, Section 4.2). Entropy drifted upward in the self-play phase, the same
effect as in Section 4.3 but milder.

### 4.5 Replays

Games recorded on held-out boards before and after training. Red is our agent, blue its opponent; numbers are armies,
gold outlines are generals, grey cells are cities, dark cells mountains. More replays (every 50 iterations of every
stage) are on the project website (Training replays tab).

| Untrained net (`s0_random` it 0) vs random, 8×8 | Final agent (`s3_mix18` it 159) vs hunter | Final agent vs its own snapshot |
|---|---|---|
| ![untrained](rlbot/docs/img/replay_s0_untrained.gif) | ![s3 vs hunter](rlbot/docs/img/replay_s3_vs_hunter.gif) | ![s3 vs self](rlbot/docs/img/replay_s3_vs_self.gif) |

The untrained game is drawn at the 800-tick limit; the two final-agent games are wins in 324 and 404 ticks.

### 4.6 Still to evaluate

- **Another student's agent** (Devyn's): match pending.
- **Human players**: `python -m rlbot.play_online runs/s3_mix18 LOBBY` puts the agent in a private lobby on the
  generals.io bot server. No human results yet.

## 5. Discussion and limitations

- **The scripted bots are nearly solved, but that says little about humans.** The agent wins 88–95% against bots
  that never adapt. Human players scout, defend their general and punish predictable attacks.
- **No memory under fog.** The policy only sees the current frame. Once it loses sight of a cell, it forgets what was
  there, including where the enemy general was seen. Fog is what makes this game hard, and the network has nothing to
  remember with. We left memory out to keep one stateless agent interface across training, the arena and live play.
- **Each move's score sees only 9 cells in each direction.** The first conv plus the 8 convs in the residual blocks
  give each cell a 19×19 window. The pooled board summary reaches the value and pass outputs but not the per-cell move
  scores. On 18×18, a move in one corner can't depend on anything visible more than 9 cells away, except the 5
  broadcast totals. This fits the results: far spawns are the weakest case, and 18×18 against expander is the lowest
  final score (0.875).
- **Far spawns are the weakest case.** On 8×8, games where the generals were 12+ steps apart were the only ones under
  90% wins. Finding the enemy is harder for the agent than fighting it, consistent with the two points above.
- **Smaller input issues.** Own, enemy and neutral army share one plane, so the network has to separate them using
  the ownership masks. The time plane is `tick / truncation` with the agent's own training truncation. The same
  value therefore means different ticks on different boards, and nothing in it matches a real game against a human,
  which has no time limit. Nothing tells the agent when the next every-50-ticks land bonus arrives, which strong
  players time their attacks around.
- **Self-play needs more tuning than we had time for.** We would try a lower entropy coefficient, more compute, and an
  opponent-selection bandit over the snapshot pool.
- **Compute.** About 15 CPU hours in total. The network (32 channels × 4 blocks) is small by design; a GPU would allow a
  larger network and longer runs on full-size (20×20+) boards.

## 6. Next steps

The original design ([`rlbot/docs/RLAGENT_ARCH_PROPOSAL.md`](rlbot/docs/RLAGENT_ARCH_PROPOSAL.md) keeps it in full, with each
part marked done, revised, dropped or next step) had several
components that we cut for time on one CPU. When we cut them, the measured weakness was board size, not fog: `s1_hunter`
scored at least 0.94 against every bot on 10×10 fog but 0.72 against expander on 15×15. So the curriculum came first.
They are the natural continuation, roughly in order of expected value:

1. **Global pooling inside the trunk.** Add a board-wide mean + max summary as a bias to every cell in two of the
   residual blocks (KataGo-style), so each move's score sees the whole board. Pre-norm LayerNorm blocks were planned
   with it. This fixes the 19×19 window directly and costs almost nothing.
2. **Bayesian belief over the enemy general** (*course topic: Bayesian inference*). Keep a plane F of cells where the
   general could still be. Each tick, drop visible cells without a general, obstacles, and cells too far from any
   enemy cell seen so far to be reached by tick t. Collapse F to one cell once the general is seen. The network gets
   P = F / ΣF. Under a uniform prior with 0/1 likelihoods this is the exact posterior, and it directly targets
   finding the enemy, the agent's weakest case.
3. **Memory planes under fog.** Carry 8 planes from tick to tick inside the jitted rollout: last-seen enemy army,
   time since each cell was last seen, enemy general (once seen), known cities and their neutral garrisons, cells
   where an enemy was ever seen, and the destination of my last move. This needs a stateful agent interface
   (`init_state(obs)`, `act(obs, state, key) -> (action, state)`) in the arena, the viewers and `play_online`.
4. **Engineered input planes** (the original design had 32 planes in all):
   - an off-board edge plane;
   - tactical planes: can-capture for each direction, and whether a visible enemy stack threatens my cell;
   - BFS distance planes, to my general, to the nearest remembered enemy cell, and to the belief over the enemy
     general;
   - better scalars: ticks to the next land bonus, tick parity, and game phase in absolute ticks instead of a
     fraction of truncation.
5. **Thompson-sampling opponent selection** (*course topic: multi-armed bandits*). Each scripted bot and each snapshot
   is an arm with a Beta posterior on our score, with an exponential decay so old results fade. Fill the training
   games in proportion to θ(1 − θ), which favors opponents we beat about half the time, where games teach the most.
   This would replace the fixed 80/20 hunter/self-play mix, whose tuning was the weak point in Section 4.3.
6. **Training on both seats in self-play.** The learner plays both sides, so each self-play game yields two
   trajectories, and seat 0 and seat 1 are balanced during training as well as in evaluation.
7. **Planned ablations we did not run:** shaping vs none (β = 0 vs β = 1), memory carried vs reset every tick,
   Thompson vs UCB1 vs uniform opponent selection.
8. **Behavior-cloning warm start** from real human games. `paper/validation/gior.py` already decodes generals.io
   replays, which would put human openings and city timing into the network before PPO.
9. **Scale up on a GPU.** A larger network (48×6 or 64×6) and full-size 20×20+ boards. The code runs unchanged with a
   CUDA JAX wheel.

## 7. Reproducing the results

Requires Python ≥ 3.11 (we used 3.12) and JAX. CPU is enough.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" equinox optax matplotlib tensorboard
pytest tests/rlbot -q                      # our tests
```

The curriculum (each run writes `runs/<name>/` with config, commit hash, `log.csv`, `eval.jsonl` and checkpoints):

```bash
python -m rlbot.train --preset stage0 opponent=random iterations=150 name=s0_random
python -m rlbot.train --preset stage1 --init runs/s0_random opponent=hunter iterations=300 \
    eval_opponents=random,expander,hunter,harvester name=s1_hunter
# Stages 2 and 3: see runs/phase1_s2.sh and runs/overnight_s3.sh for the exact overrides
# (grid=12,12 max_size=18 cities=6,12 spawn_min=10 truncation=2000 opponent=self
#  scripted_frac=0.8 mix_opponent=hunter snapshot_every=20 latest_prob=0.5 hours=7.5 ...)
```

Evaluate, plot and play:

```bash
python -m rlbot.arena --agents runs/s3_mix18 hunter --games 128 --preset 10x10 \
    grid=15,15 cities=7,10 spawn_min=12 truncation=1500
python -m rlbot.plot runs/s3_mix18                          # → runs/s3_mix18/curves.png
python -m rlbot.watch runs/s3_mix18 hunter --grid 15 15     # watch one game
python -m rlbot.play_local runs/s3_mix18 --grid 15 15       # play against the agent yourself
python -m rlbot.play_online runs/s3_mix18 LOBBY             # put it on bot.generals.io/games/LOBBY
```

Anywhere an agent is named, the tools accept a scripted bot name (`random`, `expander`, `hunter`, `harvester`), a run
directory or a `.eqx` checkpoint. On macOS, set `SDL_AUDIODRIVER=dummy` if the pygame window hangs on start.

## 8. Code layout

| File | Contents |
|---|---|
| `rlbot/config.py` | One flat `Config` dataclass, presets, `key=value` overrides |
| `rlbot/env.py` | Environment construction from a config, per-game board offsets, jitted `play` / `record` loops |
| `rlbot/net.py` | Input features, legal-move mask, action encoding, the network, sampling |
| `rlbot/train.py` | PPO: rollout + GAE, updates, reward shaping, opponents and self-play pool, eval, checkpoints, replays |
| `rlbot/agents.py` | `make_agent(name)`: scripted bots or trained runs behind the upstream `act(obs, key)` interface |
| `rlbot/arena.py` | Batched round robin from both seats, Wilson CIs, JSON output |
| `rlbot/plot.py` | Training curves |
| `rlbot/replay.py`, `watch.py`, `play_local.py`, `play_online.py` | Replay files and viewer, local human play, the live bot server |
| `rlbot/web/` | Website (play the agent in the browser, training replays, this report), GIF maker, Hugging Face deploy |
| `rlbot/docs/` | Design document and full results |
| `generals/` | Upstream simulator (unchanged) |

## Credits

The game simulator, the GUI and the four scripted bots come from
[strakam/generals-bots](https://github.com/strakam/generals-bots) by Matej Straka and Martin Schmid:

```bibtex
@misc{generals_rl,
      author    = {Matej Straka, Martin Schmid},
      title     = {Artificial Generals Intelligence: Mastering Generals.io with Reinforcement Learning},
      year      = {2025},
      eprint    = {2507.06825},
      archivePrefix = {arXiv},
      primaryClass = {cs.LG},
}
```

References:

GitHub. “Develop Your Agent for Generals.Io!” GitHub, https://github.com/strakam/generals-bots.

Ng, Andrew Y., Daishi Harada, and Stuart J. Russell. "Policy Invariance Under Reward Transformations: Theory and Application to Reward    Shaping." Proceedings of the Sixteenth International Conference on Machine Learning, 1999.

Schulman, John, et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 20 July 2017, https://arxiv.org/abs/1707.06347. arXiv.

Schulman, John, et al. "High-Dimensional Continuous Control Using Generalized Advantage Estimation." arXiv:1506.02438, 2015, https://arxiv.org/abs/1506.02438. arXiv.

Straka, Matej, et al. Superhuman AI for Generals.Io Using Self-Play Reinforcement Learning. 2606.23348v1, 22 June 2026, https://arxiv.org/abs/2606.23348v1. arXiv.

