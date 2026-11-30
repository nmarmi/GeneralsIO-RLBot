# RL Agent Architecture

As of Nov 30, 2026. Local copy of the Claude Doc [RL Agent Architecture](https://claude.ai/artifact/MsmYjn5ejPkr4kum8QtjkH). Numbers are in `rlbot/docs/RESULTS.md`.

## Summary

We train a **PPO actor-critic with a fully convolutional residual network** (32 channels × 4 blocks, 82.6k parameters) on 14 planes from the agent's own observation. Training uses a curriculum of growing boards under classic rules: 8×8 perfect info → 8×8 fog → 10–12 mixed fog → 12–18 mixed fog. Opponents are the scripted bots, with a small share of self-play against a snapshot pool. Because the net has the same weights on every board size, one agent plays 8×8 through 18×18 and the live generals.io server.

| Component | Choice | Course topic |
| --- | --- | --- |
| Problem | Classic 1v1, zero-sum, simultaneous moves, fog; a POMDP against a fixed opponent | MDPs, POMDPs |
| Observation | 14 planes: log army, 8 binary map planes, 5 broadcast scalars | Feature engineering |
| Network | Conv residual trunk, 32 × 4, any board size | Function approximation |
| Policy head | 8 logits per cell + pass, flat masked softmax | Policy gradient |
| Value head | Mean + max pool → MLP | TD learning |
| Reward | ±1 at game end + potential-based shaping, β = 1 | Reward shaping (Ng et al. 1999) |
| Objective | PPO, GAE λ = 0.95, γ = 0.995, truncation bootstrapped | Policy gradient, TD(λ) |
| Opponents | Scripted bots; frozen trained runs; self-play snapshot pool mixed with a scripted share | Self-play, population training |
| Curriculum | 8×8 perfect info → 8×8 fog → 10–12 fog → 12–18 fog | — |

Numbers in brackets refer to the Decisions log at the end.

## Problem formulation

Classic 1v1 generals.io is a two-player, zero-sum, simultaneous-move, partially observable stochastic game. Against a fixed opponent (a scripted bot or a frozen network) it is a POMDP, or an MDP with `perfect_info=True`.

| Element | Concretely |
| --- | --- |
| Rules | Classic: neutral cities, no deathtouch, no built castles (2) |
| Observation | Own fogged view; opponent land and army totals are visible through fog; fog merges cities and mountains (`structures_in_fog`) |
| Action | 8 per cell (4 directions × all/half) + pass: 513 at 8×8, 2,593 at 18×18 (4) |
| Time step | One tick = one move per player. Generals and owned cities +1 every 2 ticks (one displayed turn); all land +1 every 50 ticks |
| Reward | +1 win, −1 loss at capture of a general (5) |
| Truncation | 800 ticks at 8×8, 1500 at 10–15, 2000 at 18. Not terminal for training: the step bootstraps from the value. The arena scores a draw as ½ (2) |
| Objective | Maximize the score (W + ½D)/N against the scripted bots, the other student's agent and humans |

Three properties drive the design:

1. **Large, spatial, mostly illegal action space.** Each action belongs to a cell, so outputs are per cell and masked (4).
2. **Long credit assignment.** A win can be hundreds of ticks away, so γ = 0.995 plus potential-based shaping (5, 6).
3. **Egocentric observations.** Observations are relative to the player, so one net plays either seat (8).

## Observation: 14 input planes

`rlbot/net.py:features` turns one observation into (14, H, W) float32, channels first. Everything comes from the agent's own observation, so the same function runs in training, the arena and live play (3).

| Group | Planes | Count |
| --- | --- | --- |
| Army | log1p(army)/4 on every visible cell | 1 |
| Map | generals, cities, mountains, neutral, owned, opponent, fog, structure in fog (binary) | 8 |
| Scalars (broadcast) | my land / cells, log1p(my army)/6, enemy land / cells, log1p(enemy army)/6, tick / truncation | 5 |

The policy is stateless: it sees only the current observation, with no memory of cells it saw earlier under fog.

## Network

One fully convolutional residual network with a per-cell policy head and a pooled value head (`rlbot/net.py:Net`). Its weights do not depend on board size, so the same parameters play every board (7).

| Part | Layers | Output shape |
| --- | --- | --- |
| Input | 14 planes | (14, H, W) |
| Stem | 3×3 conv → ReLU | (32, H, W) |
| Trunk | 4 residual blocks: ReLU(x + Conv3×3(ReLU(Conv3×3(x)))) | (32, H, W) |
| Pooling | global mean + max over the board | 64 |
| Policy head | 1×1 conv → 8 logits per cell; pass logit = linear on the pooled vector; illegal → −1e9 | 8·H·W + 1 |
| Value head | pooled vector → Dense 64 → ReLU → Dense 1, linear | scalar |

- **No normalization layers.** The inputs are already scaled to about [0, 1].
- **Receptive field.** Stem + 4 blocks = 9 convs, a 19×19 window; the pooled vector gives the pass logit and the value a global view.
- **Mixed board sizes** are padded with mountains by the env, so padding reads as mountains and is never a legal move target.

## Reward

The true reward is ±1 at game end. We add potential-based shaping with a constant weight β = 1, which by Ng, Harada and Russell (1999) leaves the optimal policy unchanged (5).

```latex
r'_t = r_t + \beta \left( \gamma \, \Phi(s_{t+1}) - \Phi(s_t) \right), \qquad \Phi(\text{terminal}) = 0
```

```latex
\Phi(s) = \tfrac{1}{2} \cdot \frac{L - L_e}{L + L_e} + \tfrac{1}{2} \cdot \frac{A - A_e}{A + A_e}
```

L and A are my land and army totals, L\_e and A\_e the opponent's. Each term lies in [−1, 1], so |Φ| ≤ 1. Φ is computed from the true state, but only in the reward, never in the policy input.

- **Own implementation** (`rlbot/train.py:potential`). Upstream `ratio_reward_fn` and `composite_reward_fn` drop γ and skip the shaping on the final step, which voids policy invariance.
- **No annealing, no per-tick penalty.** Exact shaping is already invariant; γ < 1 already prefers fast wins.

## Training objective

We minimize the standard PPO loss: a clipped policy-gradient surrogate, a value regression and an entropy bonus, with advantages from GAE.

```latex
L(\theta) = -\,\mathbb{E}_t\!\left[\min\!\big(\rho_t \hat A_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\right] + c_v\,\mathbb{E}_t\!\left[\tfrac{1}{2}(V_\theta(o_t) - \hat R_t)^2\right] - c_e\,\mathbb{E}_t\!\left[\mathcal{H}(\pi_\theta(\cdot\mid o_t))\right]
```

```latex
\rho_t = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{old}}(a_t \mid o_t)}, \qquad \hat A_t = \sum_{k \ge 0} (\gamma\lambda)^k \delta_{t+k}, \qquad \delta_t = r'_t + \gamma V(o_{t+1}) - V(o_t), \qquad \hat R_t = \hat A_t + V(o_t)
```

**Why PPO.** The action space is large and mostly masked, and self-play makes the environment non-stationary. On-policy actor-critic copes with both: it never trains on stale games against old opponents. The critic is TD(λ) learning (6).

**Masking (4).** The legal mask is upstream's valid-move mask (own cell with army ≥ 2, target not a visible mountain), repeated for all and half; pass is always legal. Illegal logits are set to −1e9, not −∞, so a mostly illegal state cannot produce NaN.

**Truncation bootstrap (2).** When the time limit cuts a game, that step's reward gets γ·V(o\_t) added and the advantage chain stops there, so a timeout is neither a loss nor a draw for the learner.

| Hyperparameter | Value | Reason |
| --- | --- | --- |
| γ | 0.995 | Effective horizon ~200 ticks |
| GAE λ | 0.95 | Standard |
| Clip ε | 0.2 | PPO default |
| c\_v | 0.5 | Plain MSE value loss |
| c\_e | 0.01 on raw entropy | Standard; entropy is logged every iteration |
| Optimizer | Adam, constant lr 3e-4, ε 1e-5, grad clip 0.5 | Approximate KL stayed around 0.01 in every run |
| Batch | 256 envs × 128 steps = 32,768 samples per iteration | |
| Epochs × minibatches | 4 × 8 | |
| Advantage | Normalized per minibatch | Standard |

Logged every iteration (`log.csv`): win and loss rate, game length, entropy, approximate KL, clip fraction, value loss, mean value, and W/L split by opponent when the opponent mix is on.

## Training method

Each iteration is one jitted rollout + GAE (`collect`), then 4 × 8 separately jitted minibatch updates called from Python (`update`) (9). The Python loop also refreshes opponents, evaluates, checkpoints and records replays.

**Rollout.** `lax.scan` over 128 steps of 256 vmapped games. The learner is always seat 0. Each game resets into its own stretch of a 4,096-board pool, so batched games never replay the same boards.

**Opponents (8).** Seat 1 is one of:

1. **A scripted bot** (`opponent=hunter`, etc.), run inside the same jit.
2. **A frozen trained run** (`opponent=runs/<name>`).
3. **Self-play with a snapshot pool and a scripted share** (`opponent=self`). Every `snapshot_every` = 20 iterations the current net joins the pool; the next opponent is the newest snapshot with probability `latest_prob` = 0.5, else a uniform pick from the earlier ones, the initial net included. A fraction `scripted_frac` of the envs plays the scripted `mix_opponent` instead of the snapshot, so the scripted bots stay in the training mix.

**Curriculum (10).** Each stage starts from the previous stage's weights and has a wall-clock cap (`hours`).

| Stage | Run | Boards | Cities | Truncation | Opponent | Length |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | s0_random | 8×8, perfect info | 0–1 | 800 | random | 150 it, 4.9M steps |
| 1 | s1_hunter | 8×8, fog | 2–4 | 800 | hunter | 300 it, 9.8M steps |
| 2 | s2_hunter12 (s2_self12 as the comparison) | 10–12, fog | 4–7 | 1500 | hunter (25% hunter + 75% snapshot pool) | 3 h each, in parallel |
| 3 | s3_mix18 | 12–18, fog | 6–12 | 2000 | 80% hunter + 20% snapshot pool | 7.5 h |

Generals spawn at least 6 apart on 8×8, 8 on 10–12 and 10 on 12–18. Every config sets its own city count, since the env default of 9–11 does not scale with board size. Variable-size stages use every H×W shape in the range equally often, padded with mountains to the largest size.

## Evaluation and experiments

Win rates are reported as a score (W + ½D)/N with a 95% Wilson CI and the number of games (11).

- **During training.** Every `eval_every` iterations, 128–256 games with the learner in seat 0 on held-out boards (a separate pool, seed + 10000), sampled play, against the scripted bots and against the frozen previous stage. Replays of the same held-out boards with the same key are saved at every eval, so checkpoints can be compared.
- **Arena (`rlbot.arena`).** Every map played from both seats, which balances any seat advantage. Used for the zero-shot tests, head-to-heads between runs, and the final numbers.
- **Final numbers.** The final agent against expander, hunter and harvester on 12×12, 15×15 and 18×18, against the previous stage, against the other student's agent, and in games against humans through `rlbot.play_online`.
- **Experiment: self-play vs scripted-only.** s2_self12 and s2_hunter12 differ only in the opponent; same start, boards and wall-clock time. The scripted-only run won the head-to-head 0.668 [0.608, 0.723] and improved more on 15×15, so stage 3 trains mostly against hunter with a 20% self-play share.

## Compute

Training runs on the M4 Pro CPU (12). The network, not the simulator, sets the pace.

| Board (padded) | Env steps / s | Time per iteration |
| --- | --- | --- |
| 8×8 | ~1,300 | ~25 s |
| 10–12 (two runs sharing the CPU) | ~270–450 each | ~75–120 s |
| 12–18 (padded to 18) | ~205 | ~160 s |

Unattended runs are chained in shell scripts under `caffeinate` (train → plot → arena), so each run ends with its evaluation done.

## Code

All our code is in `rlbot/`, tests in `tests/rlbot/`; `generals/` (the upstream simulator) is untouched.

| File | Contents |
| --- | --- |
| `config.py` | One flat frozen `Config` dataclass, `PRESETS`, `key=value` overrides, save/load of `runs/<name>/config.json` |
| `env.py` | Builds the upstream env from a config; per-game pool offsets; `play` and `record` jitted game loops |
| `net.py` | Features, legal mask, action encoding, `Net`, `sample` |
| `train.py` | PPO: rollout + GAE, update, opponents, eval, checkpoints, replays, `log.csv` / `eval.jsonl` |
| `agents.py` | `make_agent(name)`: scripted bot names or trained runs; `NetAgent` with the upstream `act(obs, key)` interface |
| `arena.py` | Batched round robin from both seats, Wilson CIs, JSON output |
| `plot.py` | Training curves and the last eval table |
| `replay.py`, `watch.py`, `play_local.py`, `play_online.py` | Replay files and viewer, local games against a human, the generals.io bot server |

## Decisions

One row per decision.

| # | Decision | Choice | Reason | Rejected |
| --- | --- | --- | --- | --- |
| 1 | Scope | One PPO agent, trained by curriculum on scripted bots with a self-play share. Out of scope: memory planes and a Bayesian belief over the enemy general, a bandit over opponents, tabular and linear methods. | 15 days to Dec 1 on one CPU; the measured weakness was board size, not fog: s1_hunter scores ≥ 0.94 against every bot on 10×10 fog but 0.72 against expander on 15×15. Memory needs a stateful agent interface across arena, live play and training. | Memory and belief planes; Thompson bandit over opponents; tabular and linear tracks in parallel |
| 2 | Problem setup | Classic rules. Truncation 800 at 8×8, 1500 at 10–15, 2000 at 18, bootstrapped in training, a draw (½) in the arena. Every config sets its own city count and spawn distance. | Measured: 96–100% of scripted 8×8 games that end at all end by tick 800, and bot games at 10×10 run to 1,200 ticks at p99; there is no time limit against humans. | Timeout as terminal with draw = 0; one truncation for all sizes; upstream city default 9–11 |
| 3 | Observation | 14 planes from the agent's own observation: log army, 8 binary map planes, 5 broadcast scalars. | Everything the bots and a human see, computable in one jitted function used everywhere; scalars give totals that are visible through fog. | Engineered tactical and BFS planes; frame stacking |
| 4 | Actions | Flat masked softmax: 8 logits per cell (4 directions × all/half) + pass; upstream valid-move mask; illegal logits −1e9. | Masked actions get zero probability and zero gradient, so the effective action count is the legal one (~5–200). | Autoregressive cell → direction → split head; dropping split moves |
| 5 | Reward | ±1 + potential-based shaping, Φ = mean of relative land and army leads, β = 1, Φ(terminal) = 0. | Exact shaping keeps the optimal policy; land and army are the standard progress signals; upstream reward functions drop γ and the final step. | Upstream ratio/composite rewards; annealing β; per-tick penalty |
| 6 | Algorithm | PPO with GAE. | On-policy data never goes stale against changing opponents; native masked softmax; the GAE critic is TD(λ). | DQN (stale replay, overestimation over 500+ actions); A2C; MCTS (simultaneous moves and fog, too costly on CPU) |
| 7 | Network | Conv residual 32 ch × 4 blocks, no normalization, mean + max pooling for the pass logit and the value. | Size-independent weights, so one net plays every board and transfers between stages; 82.6k parameters train at ~1,300 steps/s at 8×8 on CPU. | Larger nets (slower on CPU); LayerNorm and global-pooling blocks in the trunk |
| 8 | Opponents | Seat 1 is a scripted bot, a frozen trained run, or self-play: a snapshot pool (every 20 iterations; newest with p = 0.5, else uniform older) with a `scripted_frac` share of envs against a scripted bot. Learner always in seat 0; the arena checks both seats. | One opponent setting per run keeps runs comparable; the pool and the scripted share guard self-play against cycling and forgetting. Measured on 10–12: scripted-only beat a 75% self-play mix head to head, 0.668 [0.608, 0.723], so stage 3 uses 80% hunter + 20% self-play. | Pure self-play; mostly self-play (75%); per-group opponent slots |
| 9 | Rollout engineering | Rollout + GAE in one jit (`lax.scan` over 128 steps × 256 games); epochs and minibatches as separately jitted updates in a Python loop. | Nesting the update loop in `lax.scan` around the conv gradient ran ~15× slower on CPU XLA. | Everything in one jit |
| 10 | Curriculum | 8×8 perfect info vs random → 8×8 fog vs hunter → 10–12 fog → 12–18 fog, each from the previous weights, each with a wall-clock cap. | The 8×8 bots saturated by stage 1 (≥ 0.95); zero-shot strength fell with board size (expander 0.94 → 0.88 → 0.72 at 10, 12, 15), and humans play 18×18 and up. | Training on 18×18 from scratch; staying on 8–10 |
| 11 | Evaluation | Trainer eval in seat 0 on held-out boards; arena from both seats; score with a 95% Wilson CI and n; replays on fixed boards per checkpoint. | Fixed held-out boards make checkpoints comparable; both seats remove the seat effect. | Single-game or unseated win rates |
| 12 | Compute | Local M4 Pro CPU, unattended chained scripts with wall-clock caps. | Fits the budget at these net and board sizes; caps make overnight runs end with their evaluation done. | GPU (setup time near the deadline) |
