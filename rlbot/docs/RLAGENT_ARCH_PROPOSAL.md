# RL Agent Architecture: Plan and Outcome

As of Nov 30, 2026. This is the original design proposal (commit `774313c`, Nov 28), kept in full, with every part
marked by what happened to it. Results are in `rlbot/docs/RESULTS.md` and the project README; this document only
tracks the plan.

| Mark | Meaning |
| --- | --- |
| **Done** | Built as planned |
| **Revised** | Built, but differently from the plan (the note says how and why) |
| **Dropped** | We chose not to build it (the note says why) |
| **Next step** | Not built yet, and still worth building after the deadline |

## Status at a glance

| Component | Plan | What we built | Status |
| --- | --- | --- | --- |
| Algorithm | PPO + GAE, one agent | PPO + GAE, one agent | **Done** |
| Rules and truncation | Classic rules; truncation bootstrapped | Same; truncation 800 / 1500 / 2000 by board size | **Done** |
| Observation | 32 engineered planes (raw, edge, scalars, tactical, BFS, memory) | 14 planes taken straight from the observation | **Revised** |
| Memory under fog | 8 memory planes carried in the scan | None; the policy is stateless | **Dropped** → **Next step** |
| Bayesian belief | Exact elimination posterior over the enemy general | None | **Dropped** → **Next step** |
| Network | 32×4 pre-norm LayerNorm trunk, global-pooling bias in 2 blocks | 32×4 plain ReLU residual trunk, no normalization, no global pooling in the trunk | **Revised** (global pooling → **Next step**) |
| Policy head | Flat masked softmax, 8 logits per cell + pass | Same, with the plain upstream mask | **Done** (mask simplified) |
| Value head | Mean + max pool → MLP, linear | Same | **Done** |
| Reward | ±1 + exact potential-based shaping, β = 1 | Same principle, simpler Φ (land and army leads, no city term) | **Revised** |
| Rollout | Whole update in one jit, 8 opponent groups | Rollout + GAE in one jit, updates in a Python loop, one opponent setting per run | **Revised** |
| Opponents | Scripted groups → self-play + snapshot pool | Scripted bot, frozen run, or self-play pool with a scripted share | **Revised** |
| Bandit | Thompson sampling over opponents | None; fixed mix | **Dropped** → **Next step** |
| Curriculum | 8×8 → 8–10 (stretch: 10–15), gates + caps | 8×8 → 10–12 → 12–18, wall-clock caps | **Revised** (went further than planned) |
| Ablations | β = 0, memory off, bandit vs uniform | Self-play vs scripted-only instead | **Revised** |
| Compute | CPU, GPU fallback below 5k steps/s | CPU throughout, at 200–1,300 steps/s | **Revised** |

### Why the plan changed

The proposal was written before anything trained. Three things we measured once training started changed the priorities:

1. **The simple version was already strong on small boards.** With only the 14 raw planes and no memory, `s1_hunter`
   beat every scripted bot at ≥ 0.95 on 8×8 fog and ≥ 0.94 zero-shot on 10×10 fog. The memory, belief and tactical
   planes were meant to get us past those bots, and they turned out not to be needed for that.
2. **The real weakness was board size, not fog.** Zero-shot, `s1_hunter`'s score against expander fell from 0.94 at
   10×10 to 0.72 at 15×15. Humans play 18×18 and up. So the remaining time went into the curriculum on larger boards
   instead of into features.
3. **The CPU was about 4× slower than the planned threshold** (1,300 steps/s at 8×8 against the 5k we planned for),
   and only 15 days remained. Every component had to justify its build and test time, and each extra stage of
   training cost hours.

A stateless agent also kept one simple interface (`act(obs, key)`) across training, the arena, the viewers and the
live server, which saved the work of carrying agent state through all of them.

---

# Part 1: The original plan, annotated

## Summary (original)

> We build a **PPO actor-critic with a fully convolutional residual network** (32 channels × 4 blocks to start) fed
> 32 engineered input planes, including memory under fog and an exact Bayesian belief over the enemy general. It trains
> against scripted bots, then by self-play over a snapshot pool chosen by a Thompson-sampling bandit, on a gated
> curriculum from 8×8 to 10×10 under classic rules. Tabular and linear methods are outside this design (decision 1).

| Component | Planned choice | Course topic | Status |
| --- | --- | --- | --- |
| Problem | Classic 1v1, zero-sum POSG; a POMDP against a fixed opponent | MDPs, POMDPs | **Done** |
| Observation | 32 planes: raw 8, edge 1, scalars 7, tactical 5, BFS 3, memory 8 | Feature engineering | **Revised**: 14 raw planes |
| Belief | Elimination posterior over the enemy general, one plane | Bayesian inference | **Dropped** → **Next step** |
| Network | 32×4 pre-norm LayerNorm residual trunk, global pooling, any board size | Function approximation | **Revised**: no LN, no global pooling in the trunk; any board size **Done** |
| Policy head | 8 logits per cell + pass, flat masked softmax | Policy gradient | **Done** |
| Value head | Mean + max pool → MLP, linear output | TD learning | **Done** |
| Reward | ±1 at game end + exact potential-based shaping, β = 1 | Reward shaping (Ng et al. 1999) | **Revised**: different Φ |
| Objective | PPO, GAE λ = 0.95, γ = 0.995, truncation bootstrapped | Policy gradient, TD(λ) | **Done** |
| Opponents | Scripted bots → self-play + snapshot pool, Thompson bandit | Multi-armed bandits | **Revised**: pool built, bandit **Dropped** → **Next step** |
| Curriculum | 8×8 perfect info → 8×8 fog → 8–10 mixed, gates + time caps | — | **Revised**: → 10–12 → 12–18 |

## Problem formulation

> Classic 1v1 generals.io is a two-player, zero-sum, simultaneous-move, partially observable stochastic game. Against a
> fixed opponent (scripted bot or frozen snapshot) it is a POMDP, or an MDP with `perfect_info=True`; in self-play the
> target becomes a policy that is robust against a population.

| Element | Planned | Status |
| --- | --- | --- |
| Rules | Classic: neutral cities, no deathtouch, no built castles | **Done** |
| Observation | Own fogged view; opponent land and army totals visible through fog; fog merges cities and mountains | **Done** |
| Action | 8 per cell (4 directions × all/half) + pass | **Done** |
| Time step | One tick = one move per player | **Done** |
| Reward | +1 win, −1 loss at capture of a general | **Done** |
| Truncation | 800 ticks at 8×8, 1200 at 10×10; bootstrapped in training; draw = ½ in the arena | **Revised**: 1500 at 10–15 and 2000 at 18, since the boards grew. Bootstrapped, draw = ½ **Done** |
| Objective | Score (W + ½D)/N; target: beat Hunter and Harvester with the CI above 0.5 | **Done**: target met on every board size we trained on |

Four properties drove the design:

1. **Not Markov under fog**, so the agent needs memory. **Dropped** → **Next step.** The agent is stateless. It still
   beats the scripted bots, but this is the main gap against humans.
2. **Large, spatial, mostly illegal action space**, so outputs are per cell and masked. **Done.**
3. **Long credit assignment**, so γ = 0.995 plus potential-based shaping. **Done.**
4. **Egocentric**, so one net plays both seats and a self-play game yields two trajectories. One net plays both seats:
   **Done**. Training on both trajectories: **Dropped** → **Next step** (the learner always plays seat 0).

## Observation: 32 input planes

**Revised.** We built 14 planes (`rlbot/net.py:features`): log1p(army)/4; 8 binary planes (generals, cities, mountains,
neutral, owned, opponent, fog, structure in fog); and 5 broadcast scalars (my land / cells, log1p(my army)/6, enemy
land / cells, log1p(enemy army)/6, tick / truncation). **Why:** this was step 1 of the planned build order, it trained
well enough to beat every bot, and the measured weakness then pointed at board size (see *Why the plan changed*).

| Group | Planned planes | Count | Status |
| --- | --- | --- | --- |
| Raw | my army; owned; enemy; neutral; mountain; my general; fog; structure in fog | 8 | **Revised**: the upstream raw planes instead, with one army plane for all owners and the enemy general and cities taken directly from the observation (no memory versions) |
| Board edge | 1 on every array cell, so conv zero padding reads as off-board | 1 | **Dropped**: zero padding already marks the array edge, and mixed board sizes are padded with mountains |
| Scalars | log1p(my land)/5, log1p(enemy land)/5, log1p(my army)/8, log1p(enemy army)/8, ticks to next land bonus, tick parity, game phase min(t/1000, 1) | 7 | **Revised**: 5 scalars; land as a fraction of the board; **t / truncation**, which the plan had rejected because there is no truncation against humans. The land-bonus timer, tick parity and absolute game phase → **Next step** |
| Tactical | can capture per direction; threatened | 5 | **Dropped** → **Next step** |
| BFS | from my general; to the nearest remembered enemy cell; to the enemy general (from the belief) | 3 | **Dropped** → **Next step**: these would also widen what each move can see beyond the conv's 19×19 window |
| Memory | last-seen enemy army; recency; enemy general (sticky); known city (sticky); neutral city garrison; enemy ever seen; my last move's destination; belief P | 8 | **Dropped** → **Next step** |

Planned rules for every plane:

- **Own observation only**, nothing from the true state in the policy. **Done.** (The reward shaping uses the true
  state, but only in the reward.)
- **Fully jittable**, one function used in training, the arena and live play. **Done** (`features(obs, truncation)`).
- **Memory resets** on game end. Not applicable, since there is no memory.
- **Input fixed at 32 planes from day 1**, unbuilt planes zero-filled, so checkpoints load across stages.
  **Revised**: the input is 14 planes. Checkpoints load across all four stages because the input never changed.
  Adding planes later needs a new stem, though its extra input weights can start at zero, which keeps the trained
  behavior.

**Belief over the enemy general.** A boolean plane F marks cells where the general could still be. Each tick, the update
drops obstacles and visible cells without a general, plus cells too far from every visible enemy cell to have been
reached by tick t. It collapses F to one cell once the general is seen. The net gets P = F / ΣF, which is the exact
posterior under a uniform prior with 0/1 likelihoods. **Dropped** → **Next step.** This is the most promising addition:
far spawns, where the agent must search for the general, are its weakest case.

## Network

**Revised.** Built: 3×3 stem → 4 residual blocks `ReLU(x + Conv3×3(ReLU(Conv3×3(x))))` → policy and value heads
(`rlbot/net.py:Net`, 82.6k parameters).

![Planned network (not as built)](arch/network.png)

| Part | Planned | Status |
| --- | --- | --- |
| Input | 32 planes | **Revised**: 14 |
| Stem | 3×3 conv → ReLU, 32 channels | **Done** |
| Trunk | 4 pre-norm residual blocks with LayerNorm, last conv zero-initialized; 2 blocks add a global-pooling bias | **Revised**: 4 plain post-activation blocks, no LayerNorm, no zero-init. Global-pooling bias **Dropped** → **Next step** |
| Final | LayerNorm | **Dropped** |
| Policy head | 1×1 conv → 8 logits per cell; pass logit from the pooled vector; near-zero init; illegal → −1e9 | **Done**, except the near-zero init (default init) |
| Value head | Global mean + max pool → Dense 64 → ReLU → Dense 1, linear | **Done** |

- **LayerNorm over channels, per cell.** **Dropped.** The inputs are already scaled to about [0, 2], and training was
  stable without it: approximate KL stayed around 0.01 in every run.
- **Receptive field: 19×19 window; global pooling and the BFS planes supply the rest.** The window is as planned, but
  neither of the two things meant to supply the rest was built. So on boards larger than 19×19, or from a corner of
  18×18, each move's score can't see the whole board. **Next step:** the global-pooling bias in the trunk.
- **Size.** 32×4 to start, with 48×6 and 64×6 as fallbacks. **Done** at 32×4. Larger nets → **Next step** (GPU).
- **Mixed board sizes padded with mountains.** **Done.**
- **Shared trunk, no asymmetric critic in v1; value explained variance logged as the trigger to revisit it.** Shared
  trunk **Done**. Explained variance was not logged: **Dropped** (value loss is logged instead). Asymmetric critic →
  **Next step**.

## Reward

Planned: ±1 at game end plus exact potential-based shaping with β = 1, which leaves the optimal policy unchanged.

```latex
r'_t = r_t + \beta \left( \gamma \, \Phi(s_{t+1}) - \Phi(s_t) \right), \qquad \Phi(\text{terminal}) = 0
```

Planned potential (|Φ| ≤ 0.5):

```latex
\Phi(o) = 0.2 \, \mathrm{clip}\!\left(\frac{\log(L / L_e)}{\log 2}\right) + 0.2 \, \mathrm{clip}\!\left(\frac{\log(A / A_e)}{\log 2}\right) + 0.1 \, \mathrm{clip}\!\left(\frac{C_{\text{mine}}}{4}\right)
```

**Revised.** Built potential (`rlbot/train.py:potential`, |Φ| ≤ 1), computed from the true state:

```latex
\Phi(s) = \tfrac{1}{2} \cdot \frac{L - L_e}{L + L_e} + \tfrac{1}{2} \cdot \frac{A - A_e}{A + A_e}
```

**Why:** it is simpler, bounded without clipping, and has no hand-tuned weights. The plan itself said its weights were
"unmeasured guesses". The city term was dropped. Cities still pay off through the army term, because owned cities
produce army.

- **Own implementation**, because upstream drops γ and the final-step shaping. **Done**, in `rlbot/train.py` rather
  than a separate `rewards.py`.
- **No visibility in Φ.** **Done**: Φ uses the true state, so scouting is never penalized.
- **Φ kept at truncation.** **Done**: a truncated step bootstraps.
- **No annealing, no per-tick penalty.** **Done.**
- **Ablation: β = 0 at 8×8.** **Dropped** for time. → **Next step**.
- **Tests: Φ(terminal) = 0; shaping summed over a game telescopes exactly.** **Dropped** (not written). → **Next step**.

## Training objective

Planned: the standard PPO loss (clipped surrogate, value MSE, entropy bonus) with GAE. **Done.**

| Planned | Status |
| --- | --- |
| Entropy normalized by log(#legal), c_e = 0.02 | **Revised**: raw entropy, c_e = 0.01. Simpler, and normalization was not needed for stable training. In self-play the entropy kept rising, so the coefficient is a tuning target → **Next step** |
| γ 0.995, λ 0.95, clip 0.2, c_v 0.5 | **Done** |
| Adam, constant lr 3e-4, ε 1e-5, grad clip 0.5; manual drop to 1e-4 if KL > 0.03 | **Done**; the drop was never needed (KL ≈ 0.01) |
| 256 envs × 128 steps, 4 epochs × 8 minibatches, advantages normalized per minibatch | **Done** |
| Masking: illegal → −1e9, NaN-safe entropy | **Done** |
| Mask extras: split only at army ≥ 3; no moves into a structure in fog unless known to be a city | **Dropped**: the plain upstream mask is used. Split and all are duplicates at army 2, and a move into a hidden mountain wastes a tick. Both are small, and the second needs memory |
| Truncation bootstrap from V(s_final), the value of the true final board, stored in a per-env slot | **Revised**: bootstraps from V(o_t), the value one tick before the cut. The plan rejected this for its one-tick bias. With no memory it was much simpler, and over 1,500+ ticks the bias is small |
| Logged per update: approx KL, clip fraction, entropy ratio, explained variance, grad norm | **Revised**: KL, clip fraction, raw entropy, value loss, mean value, win/loss, game length, W/L split by opponent. No explained variance or grad norm |

## Training method

Planned: the whole update (rollout, GAE, PPO epochs) as one jitted function; Python only logs, evaluates,
checkpoints and runs the bandit.

**Revised.** The rollout and GAE are one jit (`collect`). The 4 × 8 minibatch updates are separately jitted steps
called from Python. **Why:** nesting the update loop in `lax.scan` around the conv gradient ran about 15× slower on
CPU XLA.

![Planned data flow (not as built)](arch/data_flow.png)

**Rollout.**

| Planned | Status |
| --- | --- |
| `lax.scan` over 128 steps × 256 vmapped envs | **Done** |
| Memory in the carry | **Dropped** (no memory) |
| 8 static groups of 32 envs, one opponent slot each (scripted via `lax.switch`, snapshot, or self-play) | **Revised**: one opponent setting per run. With self-play on, envs [0, k) play a scripted bot and the rest play the snapshot (`scripted_frac`). **Why:** one setting per run keeps runs comparable, and the scripted share covers the "keep the bots in the mix" goal |
| Half of every group in seat 0, half in seat 1 | **Revised**: the learner always plays seat 0; evaluation in the arena plays both seats. Training on both seats → **Next step** |
| Self-play groups train on both seats' trajectories | **Dropped** → **Next step** (doubles the self-play data) |

**Opponents.**

| Planned | Status |
| --- | --- |
| Phase 1, scripted only: Random 1, Expander 3, Hunter 2, Harvester 2 groups | **Revised**: one scripted bot per run: random in stage 0, hunter in stages 1–3. Hunter ≈ harvester on 8×8 (identical replays), and beating hunter carried over to the other bots |
| Phase 2 at a gate: 50% self-play, 25% snapshot pool, 25% scripted | **Revised**: tested as a separate run (`s2_self12`, 75% snapshot pool + 25% hunter). It lost to the scripted-only run, so the final stage uses 80% hunter + 20% snapshot pool |
| Snapshot every 100 updates into a FIFO pool of 16 stacked slots | **Revised**: a snapshot every 20 iterations into an unbounded Python list. The opponent is the newest with probability `latest_prob` = 0.5, else a uniform older one. Opponents are passed as arguments, so a jit-fixed pool size was not needed |
| Opponent = a frozen trained run | Added beyond the plan: **Done** (`opponent=runs/<name>`, also usable in eval) |

**Bandit opponent selection.** Each opponent is an arm with a Beta posterior on our score, decayed by 0.95 per update.
Thompson sampling fills slots by θ(1 − θ), which prefers opponents near 50%; UCB1 and uniform are the ablations.
**Dropped** → **Next step.** **Why:** it needed the group layout, and the first cut was one opponent per run. The
self-play result (a fixed 75% share did badly, 20% worked) suggests that adaptive opponent selection is exactly what
the self-play phase lacked.

**Curriculum.**

| Stage | Planned | Built | Status |
| --- | --- | --- | --- |
| 0 | 8×8 perfect info, 0–1 cities, T 800; gate: beats Expander; cap 0.5 day | `s0_random`: same boards, vs random, 150 it (gate passed at it75) | **Done** |
| 1 | 8×8 fog, 2–4 cities, T 800; gate: beats Expander and Hunter; cap 1.5 days | `s1_hunter`: same boards, vs hunter, 300 it | **Done** (gate passed) |
| 2 | 8–10 mixed fog, 3–5 cities, T 1200; gate: beats Hunter and Harvester on 10×10 | `s2_hunter12`: 10–12 mixed, 4–7 cities, T 1500, 3 h | **Revised**: stage 1 already passed this gate zero-shot, so we moved up a size |
| 3 (stretch) | 10–15 fog, 5–8 cities, T 1600 | `s3_mix18`: 12–18 mixed, 6–12 cities, T 2000, 7.5 h; the final agent | **Revised**: run, on bigger boards than planned |

Gates plus time caps: **Revised**. Every stage had a wall-clock cap (`hours`). Gates were judged from the eval
between runs instead of being checked automatically.

**Out of scope (planned).** Symmetry augmentation: still **Dropped**, since random maps cover all orientations.
Behavior-cloning warm start from human replays: **Next step** (`paper/validation/gior.py` already decodes them).

## Evaluation and experiments

| Planned | Status |
| --- | --- |
| Stateful agent interface `init_state(obs)` / `act(obs, state, key)` | **Dropped**: no memory to carry, so the upstream stateless `act(obs, key)` is kept. Needed again with memory → **Next step** |
| Every checkpoint through the arena: fixed seeds, both seats, W-D-L, 95% Wilson CI | **Done** |
| During training: every 100 updates, 256 games vs the current gate's bots | **Revised**: every 25–50 iterations, 128–256 games in seat 0 on held-out boards vs several bots and the frozen previous stage. Replays of fixed boards are saved at each eval (added beyond the plan) |
| Final: 1,024 games per bot on 8×8 and 10×10, greedy and sampled | **Revised**: 256 games (128 maps × 2 seats) per bot on 12×12, 15×15 and 18×18, sampled only. Greedy play is available (`NetAgent(greedy=True)`) but wasn't used |
| Head-to-head against the other student's agent | **Next step** (pending) |
| Qualitative replays at early, middle and final checkpoints | **Done** (`runs/<name>/replays/`, `rlbot.replay`) |
| Plot: belief mean \|F\| over time | **Dropped** (no belief) |

| Planned ablation | Status |
| --- | --- |
| β = 0 vs β = 1 | **Dropped** for time → **Next step** |
| Memory off vs on | **Dropped** (no memory) → **Next step** with memory |
| Thompson vs UCB1 vs uniform | **Dropped** (no bandit) → **Next step** with the bandit |
| Self-play vs scripted-only (the plan said it would "come for free") | **Done** as a controlled experiment: `s2_self12` vs `s2_hunter12`, same start, boards and wall-clock time. Scripted-only won 0.668 [0.608, 0.723] |

## Compute and risks

| Planned | Status |
| --- | --- |
| Local M4 Pro CPU primary; JAX picks the backend; backend logged | **Done** (CPU); the commit hash is logged in `meta.json` |
| GPU fallback script (Colab), triggered below 5k steps/s | **Dropped**: throughput was 1,300 steps/s at 8×8, below the trigger, but every stage still fit in 1.5–7.5 h of wall-clock time, and setting up a GPU this close to the deadline cost more than it saved. → **Next step** for larger nets |
| Checkpoint/resume every 100 updates with full state | **Revised**: periodic `model_<iter>.eqx` checkpoints and a final save; runs restart from weights (`--init`), not from optimizer state |
| jax-metal not used | **Done** |
| Added beyond the plan: wall-clock cap (`hours`), unattended train → plot → arena scripts under `caffeinate` | **Done** |

| Planned risk | Outcome |
| --- | --- |
| CPU too slow | Happened (4× below the threshold). Handled with wall-clock caps and a small net, not a GPU |
| PPO collapses or stalls | Didn't happen. KL stayed around 0.01; entropy drifted up in self-play |
| Silent feature or masking bugs | Covered by fewer tests than planned (see below) |
| A stage never passes its gate | Didn't happen; every gate passed |
| Overfits the scripted bots | Unknown until we have results against humans. The self-play share was kept for this reason |
| Not enough time | Happened. The planned cut order was stage 3 → bandit → self-play → ablations. What we actually cut was features, memory, belief, bandit and ablations, and stage 3 was kept |

## Implementation plan

| Planned file | Status |
| --- | --- |
| `config.py`: frozen dataclasses per section, presets, overrides, save/load | **Revised**: one flat frozen `Config`, presets, `key=value` overrides, save/load |
| `env.py`: `Env` module, per-game board-pool offsets, `perfect_info` respected | **Done**, as functions rather than a class |
| `match.py`: the one game loop | **Revised**: merged into `env.py` (`play`, `record`) |
| `agents.py`: stateful `Agent`, `Scripted`, `NetAgent`, `make_agent` | **Revised**: stateless `NetAgent` + `make_agent` (bot names, run dirs, `.eqx` files) |
| `arena.py`, `watch.py`, `play_local.py`, `play_online.py` | **Done** (stateless) |
| `features.py`: memory + 32 planes | **Revised**: `features` in `net.py`, 14 planes |
| `actions.py`: action encoding, mask, sampling | **Revised**: merged into `net.py` |
| `rewards.py`: `Shaping` class | **Revised**: `potential` in `train.py` |
| `nets.py`: `Net(channels, blocks, gpool_blocks)` | **Revised**: `Net(channels, blocks)` in `net.py` |
| `ppo.py`: rollout, GAE, loss, update | **Revised**: merged into `train.py` |
| `opponents.py`: groups, FIFO pool, bandits | **Revised**: the snapshot pool and scripted share in `train.py`; groups and bandits **Dropped** |
| `train.py`: trainer, CLI, run directory, eval, checkpoints, gates | **Done** (no automatic gates) |
| `bench_ppo.py` | **Dropped**: throughput is printed each iteration |
| `scripts/gpu_setup.sh` | **Dropped** (see Compute) |
| `plots.py` | **Done** as `plot.py` |
| Added beyond the plan | `replay.py` (replay files and viewer), `hours` cap, training replays, `runs/eval_by_distance.py` |

![Planned task dependencies](arch/task_dependencies.png)

**Tests.** 15 tests in `tests/rlbot/`: config round trip, distinct boards per game, fog respected, expander beats
random, action decoding matches the mask layout, the net samples legal moves, saved nets load as agents, tiny end-to-end
training runs (reload, replays, frozen opponent, self-play with scripted mix, `hours` cap), and plotting.

| Planned test | Status |
| --- | --- |
| Per-plane hand-built boards, memory, belief soundness over 2,000 games | **Dropped** (planes not built) |
| Action index round trip; NaN-free entropy | Round trip **Done**; NaN test **Dropped** |
| Φ(terminal) = 0; shaping telescopes exactly | **Dropped** → **Next step** |
| Same params on 8×8 and 10×10; zero-init uniform policy | Multi-size **Done** in practice (every stage loads the previous one); zero-init **Dropped** |
| GAE vs a hand-computed example; truncation bootstrap | **Dropped** → **Next step** |
| Bandit posterior decay | **Dropped** (no bandit) |

## Decisions log (original), with outcomes

The original 21 decisions, in review order. "Planned" summarizes the choice; the full reasons and rejected
alternatives are in the original at commit `774313c`.

| # | Decision | Planned | Status | What happened |
| --- | --- | --- | --- | --- |
| 1 | Scope | PPO agent only; tabular and linear methods out | **Done** | One PPO agent. Tabular and linear methods stayed out |
| 2 | Problem setup | Classic rules; 8×8 perfect info → fog → 10×10 → 15×15; truncation bootstrapped; per-config cities and spawn distance | **Done** / **Revised** | Boards went to 18×18; truncation 1500 / 2000 on larger boards |
| 3 | Scalars | 7 scalars incl. land-bonus timer, tick parity, game phase min(t/1000, 1); board-edge plane; no t/T | **Revised** | 5 scalars including t/T; no edge plane. Timer, parity and absolute phase → **Next step** |
| 3b | Tactical planes | Can-capture ×4, threatened ×1 | **Dropped** → **Next step** | Not needed to beat the bots |
| 3c | BFS planes | From my general, to remembered enemy, to belief | **Dropped** → **Next step** | Would also cover the 19×19 receptive-field limit |
| 3d | Raw planes | 8 raw planes; enemy army, cities and general replaced by memory versions | **Revised** | The upstream raw planes, no memory versions |
| 3e | Build order | Input fixed at 32; raw → tactical → BFS → memory → belief | **Revised** | Stopped after step 1 (raw + scalars) |
| 4a | Memory: enemy army | Last-seen army + recency planes | **Dropped** → **Next step** | — |
| 4b | Memory mechanism | Hand-built planes in the scan carry | **Dropped** → **Next step** | — |
| 4c | Memory: structures | Sticky enemy general, known city, neutral garrison | **Dropped** → **Next step** | — |
| 4d | Memory: territory | Enemy ever seen | **Dropped** → **Next step** | — |
| 4e | Memory: last move | One-hot destination of my previous move | **Dropped** → **Next step** | — |
| 4f | Memory: recency | Log age, no τ | **Dropped** → **Next step** | — |
| 4g | Bayesian belief | Exact elimination posterior over the enemy general | **Dropped** → **Next step** | Top candidate: far spawns are the weakest case |
| 4h | Memory plumbing; truncation bootstrap | Per-env memory; V(s_final) in a per-env slot | **Revised** | No memory; bootstrap from V(o_t) |
| 5 | Actions | Flat masked softmax; extra mask rules; normalized entropy; near-zero init | **Done** / **Revised** | Softmax **Done**; upstream mask, raw entropy, default init |
| 6 | Network | 32×4 pre-norm LN trunk, global-pooling bias in 2 blocks | **Revised** | Plain ReLU residual trunk. Global pooling → **Next step** |
| 7 | Value head and critic | Shared trunk, pooled MLP, linear; explained variance logged | **Done** / **Revised** | No explained-variance log. Asymmetric critic → **Next step** |
| 8 | Reward | Own shaping, log-ratio Φ with city term, β = 1; β = 0 ablation | **Revised** | Relative-difference Φ, no city term; no ablation |
| 9 | Algorithm | PPO | **Done** | — |
| 10 | Hyperparameters | As listed; c_e 0.02 on normalized entropy | **Done** / **Revised** | c_e 0.01 on raw entropy |
| 11 | Rollout engineering | One jitted update; 8 opponent groups; seats balanced | **Revised** | Python update loop (15× faster on CPU); one opponent setting per run; learner in seat 0 |
| 12 | Opponents | Scripted groups → 50/25/25 self-play / pool / scripted at a gate; FIFO pool of 16 | **Revised** | 80% hunter + 20% pool in the final stage, after the 75% self-play run lost |
| 13 | Bandit | Thompson sampling with θ(1 − θ) | **Dropped** → **Next step** | Fixed shares instead |
| 14 | Curriculum | Gates + caps, 8×8 → 8–10 (stretch 10–15) | **Revised** | 8×8 → 10–12 → 12–18, caps only |
| 15 | Optional add-ons | Symmetry augmentation and BC out | **Done** (kept out) | BC → **Next step** |
| 16 | Evaluation | Stateful interface; eval every 100 updates; 1,024-game finals; 3 ablations | **Revised** | Stateless; eval every 25–50 iterations; 256-game finals; one experiment (self-play vs scripted) instead of the 3 ablations |
| 17 | Compute | CPU, GPU fallback below 5k steps/s | **Revised** | CPU only at 200–1,300 steps/s, with wall-clock caps |
| 18 | Tasks | Task graph T1–T21; cut order stage 3 → bandit → self-play → ablations | **Revised** | Cut features, memory, belief, bandit and ablations instead; kept stage 3 |
| 19 | Code architecture | Equinox classes throughout; per-section configs; `env.py` the only upstream adapter | **Revised** | Equinox **Done**; plain functions and one flat config; `env.py` is still the only upstream adapter |

---

# Part 2: Next steps

Collected from the marks above, roughly in order of expected value:

1. **Global-pooling bias in the trunk** (decision 6). Each move's score then sees the whole board, fixing the 19×19
   window on 18×18 and larger boards. Small code change; needs retraining.
2. **Bayesian belief over the enemy general** (decision 4g; *course topic: Bayesian inference*). Targets the weakest
   case, far spawns, and works on the live site.
3. **Memory planes** (decisions 4a–4f), with the stateful agent interface (decision 16) through the arena, viewers and
   `play_online`. Ablation: memory carried vs reset every tick.
4. **Tactical and BFS planes and better scalars** (decisions 3, 3b, 3c): can-capture, threatened, BFS distances,
   land-bonus timer, tick parity, absolute game phase instead of t / truncation.
5. **Thompson-sampling opponent selection** (decision 13; *course topic: multi-armed bandits*), replacing the fixed
   self-play share. Ablation: Thompson vs UCB1 vs uniform.
6. **Self-play on both seats** (decision 11): two trajectories per game.
7. **The missing ablation and tests:** β = 0 vs β = 1; the shaping telescoping, GAE and truncation-bootstrap tests.
8. **Behavior-cloning warm start** from human replays (decision 15).
9. **GPU:** larger nets (48×6, 64×6), 20×20+ boards, the asymmetric critic (decision 7).
