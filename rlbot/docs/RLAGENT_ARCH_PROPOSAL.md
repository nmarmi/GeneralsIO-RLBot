# RL Agent Architecture Proposal

As of Nov 28, 2026. Local copy of the Claude Doc [RL Agent Architecture Proposal](https://claude.ai/artifact/MsmYjn5ejPkr4kum8QtjkH); the doc is the editable original.

## Summary

We build a **PPO actor-critic with a fully convolutional residual network** (32 channels × 4 blocks to start) fed 32 engineered input planes, including memory under fog and an exact Bayesian belief over the enemy general. It trains against scripted bots, then by self-play over a snapshot pool chosen by a Thompson-sampling bandit, on a gated curriculum from 8×8 to 10×10 under classic rules. Tabular and linear methods are outside this design (decision 1).

| Component | Choice | Course topic |
| --- | --- | --- |
| Problem | Classic 1v1, zero-sum POSG; a POMDP against a fixed opponent | MDPs, POMDPs |
| Observation | 32 planes: raw 8, edge 1, scalars 7, tactical 5, BFS 3, memory 8 | Feature engineering |
| Belief | Elimination posterior over the enemy general, one plane | Bayesian inference |
| Network | 32×4 pre-norm LayerNorm residual trunk, global pooling, any board size | Function approximation |
| Policy head | 8 logits per cell + pass, flat masked softmax | Policy gradient |
| Value head | Mean + max pool → MLP, linear output | TD learning |
| Reward | ±1 at game end + exact potential-based shaping, β = 1 | Reward shaping (Ng et al. 1999) |
| Objective | PPO, GAE λ = 0.95, γ = 0.995, truncation bootstrapped | Policy gradient, TD(λ) |
| Opponents | Scripted bots → self-play + snapshot pool, Thompson bandit | Multi-armed bandits |
| Curriculum | 8×8 perfect info → 8×8 fog → 8–10 mixed, gates + time caps | — |

Numbers in brackets refer to the Decisions log at the end. Throughput figures are estimates until the first benchmark.

## Problem formulation

Classic 1v1 generals.io is a two-player, zero-sum, simultaneous-move, partially observable stochastic game. Against a fixed opponent (scripted bot or frozen snapshot) it is a POMDP, or an MDP with `perfect_info=True`; in self-play the target becomes a policy that is robust against a population.

| Element | Concretely |
| --- | --- |
| Rules | Classic: neutral cities, no deathtouch, no built castles (2) |
| Observation | Own fogged view; opponent land and army totals are visible through fog; fog merges cities and mountains (`structures_in_fog`) |
| Action | 8 per cell (4 directions × all/half) + pass: 513 at 8×8, 801 at 10×10; typically 5–200 legal (5) |
| Time step | One tick = one move per player (`game.py` step). Generals and cities +1 every 2 ticks (one displayed turn); all land +1 every 50 ticks |
| Reward | +1 win, −1 loss at capture of a general (8) |
| Truncation | 800 ticks at 8×8, 1200 at 10×10. Not terminal for training: the last step bootstraps from V(final position). The arena scores a draw as ½ (2) |
| Horizon | Measured, scripted pairs at 8×8: median game 150–310 ticks; 96–100% of games that end at all end by tick 800 |
| Objective | Maximize the score (W + ½D)/N; target: beat Hunter and Harvester with the CI above 0.5 |

Four properties drive the design:

1. **Not Markov under fog.** A cell seen 10 ticks ago now reads 0, so the agent needs memory (4).
2. **Large, spatial, mostly illegal action space.** Each action belongs to a cell, so outputs are per cell and masked (5).
3. **Long credit assignment.** A win can be 300–800 ticks away, so γ = 0.995 plus potential-based shaping (8, 10).
4. **Egocentric.** Observations are already relative to the player, so one net plays both seats and a self-play game yields two trajectories (11, 12).

## Observation: 32 input planes

The net gets 32 planes computed from our own observation and a memory carry, stacked as (32, H, W) float32 (channels first, as Equinox convolutions expect). Plane count barely costs compute (only the stem conv sees it), so planes are judged by build and test effort. Army values use log1p(army)/5 everywhere.

| Group | Planes | Count | Decision |
| --- | --- | --- | --- |
| Raw | my army; owned; enemy; neutral; mountain; my general; fog; structure in fog | 8 | 3d |
| Board edge | 1 on every array cell, so conv zero padding reads as off-board | 1 | 3 |
| Scalars (broadcast) | log1p(my land)/5, log1p(enemy land)/5, log1p(my army)/8, log1p(enemy army)/8, ticks to next land bonus (50 − t mod 50)/50, tick parity, game phase min(t/1000, 1) | 7 | 3 |
| Tactical | can capture per direction (my army − 1 > visible target army); threatened (a visible adjacent enemy stack can take my cell) | 5 | 3b |
| BFS | from my general; to the nearest remembered enemy cell; to the enemy general (multi-source from belief F). Blocked: visible mountains, structures in fog, known neutral cities. K = 40 steps, distance/40, unreached = 1 | 3 | 3c |
| Memory (scan carry) | last-seen enemy army; recency 1 − log1p(Δt)/log1p(1000); enemy general (sticky); known city (sticky); neutral city garrison; enemy ever seen; my last move’s destination; belief P | 8 | 4a–4g |

Rules for every plane:

- **Own observation only.** Nothing from the true state reaches the policy.
- **Fully jittable.** One function `features(obs, mem) -> (planes, mem’)`, used in training, the arena and live play.
- **Memory resets** on `terminated | truncated`. Memory planes equal their raw versions on visible cells, so “memory off” is the same code with memory reset every tick.
- **Build order** (3e): raw, edge, scalars → tactical → BFS from my general (enough for the perfect-info stage) → memory → belief → the two other BFS planes. The input is fixed at 32 from day 1; unbuilt planes are zeros, so checkpoints load across stages.

**Belief over the enemy general (4g).** A boolean carry plane F marks cells where the general could still be. Each tick: drop mountains, cities and structures in fog; drop visible cells without a general; drop cells whose maximum Manhattan distance to the visible enemy cells exceeds t (the enemy moves one cell per tick from its general; Manhattan ≤ BFS distance, so the test is sound); collapse to the general once seen. The net gets P = F / ΣF. Under a uniform prior with 0/1 likelihoods this is the exact posterior, and the reach rule only loosens with t, so it is applied once at the tick of each sighting.

## Network

One fully convolutional residual network with a per-cell policy head and a pooled value head; its weights do not depend on board size, so the same parameters play 8×8 and 10×10 (6, 7).

![Network architecture](arch/network.png)

| Part | Layers | Output shape |
| --- | --- | --- |
| Input | 32 planes from `features.py` | (H, W, 32) |
| Stem | 3×3 conv → ReLU | (H, W, 32) |
| Trunk | 4 pre-norm residual blocks: x + Conv3×3(ReLU(LN(Conv3×3(ReLU(LN(x)))))), last conv zero-initialized; 2 blocks add a global-pooling bias (mean + max over the board → dense → added to every cell) | (H, W, 32) |
| Final | LayerNorm | (H, W, 32) |
| Policy head | 1×1 conv → 8 logits per cell; pass logit from the pooled vector; both initialized near zero; illegal → −1e9 | H·W·8 + 1 |
| Value head | global mean + max pool → Dense 64 → ReLU → Dense 1, linear | scalar |

- **LayerNorm over channels, per cell.** Independent of batch, board size and padding, so rollout and update behave the same; it absorbs input-scale drift over a game. BatchNorm and GroupNorm were rejected.
- **Receptive field.** Stem + 4 blocks = 9 convs, a 19×19 window; global pooling and the BFS planes supply the rest.
- **Size.** `channels`, `blocks` and `gpool_blocks` are module fields. Start at 32×4; 48×6 and 64×6 are fallbacks. A different size cannot load an old checkpoint, so test 32×4 early.
- **Mixed board sizes** are padded with mountains by the env; padding is masked in the policy and reads as mountains in the value pool.
- **Shared trunk.** No asymmetric critic in v1; value explained variance is logged every update and is the trigger to revisit it under fog.

## Reward

The true reward is ±1 at game end. We add exact potential-based shaping with a constant weight β = 1, which by Ng, Harada and Russell (1999) leaves the optimal policy unchanged (8).

```latex
r'_t = r_t + \beta \left( \gamma \, \Phi(s_{t+1}) - \Phi(s_t) \right), \qquad \Phi(\text{terminal}) = 0
```

```latex
\Phi(o) = 0.2 \, \mathrm{clip}\!\left(\frac{\log(L / L_e)}{\log 2}\right) + 0.2 \, \mathrm{clip}\!\left(\frac{\log(A / A_e)}{\log 2}\right) + 0.1 \, \mathrm{clip}\!\left(\frac{C_{\text{mine}}}{4}\right)
```

L and A are land and army totals (both visible through fog), C\_mine is the number of cities I own, and clip limits each term to \[−1, 1\], so |Φ| ≤ 0.5.

- **Own implementation** in `rlbot/rewards.py`. Upstream `ratio_reward_fn` and `composite_reward_fn` drop γ and skip the shaping on the final step, which voids policy invariance.
- **No visibility in Φ.** A term on visible enemy cities would drop when we scout one, penalizing scouting; the city term counts only my cities.
- **Truncation.** Φ is kept (not zeroed) at a truncation, since that step bootstraps.
- **No annealing, no per-tick penalty.** Exact shaping is already invariant; annealing would make critic targets non-stationary. γ < 1 already prefers fast wins.
- **Weights are unmeasured guesses**; the army term partly fights the land and city terms, since capturing costs troops.
- **Ablation:** β = 0 at 8×8.
- **Tests:** Φ(terminal) = 0; the shaping summed over a finished game equals the telescoped γ^T·Φ\_T − Φ\_0 exactly.

## Training objective

We minimize the standard PPO loss: a clipped policy-gradient surrogate, a value regression and an entropy bonus, with advantages from GAE.

```latex
L(\theta) = -\,\mathbb{E}_t\!\left[\min\!\big(\rho_t \hat A_t,\ \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\right] + c_v\,\mathbb{E}_t\!\left[(V_\theta(o_t) - \hat R_t)^2\right] - c_e\,\mathbb{E}_t\!\left[\mathcal{H}(\pi_\theta(\cdot\mid o_t))\right]
```

```latex
\rho_t = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{old}}(a_t \mid o_t)}, \qquad \hat A_t = \sum_{k \ge 0} (\gamma\lambda)^k \delta_{t+k}, \qquad \delta_t = r'_t + \gamma V(o_{t+1}) - V(o_t), \qquad \hat R_t = \hat A_t + V(o_t)
```

**Why PPO over DQN for the deep stage.** The action space is large and mostly masked, and self-play makes the environment non-stationary. On-policy actor-critic copes with both: it never trains on stale games against old opponents, which a replay buffer would hold (a fixed-size JAX buffer could stay inside `jax.jit`, so the obstacle is staleness, not engineering). The critic is itself TD(λ) learning, which links back to the course.

**Masking (5).** Illegal logits are set to −1e9 (not −∞) in sampling and in the loss, and the entropy is computed as where(mask, p·log p, 0), so a mostly-illegal state cannot produce NaN. The mask is upstream’s valid-move mask plus two rules: half-army moves only where army ≥ 3 (at army 2 “all” and “half” both move 1 troop), and no moves into a structure in fog unless memory knows it is a city. The entropy is divided by log(#legal), so c\_e means the same in the opening (\~5 legal moves) and late game (100+).

**Truncation bootstrap (2, 4h).** When the time limit cuts a game, the last step’s advantage uses γ·V(s\_final). The env has already auto-reset, so the final planes are rebuilt from `timestep.last_state` with the pre-reset memory, stored in a per-env slot (at most one truncation per env per 128-step rollout, since T ≥ 800) and valued in one batched pass after the rollout.

| Hyperparameter | Value | Reason |
| --- | --- | --- |
| γ | 0.995 | Effective horizon \~200 ticks, close to an 8×8 game; revisit 0.997 at 15×15 |
| GAE λ | 0.95 | Standard |
| Clip ε | 0.2 | PPO default |
| c\_v | 0.5 | Plain MSE value loss, no value clipping (Andrychowicz et al. 2021) |
| c\_e | 0.02 on normalized entropy | 0.01 normalized would be \~0.002–0.005 raw, below the usual default |
| Optimizer | Adam, constant lr 3e-4, ε 1e-5, grad clip 0.5 | Stages end at gates, so no known run length for a decay; drop to 1e-4 by hand if approx KL stays > 0.03 |
| Batch | 256 envs × 128 steps = 32,768 samples |  |
| Epochs × minibatches | 4 × 8 | The update is \~85% of compute (estimate); cut to 2 epochs if throughput demands |
| Advantage | Normalized per minibatch | Standard |

Logged every update: approximate KL, clip fraction, entropy / log(#legal), value explained variance, gradient norm.

## Training method

The whole update (rollout, GAE, PPO epochs) is one jitted function, `update(train_state, carry, opp_params, key) -> (train_state, carry, metrics)`; the Python outer loop only logs, evaluates, checkpoints and runs the bandit (11).

![Data flow](arch/data_flow.png)

Each tick runs down the left column and loops back to the env; once per 128 ticks the buffer flows up the right column into new params. Python only steers between updates.

**Rollout.** `lax.scan` over 128 steps of 256 vmapped envs. The carry holds env states, every agent’s memory and the RNG key. Envs are split into 8 static groups of 32, one opponent slot each: a scripted bot (a per-group scalar index run with `lax.switch`, so only that branch executes), a snapshot (a dynamic index into the stacked pool params) or self-play (the learner plays both seats; both trajectories are trained on). Half of every group plays seat 0, half seat 1, which balances the tick-parity move priority. Rollout planes are stored as float32 (\~270 MB at 8×8, \~940 MB at 15×15).

**Opponents (12).**

1. **Phase 1, scripted only:** Random 1, Expander 3, Hunter 2, Harvester 2 groups.
2. **Phase 2**, once the agent beats Expander and Hunter (CI > 0.5) on 8×8 fog: 4 self-play, 2 snapshot-pool, 2 scripted groups (50/25/25).
3. **Snapshots** every 100 updates (\~5 min at 10k steps/s, estimate) into a FIFO pool of at most 16 stacked slots with a validity mask.

**Bandit opponent selection (13).** Each scripted bot and valid snapshot is an arm with a Beta(α, β) posterior on our score: α += wins + ½ draws, β += losses + ½ draws, both × 0.95 each update; new arms start at Beta(1, 1). Thompson sampling draws θ per arm and fills slots by θ(1 − θ), preferring opponents near 50%, where games teach the most (the PFSP variance weighting); “hardest first” would fill every slot with bots we cannot yet beat. In phase 2 the bandit fills the 2 scripted and 2 pool groups; in phase 1 it fills the 8 scripted groups once the loop is debugged. Ablation: Thompson vs UCB1 vs uniform.

**Curriculum (14).** Each stage starts from the previous weights and moves on at a gate (CI > 0.5, 256 games) or at its time cap, whichever comes first; a missed gate is recorded.

| Stage | Boards | Cities | Truncation | Gate | Cap |
| --- | --- | --- | --- | --- | --- |
| 0 | 8×8, perfect info | 0–1 | 800 | beats Expander | 0.5 day |
| 1 | 8×8, fog | 2–4 | 800 | beats Expander and Hunter (also the self-play gate) | 1.5 days |
| 2 | 8–10 × 8–10, fog, every shape equally often, padded to 10 | 3–5 | 1200 | beats Hunter and Harvester on 10×10 | until the freeze |
| 3 (stretch) | 10–15, fog | 5–8 | 1600 (unmeasured) | beats Hunter and Harvester on 15×15 | only if stage 2 passes early |

Generals spawn at least 6 steps apart. Every config sets its own city count; the env default of 9–11 does not scale with board size.

**Out of scope (15).** Symmetry augmentation (random maps already cover all orientations) and a behavior-cloning warm start from human replays (a post-deadline candidate).

## Evaluation and experiments

Every checkpoint is evaluated with `rlbot.arena`: fixed eval seeds, every map from both seats, W-D-L and score with a 95% Wilson CI (16).

- **Stateful agents.** The arena’s agents are stateless today (`act(obs, key)`), but ours needs its memory carry. The interface becomes `init_state(obs)` and `act(obs, state, key) -> (action, state)`; scripted bots are wrapped with an empty state, and the arena, `watch`, `play_local` and `play_online` carry agent state.
- **During training.** Every 100 updates: 128 maps × 2 seats = 256 games against the current gate’s bots, sampled play (CI half-width \~±0.06 at a 50% score). A full 4-bot eval at each stage end.
- **Final numbers.** 512 maps × 2 seats = 1,024 games against each scripted bot on 8×8 and 10×10 (15×15 if stage 3 runs), greedy and sampled, into `RESULTS.md`. Head-to-head against the other student’s agent once its interface is known.
- **Qualitative.** Replays at early, middle and final checkpoints: early expansion, city timing, general defence. The belief’s mean |F| over time is a writeup plot.

| Ablation, in priority order | Compare | Setting |
| --- | --- | --- |
| Does shaping help? | β = 0 vs β = 1 | 8×8, equal env steps |
| Does memory matter under fog? | memory reset every tick vs carried | 8×8 fog |
| Does the bandit help? | Thompson vs uniform (UCB1 if time) | phase 2 |

Self-play vs scripted-only comes for free from the phase-1 and phase-2 checkpoints. Raw vs enhanced features, depth, and log age vs a scheduled τ were dropped for time.

## Compute and risks

Training runs locally on the M4 Pro CPU (17). The network and the PPO update, not the simulator, set the pace; no full-PPO number exists until the first benchmark.

- **Backend.** No device branches: JAX picks the GPU when `jax[cuda12]` is installed, else the CPU. `train.py` logs `jax.default_backend()` and `jax.devices()` into the run config; `JAX_PLATFORMS=cpu` forces CPU. jax-metal is not used (latest release 0.1.1 predates our JAX 0.12).
- **GPU fallback.** A script that installs `jax[cuda12]`, clones the repo and runs `train.py` with resume, prepared early, Colab by default. Trigger: under 5k agent steps/s at the first benchmark, or stage 0 missing its cap because of throughput.
- **Checkpoint/resume** every 100 updates: params, optimizer state, opponent pool, bandit state, RNG key.

| Risk | Mitigation |
| --- | --- |
| CPU too slow | Benchmark right after the update exists; 2 epochs before a smaller net; GPU fallback |
| PPO collapses or stalls | Zero-init policy head; normalized entropy; per-update KL, clip fraction, entropy ratio, explained variance |
| Silent feature or masking bugs | Hand-built-board tests per plane; belief soundness test; truncation-bootstrap test; replays early |
| A stage never passes its gate | Time cap per stage, the miss is recorded |
| Overfits the scripted bots | Self-play phase with 25% scripted opponents kept |
| Not enough time | Cut order: stage 3 → bandit → self-play → ablations |

**Open questions.** How the other student’s agent plays ours (board size, rules, interface). Stage 3 truncation and city counts are unmeasured.

## Implementation plan

All our code goes in `rlbot/`, tests in `tests/rlbot/`; `generals/` stays untouched. Each task lands with its tests passing before anything that depends on it starts.

| File | Contents | Tasks |
| --- | --- | --- |
| `rlbot/config.py` | Frozen dataclasses per section (`EnvCfg` now; features, net, ppo, ... as their tasks land), `PRESETS` (stage0–2, 10x10), `--set key=value` overrides, save/load of `runs/<name>/config.json` | done |
| `rlbot/env.py` | `Env` (`eqx.Module`): builds the upstream env from `EnvCfg`, n games batched, each game resets into its own stretch of the board pool, observations respect `perfect_info`; the only module that touches the upstream env | done |
| `rlbot/match.py` | `Match` (`eqx.Module`): the one game loop; `step` = one tick for both seats with per-game agent state reset on game end; `play` for evaluation; the PPO rollout scans `step` too | done |
| `rlbot/agents.py` | `Agent` base class (`eqx.Module`): `init_state(obs)` / `act(obs, state, key) -> (action, state)`; `Scripted` wrapper; `NetAgent(net, features, greedy)` with `load(run_dir)`; `make_agent(name)` registry, later with `ckpt:runs/<run>/<step>` names | T4 (scripted part done) |
| `rlbot/arena.py`, `watch.py`, `play_local.py`, `play_online.py` | Carry agent state through games (all four ported) | done |
| `rlbot/features.py` | `Memory` (`eqx.Module`, all carry planes + belief F + last move); `Features` class: `init_memory(obs)`, `__call__(obs, mem) -> (planes, mem’)`, one method per plane group, plane-index constants (32 fixed) | T1, T10–T12 |
| `rlbot/actions.py` | `Actions` class: flat index ↔ `[pass, row, col, dir, split]`; `legal_mask(obs, mem)` (upstream mask + split only where army ≥ 3 + no moves into unknown structures); masked logits (−1e9), sample, log-prob, normalized entropy | T5 |
| `rlbot/rewards.py` | `Shaping` class (weights from config): `potential(obs)`, `reward(prev_obs, obs, outcome, terminated, truncated)` | T2 |
| `rlbot/nets.py` | Equinox `Net(channels=32, blocks=4, gpool_blocks=(1, 3))` → (logits (8, H, W), pass logit, value) | T3 |
| `rlbot/ppo.py` | `Transition` / `Rollout` pytrees, rollout over `Match.step`, `gae(...)` with the per-env truncation slot, `ppo_loss(...)`, jitted `update` | T6 |
| `rlbot/opponents.py` | `OpponentPool` class: group layout (8 × 32, seats split), scripted index via `lax.switch`, stacked FIFO snapshot pool (16 slots + mask), self-play groups; `Bandit` classes (numpy: Thompson + θ(1 − θ), UCB1, uniform) | T14, T15 |
| `rlbot/train.py` | `Trainer` class + CLI (`train.py stage1 --name x --set ppo.epochs=2`), run directory `runs/<name>/` with config, seed, commit hash and JAX backend, eval every 100 updates, TensorBoard + `metrics.jsonl`, checkpoint/resume, stage gates and caps | T7 |
| `rlbot/bench_ppo.py` | Throughput benchmark of rollout and full update | T8 |
| `scripts/gpu_setup.sh` | Install `jax[cuda12]`, clone, `train.py --resume` | T18 |
| `rlbot/plots.py` | Learning curves and eval tables from `runs/` | T19 |

![Task dependencies](arch/task_dependencies.png)

T1–T4 have no dependencies on each other. Memory, belief and the opponent pool are built while earlier stages train; the dashed edge marks the optional bandit. If time runs short, cut in this order: stage 3, bandit, self-play, ablations.

**Tests, per file:**

- `features.py`: hand-built 5×5 boards with known answers for every plane (can-capture at army 12 vs 11, threatened cell, BFS around a mountain wall, unreached = 1); memory keeps fogged values and overwrites visible ones; recency of a never-seen cell = 0; memory resets on episode end; belief: tick-0 off-by-one, and over ≥ 2,000 simulated scripted games the true general is never eliminated.
- `actions.py`: index round trip for every action; split masked at army 2, legal at 3; unknown structure masked, remembered city legal; no NaN in entropy with one legal move; normalized entropy = 1 for a uniform policy.
- `rewards.py`: Φ(terminal) = 0; summed shaping over a finished game equals γ^T·Φ\_T − Φ\_0; Φ unchanged when an enemy city comes into view.
- `nets.py`: same params run on 8×8 and 10×10; initial policy is uniform over legal moves (zero-init head); value is finite on an all-zero input.
- `agents.py` / arena: wrapped scripted bots reproduce the current `RESULTS.md` numbers within the CI.
- `ppo.py`: GAE matches a hand-computed 5-step example, with and without termination and truncation; a forced truncation’s bootstrap equals V on the true final board; PPO loss is 0-gradient for the policy when the ratio is 1 and advantages are 0.
- `opponents.py`: switching a group’s scripted index does not recompile; pool FIFO and mask; bandit posteriors decay and favour \~50% arms.

**First benchmark (T8).** 8×8, net 32×4, 256 envs × 128 steps, phase-1 scripted mix. After a warm-up compile, time 5 updates and report agent steps/s for the rollout alone and for the full update (2 and 4 epochs). ≥ 5k steps/s keeps training on the CPU; below that, the GPU fallback.

**First training run (T9, stage 0).**

| Setting | Value |
| --- | --- |
| Env | 8×8, `perfect_info=True`, 0–1 cities, default mountain density, generals ≥ 6 apart, truncation 800 |
| Net | 32 channels × 4 blocks, global pooling in blocks 2 and 4 |
| PPO | Decision 10 values; 256 envs × 128 steps; 4 × 8 |
| Reward | ±1 + shaping, β = 1 |
| Opponents | Fixed groups: Random 1, Expander 3, Hunter 2, Harvester 2 |
| Eval | Every 100 updates, 256 sampled games vs Expander |
| Gate | Beats Expander with the CI above 0.5; cap 0.5 day |
| Health checks | Beats Random > 90% early; entropy ratio falls gradually, not to \~0; value explained variance rises above 0 |

## Decisions

Settled in the design review that started on 2026-11-16. One row per decision, in review order.

| # | Decision | Choice | Reason | Rejected |
| --- | --- | --- | --- | --- |
| 1 | Scope | PPO self-play agent is the whole scope of this design. Tabular tracks and linear SARSA are out of it: later, or Devyn's. | 15 days to Dec 1; PPO is the only route to beating Hunter, Harvester and humans on real maps. | Doing all four methods in parallel; PPO plus a 2-day tabular script; linear SARSA as its own deliverable |
| 2 | Problem setup | Classic rules. 8×8 perfect info, 0–1 cities, as a 1–2 day debug stage; then 8×8 fog with 2–4 cities → 10×10 → 15×15, small boards mixed in through the variable-size env. Truncation is not terminal: training bootstraps from V(last\_state) (revised in decision 3, so no t/T plane; a game-phase plane min(t/1000, 1) instead). Arena still scores a draw as ½. Truncation 800 at 8×8 and 1200 at 10×10 (measured 2026-11-16 with T=1500: 96–100% of scripted games that end at all end by T=800 on 8×8; Hunter vs Harvester still draws 26–37% at 1500); general spawn distance ≥6 on 8×8, ≥8 on 10×10 (our choice); draw rate tracked as a metric. Every config sets its own city count (the default 9–11 does not scale). | At 6×6 the generals nearly touch and fog hides little; perfect info only proves the loop learns. | 6×6 start; perfect info as a tuned curriculum stage; scoring land/army at truncation; timeout as terminal with draw = 0 and a t/T plane (no T exists against humans) |
| 3 | Observation (partial) | Scalars: log1p of my land, enemy land, my army, enemy army (fixed divisors), ticks to next land bonus, tick parity, game phase min(t/1000, 1). Board-edge plane kept. Other groups: see 3b–3e. | Absolute totals keep the scale that ratios lose (ratios stay linear in the logs); phase works against humans, where no T exists; board edge is one line. | Land/army ratios only; t/T plane |
| 4a | Memory: enemy army | Two separate planes. Last-seen enemy army: log1p(army) on visible enemy cells, 0 on visible other cells, kept unchanged in fog. Recency: exp(−(t − t\_seen)/τ) per cell. | Stale “ghost” stacks stay in the army plane; recency lets the net discount them, and keeping them apart separates small-and-recent from big-and-old. | One plane of army × recency |
| 4b | Memory mechanism | Hand-built memory planes in the lax.scan carry, fixed update rules, reset on episode end. | Just extra inputs to PPO: no change to minibatching or loss, testable on hand-built boards, fits the deadline. | ConvGRU trunk (2–3× compute, BPTT; post-deadline at most); frame stacking (spans 2 turns, memory needs 50–500 ticks) |
| 4c | Memory: sticky structures | Three planes. Enemy general: binary, set once seen. Known city: binary, set once seen. Neutral city garrison: log1p(army) of visible neutral cities, kept in fog, 0 once the city is no longer neutral. | Positions never move; fog merges cities with mountains; neutral cities do not produce (game.py), so a garrison lowered by a failed attack is exact information at \~0.2% extra compute. | No garrison memory (loses the cheap-city signal after a failed attack) |
| 4d | Memory: enemy territory | Last-seen owner cut. Enemy ever seen kept: binary, sticky OR of opponent\_cells. | Enemy cells always hold ≥1 army, so 4a’s army plane already encodes last-seen owner; ever-seen records where the enemy has been, pointing toward its general until the belief plane exists. | Keep both (redundant plane); cut both (relies on a belief plane not built yet) |
| 4e | Memory: my last move | One plane: one-hot at the destination cell of my previous action, all zeros after a pass; reset on episode end; snapshot opponents and play\_online keep their own. | Marks which stack is being moved, so the policy can continue an attack instead of oscillating A→B→A; watch replays for over-reliance. | Source + destination (2 planes); no last-move plane |
| 4f | Memory: recency | Log age, no τ: recency = 1 − log1p(Δt)/log1p(1000), clipped to \[0, 1\], 0 if never seen. Stage dependence is left to the net (log age × game-phase plane). | Each player moves one cell per tick (game.py step; production is every 2 ticks = one displayed turn), so moving stacks go stale in 5–20 ticks while garrisons last hundreds; log age resolves both with nothing to tune. | exp(−Δt/τ) with one τ; two planes at τ = 10 and 200; hand-scheduled τ(t) (kept as a possible ablation) |
| 4g | Bayesian belief: enemy general | Boolean carry plane F (general still possible), uniform prior, 0/1 likelihoods. Reset: all cells not mountain, padding or mine. Each tick: (1) drop mountains, cities, structures in fog; (2) drop visible cells without a general; (3) reach: drop cells whose max Manhattan distance to visible enemy cells exceeds t (O(H·W) via rotated coordinates); (4) collapse to the general once seen. Net gets P = F/ΣF. Built with the memory planes, on from the first fog stage. Tests: tick-0 off-by-one; true general never eliminated over thousands of simulated games; mean \|F\| over time. | Exact Bayes under a stated model (course tie-in), sound because Manhattan ≤ BFS distance, incremental since reach only loosens with t, nothing to tune, holds on the live site. Valid for 1v1 classic only. | Soft exp(−d/σ) heuristic; elimination plus a soft prior (possible ablation); no belief, enemy-ever-seen only; building it only after fog training works |
| 4h | Memory plumbing and truncation bootstrap | Memory resets on terminated \| truncated; each learning or snapshot opponent keeps its own memory; play\_online and play\_local use the same features.update. V(s\_final) for a cut-off game: store that env’s final planes (from timestep.last\_state + pre-reset memory) in a per-env slot, one batched value pass after the 128-step rollout. Test: forced truncation, stored bootstrap equals V on the true final board. | env.step returns the next game’s observation (env.py:389–391); under vmap a per-step conditional would double rollout cost; T ≥ 800 > 128 steps means at most one truncation per env per rollout, so one slot is exact. | Reuse V(s\_prev) (one-tick bias); compute V(s\_final) every step (\~2× rollout cost) |
| 3b | Observation: tactical planes | Can capture per direction (4): my army − 1 > visible target army. Threatened (1): my cell an adjacent visible enemy stack can capture. Legal-per-direction and frontier cut. Half-army capture planes deferred to decision 5. | Exact army comparisons are non-linear in log1p planes and decide attacks and general defence; legal and frontier are one conv layer away from the raw planes. | All 9 proposed planes; can-capture against remembered (fogged) armies |
| 3c | Observation: BFS planes | Three planes: from my general; to the nearest remembered enemy cell (4a army > 0); to the enemy general as multi-source BFS from belief F (4g). Blocked: visible mountains, structures in fog, known neutral cities; unknown fog passable. Fixed fori\_loop K = 40, value = distance/40 clipped to \[0, 1\], unreached = 1. | Gives global walking distance the conv receptive field lacks; F-based BFS is a sound lower bound and exact once seen; K = 40 covers 18–23 maps for human play, under 1% of compute (estimate). | Only from-my-general; Manhattan distances; BFS from posterior argmax or centroid; divide by 30 |
| 3d | Observation: raw planes | 8 raw planes: my army log1p/5, owned, enemy, neutral, mountain, my general, fog, structure in fog. Enemy army, neutral army, enemy general and the 3 city planes are replaced by their memory versions (4a, 4c). All 32 planes stacked as (32, H, W) float32, channels first (Equinox), into a 3×3 stem conv. Same log1p/5 army scale in 4a and 4c. | Memory planes equal the raw ones on visible cells, so the duplicates add only code; “memory off” ablation = reset memory every tick, no second feature set. | All 14 proposed raw planes; dropping the owned mask too |
| 3e | Observation: build order | Input fixed at 32 planes from day 1, unbuilt planes zero-filled. (1) raw + edge + scalars, (2) tactical, (3) BFS from my general → first training run on 8×8 perfect info; then (4) memory planes, (5) belief, (6) the two remaining BFS planes for the fog stages. Tests per step before the next. | Under perfect info memory equals raw, so the PPO loop (biggest risk) can start training \~2 days earlier, and checkpoints load across stages unchanged. | All 32 planes before any training; raw-only first run (input size changes, breaks checkpoints) |
| 5 | Action parameterization | Flat masked softmax: 8 logits per cell (4 directions × all/half) as an (H, W, 8) plane + 1 pass logit. Mask = upstream valid-move mask, plus split only where army ≥ 3, plus no moves into a structure in fog unless 4c knows it is a city; pass always legal. Entropy divided by log(#legal). Fixes: policy layer and pass logit initialized near zero (uniform start); log entropy/log(#legal) every update; illegal logits −1e9 and entropy via where(mask, p·log p, 0), with a NaN unit test. Half-army can-capture planes skipped. | Masked actions get zero probability and zero gradient, so the effective size is #legal (\~5–200); army = 2 makes all and half identical (game.py); upstream mask lets moves into hidden mountains waste a tick. | Drop split (4 per cell); autoregressive cell → direction → split head; fixed unnormalized entropy coefficient |
| 6 | Network | Built with Equinox (decision 19). Start at 32 channels × 4 blocks; channels, blocks and gpool\_blocks are module fields, so larger nets are a config change. 3×3 stem, pre-norm residual blocks x + Conv(ReLU(LN(Conv(ReLU(LN(x)))))) with LayerNorm over channels per cell and the last conv zero-initialized; KataGo-style global-pooling bias (mean + max → dense → per-cell bias) in 2 blocks; final LN before the heads. No dilation. Mixed sizes padded with mountains. | Per-cell LN is independent of batch, board size and padding, so rollout and update behave the same and input-scale drift over a game is absorbed; global pooling gives true global context on any board. Switching size means retraining, so test 32×4 early on 8×8. | No normalization; BatchNorm; GroupNorm; a dilated block; picking the size by benchmark first (48×6, 64×6 kept as fallbacks) |
| 7 | Value head and critic | Shared trunk. Value head: global mean + max pool → Dense 64 → ReLU → Dense 1, linear output (no tanh). Asymmetric full-state critic deferred; value explained variance logged every update and used as the trigger to revisit it under fog. | Shaped returns can reach about ±1.5–2, which tanh clips and saturates on decisive positions; shared trunk keeps 1× compute at 32×4; the asymmetric critic adds nothing on the perfect-info first stage. | tanh output; separate value trunk (2× compute); asymmetric critic in v1 (\~1.5× compute, second feature path) |
| 8 | Reward | Own rlbot/rewards.py: r = R\_end + β(γΦ(s′) − Φ(s)), R\_end = ±1 on win/loss, Φ(terminal) = 0, Φ kept at truncation (bootstrapped). Φ = 0.2·clip(log(L/L\_e)/log 2) + 0.2·clip(log(A/A\_e)/log 2) + 0.1·clip(C\_mine/4). Constant β = 1, no annealing, no per-tick penalty. Ablation: β = 0 at 8×8. Tests: Φ(terminal) = 0; summed shaping over a game equals the telescoped γ^T·Φ\_T − Φ\_0. | Upstream drops γ and the final-step shaping (rewards.py), voiding policy invariance; a visible-enemy-city term would penalize scouting; exact shaping is already invariant, so annealing only adds non-stationary critic targets; γ < 1 already prefers fast wins. | Upstream ratio/composite reward functions; annealing β to 0 or to a floor; per-tick penalty; city term on visible enemy cities |
| 9 | Algorithm | PPO. Doc corrected: a replay buffer can stay inside jit; the argument against DQN is stale self-play targets, not engineering. | On-policy data never goes stale against changing opponents, native masked softmax, one jitted update, GAE critic = TD(λ) for the course link. | DQN with spatial Q-head (stale replay, max-overestimation over 500+ actions); A2C (one pass per sample); IMPALA/V-trace (built for async multi-machine actors); AlphaZero-style MCTS (simultaneous moves and fog, too costly on CPU) |
| 10 | Objective and hyperparameters | γ 0.995, GAE λ 0.95, clip 0.2, c\_v 0.5, c\_e 0.02 on normalized entropy, Adam constant lr 3e-4 (manual drop to 1e-4 if approx KL stays > 0.03), Adam ε 1e-5, grad clip 0.5, 256 envs × 128 steps, 4 epochs × 8 minibatches (cut to 2 epochs if throughput demands), advantages normalized per minibatch, plain MSE value loss. Logged per update: approx KL, clip fraction, entropy ratio, value explained variance, grad norm. | Normalizing entropy by log(#legal) shrinks c\_e 0.01 to \~0.002–0.005 raw; stages end at gates, so no known run length for decay; the update is \~85% of compute (estimate), so epochs are the throughput knob; value clipping does not help (Andrychowicz et al. 2021). | c\_e 0.01; linear lr decay; value clipping; γ 0.999 (revisit 0.997 at 15×15); 512-step rollouts |
| 11 | Rollout engineering | One jitted update(train\_state, carry, opp\_params, key) → (train\_state, carry, metrics): lax.scan 128 steps × 256 vmapped envs, GAE, PPO epochs; Python only logs and checkpoints (params + optimizer state). Envs split into static groups (e.g. 4 × 64), one opponent slot each: scripted bot (per-group scalar index via lax.switch, no recompile; revised in 13), snapshot (params as argument, no recompile) or self-play (both seats from the learner, both trained on). Half of every group in seat 0, half in seat 1. Rollout planes stored float32 (\~270 MB at 8×8, \~940 MB at 15×15); bfloat16 or recompute from obs if memory gets tight. | vmap cannot call different agents per env and lax.switch under vmap runs every branch; move priority alternates with tick parity (game.py:447), so seats are balanced per group; memory fits in 24 GB. | Run every opponent on every env and select (K× cost); a separate jitted rollout per opponent called from Python (fallback only) |
| 12 | Opponents | 8 groups × 32 envs. Phase 1, scripted only: Random 1, Expander 3, Hunter 2, Harvester 2 groups. Phase 2 starts at a gate (beats Expander and Hunter with CI > 0.5 on 8×8 fog): 4 self-play, 2 snapshot pool, 2 scripted (50/25/25). Snapshot every 100 updates into a FIFO pool of at most 16 stacked slots with a validity mask. | Group-sized mix steps need 8 groups; \~3 s per update (estimate) makes every-50 snapshots \~20/hour; jit needs a fixed pool size; self-play is the cheapest per sample; self-play between two weak players before the gate teaches little. | 50/30/20 with 4 groups (not expressible); snapshot every 50 updates; self-play from day 1; scripted only |
| 13 | Bandit opponent selection | Thompson sampling, one Beta(α, β) per arm (scripted bots, valid snapshots); α += wins + ½ draws, β += losses + ½ draws; α, β × 0.95 each update; new arms Beta(1, 1). Draw θ per arm, pick by θ(1 − θ). Phase 2: fills the 2 scripted and 2 pool groups; self-play groups fixed. Phase 1: fixed weights while debugging, then the bandit fills the 8 scripted groups. Runs in the Python outer loop. Group opponents are dynamic scalar indices (lax.switch / index into stacked params). Ablation: Thompson vs UCB1 vs uniform. | Hardest-first would fill every slot with Hunter/Harvester while they win \~100%, so nothing is learned; θ(1 − θ) targets \~50% opponents (PFSP variance weighting); decay tracks a changing policy; a scalar switch index runs only its branch, so reassigning costs no recompile. | Prefer arms we lose to / (1 − p)²; UCB1 as main method; uniform selection |
| 14 | Curriculum | Gate (CI > 0.5, 256 games) plus time cap per stage; at the cap move on and record the miss. Stage 0: 8×8 perfect info, 0–1 cities, T 800, gate beats Expander, cap 0.5 day. Stage 1: 8×8 fog, 2–4 cities, T 800, gate beats Expander and Hunter (= self-play gate), cap 1.5 days. Stage 2: 8–10 × 8–10 fog (variable-size env, every shape equally often, padded to 10), 3–5 cities, T 1200, gate beats Hunter and Harvester on 10×10, until the freeze. Stage 3 (stretch): 10–15 fog, 5–8 cities, T 1600 (unmeasured). Spawn distance ≥ 6. | The variable-size env draws all H×W combos uniformly (no “20% small”), which keeps small boards in the mix and adds rectangles; pure gates cannot survive a fixed Dec 1 deadline. | Pure gates without caps; fixed step-count schedule; two board shapes per update for an exact 20% mix |
| 15 | Optional add-ons | Symmetry augmentation and behavior-cloning warm start both out for Dec 1. BC is a candidate post-deadline project (features and network reuse unchanged). | Random maps already cover all orientations; BC needs 1–2 days and human replays are on 18×23+ maps vs our 8–10. | Symmetry augmentation (\~40 lines, silent-bug risk); BC warm start now |
| 16 | Evaluation | Stateful agent interface: init\_state(obs) and act(obs, state, key) → (action, state); scripted bots wrapped with empty state; arena, play\_online, play\_local and watch carry agent state. Eval every 100 updates: 128 maps × 2 seats = 256 games vs the current gate’s bots, sampled play. Full 4-bot eval at each stage end. Final: 512 maps × 2 seats = 1,024 games per bot on 8×8 and 10×10 (15×15 if stage 3 runs), greedy and sampled. Ablations, in order: β = 0; memory off (reset every tick) at 8×8 fog; bandit vs uniform. Other student’s agent: interface still open. | Arena agents are stateless (arena.py) but memory planes need a carry; a 4-bot eval every 25 updates would cost more than training; greedy play can loop against deterministic bots; only 2–3 short ablation runs fit before the freeze. | Eval every 25 updates vs all 4 bots; greedy-only eval; all six proposed ablations (raw vs enhanced, depth, log age vs τ(t) and self-play vs scripted dropped) |
| 17 | Compute | Local M4 Pro CPU primary. No device branches: JAX auto-selects (GPU when jax\[cuda12\] is installed), train.py logs jax.default\_backend() and jax.devices() into the run config; JAX\_PLATFORMS=cpu forces CPU. GPU fallback script (install jax\[cuda12\], clone, train.py with resume) prepared early, Colab by default. Trigger: < 5k agent steps/s at the first full-PPO benchmark (8×8, 32×4), or stage 0 missing its cap because of throughput. Checkpoint every 100 updates: params, optimizer state, opponent pool, bandit state, RNG key. jax-metal not used. | No full-PPO throughput exists until the net and update are built; a fallback prepared early costs \~30 min, one improvised on Nov 28 costs the deadline. jax-metal’s latest release (0.1.1, PyPI) predates our JAX 0.12. | Deciding now; GPU-first; jax-metal (Apple GPU); school GPU as default fallback (access unknown) |
| 18 | Tasks and dependencies | Task graph T1–T21 (see Implementation plan); no dates or owners. Critical path T1–T5 → T6 → T7 → stage 0 → stage 1 → stage 2 → final evals. Cut order if late: stage 3 → bandit → self-play → ablations. | Memory, belief and opponent-pool work can be built while earlier stages train. | A dated schedule with owners (left out by choice) |
| 19 | Code architecture (2026-11-28) | Classes throughout. Inside jit: eqx.Module classes, immutable pytrees whose methods return new objects (Env, Match, Agent / Scripted / NetAgent, Features, Memory, Net, Actions). Between updates: plain Python classes (Trainer, OpponentPool, Bandit). Equinox replaces Flax for the network. Config: frozen dataclasses per section, named presets, --set key=value overrides, saved as runs/<name>/config.json. rlbot/env.py is the only module that touches the upstream env; rlbot/match.py is the one game loop for the arena, evaluation and the PPO rollout. Agent interface: init\_state(obs) and act(obs, state, key) -> (action, state). | Classes read and extend easily; an eqx.Module is a pytree, so a stacked snapshot pool runs under one filter\_vmap and a whole agent saves with tree\_serialise\_leaves. Upstream starts every state at pool\_idx 0, so batched games replayed the same boards after their first reset; upstream get\_observations ignores perfect\_info. Both are fixed once in Env. One adapter module keeps upstream changes to one file. | Pure functions with params passed separately; Flax Linen; Flax NNX (mutable modules, awkward to stack and vmap); YAML config files; a separate repo with generals-bots as a dependency |
