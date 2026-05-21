# flappy-anna-3d-fsd

[![Watch the video](https://img.youtube.com/vi/gssY-ZQx06g/maxresdefault.jpg)](https://www.youtube.com/watch?v=gssY-ZQx06g)

A pixel-input neural-network agent for [Flappy Anna 3D](http://www.annajc.com/) —
a small instance of the **Tesla-FSD-style problem shape: raw pixels in,
actions out, in real wall-clock time**, no pausing the world to think.
Trained via a two-network architecture: a Q-learning policy reads
encoded mask frames; a supervised encoder (ViewParsingEncoder) maps raw
RGB to the mask format the policy expects. At deploy the agent consumes
only pixels — the *agent wedge* (a JavaScript hook exposing physical
state) is used at training time only. The unusually hard constraint
here, compared to typical RL benchmarks, is the real-time clock: the
game's 60 Hz physics doesn't wait for the model, so every step has a
hard 50 ms compute budget. See [Why this is hard](#why-this-is-hard-real-time-pixels-in-actions-out)
below.

## Headline results

5-minute greedy evaluation, longest single episode in parentheses.

| Configuration | Description | Avg life | Longest |
|---|---|---:|---:|
| Baseline scripted v9 | hand-tuned threshold policy | ~4 s | ~12 s |
| Behavior cloning (4 295 human transitions) | BC, pure pixels | 11.6 s | 64 s |
| Synthetic-expert (depth-8 tree search) | non-NN reference, reads wedge directly | ~21 s | — |
| R39 + VPN_b (R42 target baseline) | policy from PERFECT masks, encoder from synth-expert distribution | 9.73 s | — |
| R42 v7 deployable (piggyback) | policy + VPN co-trained, MPS-shared | 6.20 s | — |
| R39 + PERFECT (ceiling, oracle input) | policy reading wedge-rendered masks, not deployable | **40.43 s** | ~44 s |
| **R43 deployable (this work)** | **R39 + VPN_r43, Path B** | **18.68 s** | **91.9 s** |

R43 deployable is 1.92x the prior best deployable. The longest single
episode (91.9 s) is more than 2x R39's own PERFECT-mask average — when
the encoder is clean, the policy can thread ~34 pillars consecutively.

The gap between avg (18.7 s) and longest (91.9 s) — ratio 4.9 — is
**variance**, not capability. The same model can play 90+ s when its
inputs are clean and dies in <10 s when they aren't.

## Architecture

```
                   training time only
              +-----------------------------+
              |  window.__agentState wedge  |
              |   (mode, playerY, vY,       |
              |    obstacles[], score)      |
              +--------+---+----------------+
                       |   |
              +--------v---v----------------+
              |  _render_target_2d           |  rendered at 128 x 208
              |   (4-class perfect mask)     |  used as VPN training target
              +-----------+-----------------+
                          ^
                          | supervised
                          |
   +------------+    +----+---------+    +-------------------+
   | game RGB   +--->|  VPN encoder +--->|  policy (R39)     +---> action {0, 1}
   | 256 x 416  |    | 2.1 M params |    | QNetAuxCompact    |
   +------------+    +--------------+    | 604 K params      |
                                          | h = 512, conv+FC  |
                                          +-------------------+
        deploy: pixels only
```

Two networks, trained separately:

1. **Policy (R39 family)** — `QNetAuxCompact(h=512)`, 604k params. Double-DQN
   with auxiliary regression head predicting 4-d wedge (playerY, vY, gap_dx,
   gap_y). Trained on PERFECT-rendered masks (oracle input from the wedge),
   not VPN output. Aux head used for training-time feature shaping; stripped
   at inference. 40.43 s avg on PERFECT input.
2. **Encoder (VPN)** — `ViewParsingEncoder(base=32)`, 2.1M params. Conv
   downsampling encoder + View Relation Module + decoder. Outputs 4-class
   segmentation mask at 128 x 208 (native). Auxiliary wedge-regression head
   identical in shape to the policy's, for cross-supervision. Trained
   supervised on `(raw_RGB, perfect_mask, wedge)` triples.

The wedge is the bridge: it exposes physical state at training time so
both networks have ground-truth labels (the policy gets perfect masks for
its input distribution; the encoder gets the masks as supervision
targets). At deploy nothing reads the wedge.

## Why this is hard: real-time pixels-in-actions-out

The long-term goal is Tesla-FSD-style autonomy: **raw pixels in, actions
out, in real wall-clock time**. Flappy Anna is a small instance of that
problem shape, but the constraint is the same one that makes FSD
genuinely hard — and that most RL benchmarks sidestep.

**Most RL benchmarks aren't real-time.** Atari (via ALE), MuJoCo,
StarCraft, even most procgen environments expose a `step(action)` that
returns immediately and pauses the simulator until you call it again.
The model can think for 5 ms or 5 seconds; the environment doesn't care.
Training in those settings is an optimization problem: minimize sample
complexity and compute, get the highest score. Latency doesn't enter
the loss.

**This project is real-time.** The game's animation loop ticks at 60 Hz
in a Chrome process whether the agent decides or not. Anna falls under
gravity, pillars scroll past, collisions register, all without waiting.
This adds constraints that don't exist in pause-on-demand RL:

- **Hard per-decision compute budget.** At a 3-tick decision cadence,
  the agent has 50 ms wall clock to read pixels, run inference, and emit
  an action — *every* step. A 60 ms forward pass means the action lands
  on the wrong tick, the policy effectively dropped a frame.
- **Latency variance is a distribution shift.** A policy trained at
  50 ms/step that deploys at 70 ms/step doesn't just train slowly —
  it sees a *different problem* at deploy time. Anna's velocity, gap
  position, and required flap timing all differ when there's an extra
  20 ms of game evolution between observation and action. This is why
  the env step latency work in the next section matters as much as the
  ML.
- **No retries, no replay at deploy.** If VPN misclassifies one frame
  and the policy picks the wrong action, that decision is committed to
  the game state immediately. The next frame inherits a worse position,
  which is harder to segment, which compounds. Failure modes cascade
  on a fixed clock.
- **GIL contention is a real cost.** With multiple Python threads
  (env loop, gradient worker, encoder worker), the GIL serializes
  pure-Python work. On Apple Silicon's shared-memory MPS, even GPU
  kernel launches can stall the env loop's CDP roundtrip. The R42
  piggyback architecture failed in part because of this — it tried to
  share the GPU and the GIL across three concurrent producers.
- **You can't separate the inference engine from the training loop.**
  Standard offline RL can defer all the engineering complexity to
  deployment. Here, the training loop *is* a deployment scenario — the
  env loop running during training has exactly the latency budget the
  deployed policy will face.

**Tesla FSD has the same constraint shape, several orders of magnitude
harder.** Their per-decision budget is on a custom inference chip, not
a 60 Hz hobby game, but the underlying problem — *real-time pixels in,
control out, no pause* — is identical. The engineering vocabulary
transfers: deterministic inference budgets, latency-aware policy
architectures, pipelining the perception stack with the control stack
so neither blocks the other.

This project is a tiny laboratory for that. The env-step pipelining,
the decoupled training architecture, the absolute-tick scheduling — all
of those are dress rehearsals for the real version of "pixels in,
actions out, in wall-clock time." Solving the small version teaches the
shape of the problem cheaply.

## Env step latency: closing in on the 50 ms physics floor

The game is a real-time browser process running its own 60 Hz physics
loop (`requestAnimationFrame`). The agent acts every `_ENV_TICKS_PER_STEP
= 3` game ticks = **50 ms wall clock per env step**. This is the hard
floor — Anna's physics advances in real time regardless of what Python is
doing — and every millisecond above 50 ms is engineering overhead.

Two relevant numbers per step:

- **JS wait** — time the JS poll waits for `game.tick` to advance by 3.
  Min 50 ms (physics floor).
- **d1** — wall time on Python's side between consecutive
  `_step_jump_and_wait_until` resolves. CPU and CDP overhead: action
  selection forward, mask render, reward shaping, replay buffer push,
  viz update. Pre-optimization this was 17 ms (just R39 forward + CDP)
  to 24 ms (with a piggyback worker also using MPS).

Naive shape: `total_step = 50 ms wait + d1 work`. At d1 = 24 ms, every
env step costs ~74 ms wall clock — a 48 % overhead vs the physics floor.
Over a 500-episode training run with ~100 k steps total, that's ~40 min
of pure overhead.

The optimization journey:

| Optimization | Where | Savings |
|---|---|---|
| **Combined CDP roundtrip** | `_step_jump_and_wait_until` does *set jump flag + wait for ticks + return state* in one CDP call instead of two | ~5 ms / step |
| **JPEG screencast** | `_start_screencast(format="jpeg", quality=85)` instead of PNG. Per-frame decode is ~3-5 ms faster | ~5 ms / step (encoder modes only) |
| **Absolute-tick pipelining** | Python tracks `self._target_tick` as an absolute counter. JS waits until `game.tick >= target` (not `start + 3`). Python's d1 of compute *overlaps* the JS wait — by the time the next call arrives, ticks have already happened toward the new target. | ~7-10 ms / step |
| **d1 instrumentation** | `env._d1_samples` (deque, maxlen 200) records JS-side `gap_ms`; train_dagger + evaluate_endless log p50/p95 per episode. Makes regressions immediately visible. | (diagnostic) |
| **Drift guard** | If `tick_reached - target > 1`, Python re-anchors the target to the actual tick. Prevents the "ticks owed" backlog from growing unbounded when Python overruns a single tick. | (safety) |

### Result

R39 + PERFECT (no encoder in the loop), measured on Apple Silicon MPS:
- d1 p50 ~13 ms, p95 ~25 ms
- env step total ~50-55 ms (right at the physics floor)

R43 deployable (R39 + VPN forward per step + JPEG decode):
- d1 p50 ~34 ms, p95 ~46 ms (VPN forward adds ~10 ms + RGB grab ~5 ms)
- env step total ~50-58 ms (still under the budget)

The absolute-tick pipelining is the load-bearing change here: without
it, R43 deployable would step at ~84 ms (50 ms wait + 34 ms d1) — the
policy would receive states 70 % later than its training cadence, with
no good way to compensate.

### Why it matters for training quality

A policy trained at one step cadence and deployed at another sees a
slightly different problem at deploy. R39 was trained on PERFECT masks
with ~50 ms / step. If R43 deployable stepped at 70 ms instead, every
action would land ~20 ms later in game time than the policy expects —
Anna's velocity at decision time would be different from training,
flap timing would be off. The pipelining preserves training-equivalent
cadence even with a VPN forward in the loop.

## The winning recipe (Path B, decoupled training)

```
Phase 1  Train R39 on PERFECT masks for 500 episodes.
          - PIXEL_FORMAT_PERFECT128, no encoder in the loop.
          - Auxiliary wedge MSE loss alongside Q-learning.
          - lr 1e-4 -> 1e-6 cosine, eps 0.3 -> 0.02.
          - ~50 min on Apple Silicon MPS.
          - Output: flappy_qnet_rl_score_wd_r39.pt.best.pt (40.43 s eval).

Phase 2  Collect R39's deployment distribution.
          - Run R39 in eval mode (greedy, no exploration) for 15 min.
          - PIXEL_FORMAT_PIGGYBACK_VPN with a disk-bound buffer.
          - Capture 12 000 (raw_RGB, perfect_mask, wedge) triples.
          - Frames MPS-resized to 256 x 416 at save time.
          - ~15 min.
          - Output: data/training/r39_deployment_data.npz (~4 GB).

Phase 3  Train VPN supervised on the collected data.
          - 15 epochs, batch 32, warm-start from vpn_encoder_d.pt.
          - Loss: dice + 0.2 * CE on mask + 5 * MSE on wedge.
          - lr 5e-4 -> 5e-5 cosine.
          - ~60 min on MPS.
          - Output: vpn_encoder_r43.pt (val score 95.4 %, Anna IoU 92 %).

Phase 4  Deploy: load R39 + VPN_r43, feed pixels in, get actions out.
          - PIXEL_FORMAT_SALIENT128 (RGB -> VPN -> mask -> policy).
          - 18.68 s avg life on the 5-min greedy eval.
```

Each phase is a single Python process. Total wall time ~2-3 h end-to-end
(R39 training is the bulk).

### One-shot launcher

`scripts/flappy/run_rl_score_wd_r43.py` runs Phases 2-4 sequentially.
It reuses an existing R39 checkpoint (skips Phase 1) and supports
resuming from `r39_deployment_data.npz` if Phase 2 has already produced
output (saves ~15 min on Phase 3/4 iterations).

```bash
browser-harness -c "exec(open('scripts/flappy/run_rl_score_wd_r43.py').read())" \
  > /tmp/r43.log 2>&1 &
```

## Running the deployable model

The trained weights ship in the repo:

```
data/models/flappy_qnet_rl_score_wd_r39.pt.best.pt   ~2.4 MB  policy
data/models/vpn_encoder_r43.pt                       ~8.0 MB  encoder
data/models/vpn_encoder_d.pt                         ~8.0 MB  warm-start ref
```

`scripts/flappy/run_eval_r43.py` loads the policy + encoder pair and
runs a 5-minute greedy evaluation against the live game with the agent
viz on `http://127.0.0.1:8200/`.

```bash
# Prerequisites: flappy-anna-3d running on localhost:5173 with the
# agent wedge enabled (window.__agentState exposed), browser-harness
# attached to Chrome.

browser-harness -c "exec(open('scripts/flappy/run_eval_r43.py').read())"
```

Expected output (matches the headline result):

```
=== R43 deployable eval ===
  policy : .../flappy_qnet_rl_score_wd_r39.pt.best.pt
  encoder: .../vpn_encoder_r43.pt
  duration: 300s
  viz    : http://127.0.0.1:8200/
...
=== ENDLESS EVAL FINAL ===
  longest:   ~600 steps  (~60s)
  avg life:  ~187 steps  (~18.7s)
  d1 p50/p95: ~34 / ~46 ms
```

Edit `DURATION_S` at the top of `run_eval_r43.py` to change the eval
length (or set it to `None` to run indefinitely).

## What's here

```
scripts/flappy/
  flappy_dqn.py             single-file core: env, network, replay, BC, RL, encoder, viz
  agent_view.html           live agent-POV web view (served by an embedded server)

  # Deployable / canonical run
  run_eval_r43.py           STANDALONE: load R39 + VPN_r43, run 5-min deployable eval
  run_rl_score_wd_r43.py    Path B end-to-end: collect + train VPN + eval

  # Reproducing the trained checkpoints
  run_rl_score_wd_r39.py    Phase 1: train R39 from scratch on PERFECT masks
  train_encoder_d.py        static supervised VPN training (produces vpn_encoder_d.pt)
  collect_encoder_data.py   collects encoder_data.npz used by train_encoder_d

  # Story / comparison
  run_rl_score_wd_r42.py    The piggyback approach R43 replaced (failed at 9.12 s avg)

data/models/
  flappy_qnet_rl_score_wd_r39.pt.best.pt   R39 policy (40.43 s on PERFECT)
  vpn_encoder_r43.pt                       VPN_r43 encoder (R39 deployment dist)
  vpn_encoder_d.pt                         VPN_d encoder (synth-expert dist; warm-start ref)
```

## Setup

The agent runs in Python and drives a live Chrome browser via
[browser-harness](https://github.com/browser-use/browser-harness) (CDP).
The game must be loaded from a Vite dev build of the flappy-anna-3d
sibling project with the agent wedge enabled (production
`http://www.annajc.com/` does not expose `window.__agentState`).

### Prerequisites

- macOS (tested Darwin 25.3). Linux likely works.
- Python 3.13 (via `uv`).
- Chrome with remote debugging enabled.
- `browser-harness` installed, with numpy + torch in its venv:
  ```bash
  uv pip install --python ~/.local/share/uv/tools/browser-harness/bin/python numpy torch pillow matplotlib
  ```
- Sibling project [`flappy-anna-3d`](https://github.com/guiguan/flappy-anna-3d) running on
  `http://localhost:5173` via `npm run dev`.

### Running

```bash
# 1. Train R39 from scratch (~50 min)
browser-harness -c "exec(open('scripts/flappy/run_rl_score_wd_r39.py').read())" \
  > /tmp/r39.log 2>&1 &

# 2. Train VPN_d on static synth-expert dataset (~15 min, runs once)
~/.local/share/uv/tools/browser-harness/bin/python scripts/flappy/train_encoder_d.py

# 3. Path B: collect R39 deployment + train VPN_r43 + deploy eval (~65 min)
browser-harness -c "exec(open('scripts/flappy/run_rl_score_wd_r43.py').read())" \
  > /tmp/r43.log 2>&1 &
```

The viz at `http://localhost:8200/` shows the 4-frame mask stack, current
action, Q-values, and rolling stats during any training/eval run.

## Lessons learned

### What didn't work

| Attempt | Why it failed |
|---|---|
| Piggyback (R42 v1-v7): co-train policy + encoder online, share MPS | VPN worker forward+backward stalls R39's env-loop forward. d1 jumped from ~13 ms p50 to 24/65 ms (p50/p95) — 5 % frame drops, policy cadence jitter. Even on PERFECT input, R42's policy only reached 12.4 s avg vs R39's 40.4 s. Seven iterations couldn't recover. |
| Q-learning refinement on encoder-output (R40/R41/R44) | Fine-tuning R39's weights against VPN-encoded input shatters the Q-values it learned on PERFECT input. All three runs regressed to 2-6 s avg even with low LR and gentle epsilon, with or without aux loss. The policy reads PERFECT-calibrated Q-values; once the input distribution shifts, the learned values stop matching. |
| VPN_b on synth-expert distribution | Static VPN trained on synth-expert state distribution (synth expert plays ~21 s, samples a narrower band of states). When R39 is deployed with VPN_b, encoder errors compound in states the synth expert never visited. R39 + VPN_b only reached 9.73 s. |
| Larger batch (64 / 128) for VPN training on MPS | 64 was 25 % SLOWER per epoch than 32. 128 OOMs at watermark 0.3. ViewParsingEncoder kernels don't scale with batch on Apple Silicon. Stick with batch 32. |
| nohup + Python stdout for live monitoring | Python's stdout is fully buffered (~8 KB) when not connected to a tty. Sparse-output scripts (eval phases at ~2 lines/min) never flush mid-run. Always set `sys.stdout.reconfigure(line_buffering=True)` at the top of long-running scripts. |

### What worked

| Decision | Why |
|---|---|
| Decouple R39 and VPN training entirely (Path B) | Removes all sources of cross-contamination. R39 trains in clean PERFECT conditions; VPN trains supervised on R39's actual deployment data; both networks see exactly the input distribution they'll face. No MPS contention, no Q-value shattering. |
| Warm-start VPN_r43 from VPN_d | VPN_d (trained on the 4 000-sample static synth-expert dataset) already knows basic visual features. Warm-starting cuts Phase 3 training time and lets us focus the supervision on the *distribution shift* between synth expert and R39, rather than learning visual features from scratch on 12 k samples. |
| Pre-resize collected frames at save time | Phase 1 captures at screencast resolution (~700 x 1134). VPN's encoder input is 256 x 416. Resizing per batch on MPS dominates epoch time (4 min/epoch -> 30 s/epoch when pre-resized). Resize once at save, save uncompressed (~4 GB) for fast resume. |
| Absolute-tick env pipelining | `_step_jump_and_wait_until(target_tick)` accepts a Python-tracked absolute target rather than `now + delta`. Python's per-step compute overlaps the JS wait — game RAF ticks while Python is busy, JS only waits the remaining time. Drops total env-step time from ~57 ms to ~50 ms (matches the 3-tick physics floor). |
| Auxiliary wedge regression head | Both networks have a 4-d wedge regression head trained alongside the main task. Forces the conv backbone to learn velocity- and gap-position-like features even though deployment only uses the main head. The aux loss is the main reason R39 + PERFECT reaches 40 s without recurrence. |
| Two-network architecture (vs end-to-end pixels-to-action) | The vision problem (segment a 4-class mask from RGB) and the control problem (Q-learning on segmented input) have very different gradients and data efficiency. Solving them separately lets each use its appropriate supervision signal — supervised segmentation for VPN, RL for the policy. |

## Future directions

R43's main weakness is variance: avg 18.7 s vs longest 91.9 s. The
policy is capable of long runs but inconsistent. Ideas, in rough
effort-vs-payoff order:

1. **Longer Phase 2 collection** (24 k+ triples). More distribution
   coverage. Easy to try; cost a few hours.
2. **R39 retrain with VPN-like input noise** at training time. Make
   the policy robust to encoder errors instead of brittle to them.
   Medium effort.
3. **Hard-mode curriculum** during R39 training. Increase the
   frequency of narrow-gap and high-velocity configurations so the
   policy sees them under PERFECT supervision before facing them
   under VPN noise.
4. **Recurrent policy (LSTM head over the 4-frame stack)**. R39 is
   feed-forward; a recurrent head could integrate evidence over more
   than 4 frames and smooth over single-frame VPN errors. Significant
   architecture change.
5. **Better VPN architecture / more params**. Current VPN at base=32
   has 2.1 M params. base=48 or base=64 might give a few more IoU
   points on Anna, which is the bottleneck class.
6. **Multi-encoder ensemble at deploy**. Average VPN_r43, VPN_d, and
   any future VPNs. Could reduce encoder variance at the cost of more
   inference time.

## Acknowledgements

- Game: [Flappy Anna 3D](https://github.com/guiguan/flappy-anna-3d).
- Browser control: [browser-harness](https://github.com/browser-use/browser-harness).
- ViewParsingEncoder architecture inspired by the View Relation Module
  from [Pan et al., "Cross-view Semantic Segmentation for Sensing
  Surroundings"](https://arxiv.org/abs/1906.03560).
