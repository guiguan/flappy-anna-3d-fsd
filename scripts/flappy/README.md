# Flappy Anna DQN

A small CNN that learns to play [Flappy Anna 3D](http://www.annajc.com/) from raw pixels via DQN. Drives the live game in your Chrome through `browser-harness` (CDP).

Design: `docs/superpowers/specs/2026-05-09-flappy-dqn-design.md`
Plan: `docs/superpowers/plans/2026-05-09-flappy-dqn.md`

## Important: viewport override

The agent's screenshot pipeline (`CLIP`, `_state_label` colour thresholds, `_gap_alignment_bonus`) is calibrated for a **1134 × 793** page at `deviceScaleFactor = 2`. If your Chrome window resizes the page to anything else, the thresholds drift and the recorder/agent stops detecting GAME / GAMEOVER / TITLE correctly.

To prevent that, the runners call once at startup:

```python
cdp("Emulation.setDeviceMetricsOverride",
    width=1134, height=793, deviceScaleFactor=2, mobile=False)
```

That override **persists across the session** (not the file) until cleared:

```python
cdp("Emulation.clearDeviceMetricsOverride")
```

Visible side effect: the game canvas is forced to 1134 × 793 inside whatever Chrome window you have. If your Chrome window is larger, the area outside the emulated viewport is unused — clicks there don't reach the page. Easiest way to play comfortably: resize your Chrome window so it's just slightly bigger than the canvas.

To reset the override after a session:
```bash
browser-harness -c 'cdp("Emulation.clearDeviceMetricsOverride")'
```

## Files

- **`flappy_dqn.py`** — single-file module with everything:
  - `FlappyEnv` — Gym-like wrapper around the live game
  - `QNet` — 3-conv + 2-fc CNN, ~222 k params
  - `ReplayBuffer` — deque-based with `.save` / `.load` (uint8 quantized)
  - `train()` — DQN loop with shaping, screencast, persistent replay/optimizer
  - `evaluate()` / `evaluate_endless()` — greedy rollouts
  - `record_demos()` — capture human gameplay as DQfD-style transitions
- **Entry scripts** (`run_*.py`) — thin wrappers that call into the module:
  - `run_train.py` — fresh 100-episode run (the original cold-start)
  - `run_train_continue.py` — 300-episode continuation from saved weights
  - `run_train_shaped.py` — 3-round shaped+screencast+persistent-replay
  - `run_train_safe.py` — safeguarded chained training (snapshots, best-tracking, regression-stop)
  - `run_train_forever.py` — open-ended chained training with plateau detection
  - `run_eval.py` — single 60s greedy eval
  - `run_eval_endless.py` — 5-minute endless greedy eval (screencast, no flicker)
  - `run_record_demos.py` — record human demos; saves to `/tmp/flappy_demos.npz`
  - `run_record_demos_synth.py` — record synthetic-expert demos via the
    wedge oracle (`window.__agentState`); saves to
    `data/training/flappy_demos_synth_<TS>.npz`
  - `run_record_demos_synth_parallel.py` — same as above but spawns 4
    independent Chrome processes on debug ports 9300-9303 and runs
    recording in parallel. ~4x speedup; per-Chrome `Math.random()`
    seeds give a *more diverse* corpus at the same total size, which
    is what BC actually needs (single-Chrome v5 had only 128
    episodes; parallel gives ~4x that). Per-worker files saved as
    `flappy_synth_part_<TS>_w<N>.npz`, merged into
    `flappy_demos_synth_<TS>.npz`
  - `run_record_and_train_synth.py` — same as above, but also trains a
    QNet online during recording (class-balanced mini-batches from a
    ring buffer); saves to `/tmp/flappy_qnet_bc_online.pt`
  - `run_bc_synth.py` — BC trained on the latest synth-expert corpus;
    saves to `data/models/flappy_qnet_bc_synth.pt`
  - `run_bc_combined.py` — BC trained on the union of all human
    sessions + the latest synth corpus; tests whether mixing
    high-quality expert labels with diverse human-style coverage
    beats either source alone. Saves to
    `data/models/flappy_qnet_bc_combined.pt`
- **Tests** (`test_*.py`):
  - `test_env.py`, `test_qnet.py`, `test_replay.py` — unit smoke tests
  - `test_integration.py` — env + replay + qnet end-to-end
  - `test_train_smoke.py` — 5-episode training smoke
  - `test_synth_expert.py` — pure-Python policy logic for the synthetic
    expert (no browser required)
- **Logs** committed for reference:
  - `flappy_train_log.csv` — original 100-episode cold-start
  - `flappy_train_log_continue.csv` — 300-episode continuation
  - `eval_endless.txt` — first 5-minute screencast eval (4.86 s avg)

## How to run

All commands use the `browser-harness -c "$(cat …)"` invocation so the script
runs inside the harness venv with `cdp`, `js`, `click_at_xy`, etc. pre-imported.

```bash
# from the repo root, with Chrome connected to the harness daemon
browser-harness -c "$(cat scripts/flappy/test_env.py)"
browser-harness -c "$(cat scripts/flappy/run_train_safe.py)"
browser-harness -c "$(cat scripts/flappy/run_eval_endless.py)"
browser-harness -c "$(cat scripts/flappy/run_record_demos.py)"
```

## Artifact paths

All run-time artifacts (weights, replays, eval traces, demo recordings)
are large/binary and **gitignored**. The directories `data/training/`
and `data/models/` are repo-tracked via `.gitkeep` so the paths exist
in fresh clones, but their contents are not. Back them up manually to
travel them across machines.

| path | written by | what |
|---|---|---|
| `<repo>/data/training/flappy_demos_<YYYYMMDD>_<HHMMSS>.npz` | `record_demos()` | human-played transitions, one auto-suffixed file per session (~250 MB / 5-min session) |
| `<repo>/data/training/flappy_demos_synth_<YYYYMMDD>_<HHMMSS>.npz` | `record_demos_synth()` | synthetic-expert transitions (~2.8 GB / 50k transitions) |
| `<repo>/data/training/flappy_replay*.npz` | `train(replay_path=…)` | 10 k–20 k transitions, uint8 states (~565 MB / ~1.1 GB) |
| `<repo>/data/models/flappy_qnet.pt` | `train()` | current weights (~900 KB) |
| `<repo>/data/models/flappy_qnet_bc.pt` | `behavior_clone()` | BC-trained weights |
| `<repo>/data/models/flappy_qnet_bc_synth.pt` | `run_bc_synth.py` | BC trained on synth corpus |
| `<repo>/data/models/flappy_qnet_bc_combined.pt` | `run_bc_combined.py` | BC trained on human + synth combined |
| `<repo>/data/models/flappy_qnet_bc_online.pt` | `run_record_and_train_synth.py` | online-BC weights from fused recording-and-training |
| `<repo>/data/models/flappy_qnet_best.pt` | `run_train_safe.py` | best-avg-life weights, restored on regression-stop |
| `<repo>/data/models/flappy_qnet_round{N}.pt` | `run_train_safe.py` | per-round snapshot |
| `<repo>/data/models/flappy_qnet_dqfd*.pt` | `run_dqfd.py` | DQfD weights + per-round snapshots |
| `<repo>/data/models/flappy_opt*.pt` | `train(optimizer_path=…)` | Adam moments |
| `/tmp/flappy_*log*.csv` | `train()` | per-episode metrics (ephemeral) |
| `/tmp/flappy_*eval*.txt` | `evaluate()` | greedy rollout traces (ephemeral) |

## Reward signal

Per env step:

| signal | value | when |
|---|---|---|
| alive bonus | `+0.10` | every step where `done == False` |
| gap-alignment bonus (only when `shaping=True`) | `[0, +0.10]` | scales with `1 − 2·|gap_screen_y − 0.5|` |
| death penalty | `−1.0` | the step that triggers `console.warn("…death…")` |

`record_demos()` records *unshaped* `+0.10 / −1.0` rewards regardless, so demos
mix cleanly into a shaped or unshaped buffer.

## Known gotchas

- **`press_key("Space")` alone does not work** — fires too fast for the game's
  `keys.has('Space')` check. Use the module's `_slow_press()` (50 ms hold).
- **`click_at_xy(...)` counts as a jump** — the game's `mousedown` listener sets
  `jumpJustPressed = true`. Used deliberately in `_reach_game()` for state
  transitions because keyboard focus on the canvas is fragile after CDP
  viewport changes.
- **Page-level state (`$`, replay objects) is module-scope, not global** — we
  cannot read `playerY`, `worldOffset`, score, etc. from JS. Death info is
  the only direct game-state we get, via the patched `console.warn`.
- **`Page.captureScreenshot` flickers on macOS** — every call forces a frame
  composite. We use `Page.startScreencast` (`use_screencast=True`) instead;
  this taps the existing render pipeline and is invisible to the watching user.
- **Frames stream from screencast at the browser's pace** — we ACK each
  `Page.screencastFrame` event so the stream continues. If you ever see
  `_grab_rgb_screencast` returning the same frame repeatedly, it means the
  ACK didn't fire and screencast paused.

## Reproducing the best-known result

So far the best policy was the 5-minute screencast eval:
**avg life 9.23 s, longest 26.8 s** over 21 attempts. To reproduce:

```bash
# 1. Cold-start a fresh agent
rm -f /tmp/flappy_qnet*.pt /tmp/flappy_replay*.npz /tmp/flappy_opt.pt
browser-harness -c "$(cat scripts/flappy/run_train.py)"            # 100 episodes, ~7 min
browser-harness -c "$(cat scripts/flappy/run_train_continue.py)"   # 300 episodes, ~26 min

# 2. Eval
browser-harness -c "$(cat scripts/flappy/run_eval_endless.py)"     # 5 min greedy, screencast
```

Variance is high with small eval samples. A 60 s eval gives 5–10 attempts; a
5-minute eval gives ~20 attempts and a much more stable mean.
