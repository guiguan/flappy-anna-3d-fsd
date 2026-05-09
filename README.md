# flappy-anna-3d-fsd

A pixel-input neural-network agent for [Flappy Anna 3D](http://www.annajc.com/),
trained from human demonstrations and (planned) synthetic-expert demonstrations
generated against the [game's source](https://github.com/...) (see the agent
wedge in `src/main.ts`).

## TL;DR results

| approach | data | training time | avg life | longest |
|---|---|---|---|---|
| baseline scripted (`v9`) | n/a | n/a | ~4 s | ~12 s |
| DQN from scratch (best round) | self-play only | ~75 min | 5.45 s | 9 s |
| Behavior cloning (BC) | 4 295 human transitions | ~2 min | **11.6 s** | **64 s** |
| BC + RL fine-tune (DQfD) | same | ~25 min | 5.8 s | 9.1 s (regressed) |

**Key finding:** BC alone, on 4 295 human-game transitions, beat every variant
of pure RL we tried. The bottleneck is *demonstration quantity / diversity*,
not perception or RL algorithm. The next planned step is to use the game's
source as an oracle to generate synthetic-expert data (pure-source
deterministic policy reading `playerY` + `gapCenterY`), train BC on the
larger corpus, and then optionally fine-tune.

## What's here

```
scripts/
  flappy/
    flappy_dqn.py        single-file module: env, network, replay, BC, RL, viz
    agent_view.html      live agent-POV web view (served by an embedded server)
    run_*.py             entry scripts for each training/eval mode
    test_*.py            smoke tests
    flappy_train_log.csv      historical training metrics
    flappy_train_log_continue.csv
    eval_endless.txt          5-min greedy eval trace from BC1
```

## Setup

The agent runs in Python and drives a live Chrome browser via
[`browser-harness`](https://github.com/browser-use/browser-harness)
(CDP). The game can be loaded either from `http://www.annajc.com/` or
from a local Vite dev server with the *agent wedge* applied (see
"Source-driven training", below).

### Prerequisites

- macOS (tested on Darwin 25.3.0). Linux likely works.
- Python 3.13 (via `uv`).
- Chrome with remote debugging enabled.
- `browser-harness` installed and connected to that Chrome:
  ```bash
  browser-harness --doctor   # confirms daemon is alive + Chrome attached
  ```
- The harness venv has these extra deps:
  ```bash
  uv pip install --python /path/to/browser-harness/venv/python numpy torch
  ```

### Running

```bash
# Cold-start training
browser-harness -c "$(cat scripts/flappy/run_train_safe.py)"

# Behavior cloning from recorded demos
browser-harness -c "$(cat scripts/flappy/run_bc.py)"

# Greedy eval, flicker-free, with live agent-view at localhost:8200
browser-harness -c "$(cat scripts/flappy/run_eval_endless.py)"

# Record human demos (5 min)
browser-harness -c "$(cat scripts/flappy/run_record_demos.py)"
```

See `scripts/flappy/README.md` for the full file layout, gotchas, and
artifact paths.

## Source-driven training

When the game is loaded from a Vite dev build with the *agent wedge*
applied (added in `src/main.ts` of the game repo), `window.__agentState`
exposes:

```js
{ mode, playerY, playerVelocityY, worldOffset, score,
  obstacles: [{ x, gapCenterY }, ...] }
```

The Python code reads this **at training time only** for:

- exact gap-alignment reward shaping (replaces the noisy pixel detector);
- precise `mode` classification (no more pink/cream pixel thresholds);
- (planned) synthetic-expert demo generation.

The deployed policy still consumes only pixels — `window.__agentState` is
never plumbed into the network's input.

## Path forward

1. **Synthetic-expert demos.** Write a deterministic policy that reads
   `playerY` + the next obstacle's `gapCenterY` from the wedge and presses
   Space whenever Anna is below the gap centre (with a small lookahead).
   Run that policy headlessly to generate 50–500 k diverse `(state, action)`
   pairs, far more than a human session can produce.
2. **BC on the synthetic corpus.** Same `behavior_clone()` pipeline, much
   larger / more diverse training set.
3. **Optional DQfD on top.** With a strong BC starting point and pinned
   demos in the buffer, RL fine-tuning may finally improve over BC instead
   of regressing.

## Acknowledgements

- Game: [Flappy Anna 3D](http://www.annajc.com/) by Guan Gui.
- Browser control: [browser-harness](https://github.com/browser-use/browser-harness).
