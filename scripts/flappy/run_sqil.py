"""SQIL fine-tune from BC weights (Reddy et al., ICLR 2020).

Soft Q-Imitation Learning: load expert demos into the replay buffer
with reward = +1, treat all online experience as reward = 0, then run
standard off-policy Q-learning. The agent's Q-values implicitly drive
it toward demo-matching trajectories without adversarial training,
reward learning, or a BC supervised loss running alongside the RL one.

Why this should beat our prior DQfD attempt at fixing the BC -> expert
gap: DQfD ran two conflicting objectives (BC cross-entropy + Q-value
regression on shaped reward) which pulled the network apart, causing
val_loss to triple and live play to regress. SQIL has a *single*
objective (Q-learning); the demo-vs-online distinction lives in the
reward, not the loss.

For Flappy specifically, our adaptation:
  - Demo non-terminal transitions:  r = +1
  - Demo terminal transitions:      DROPPED (vanilla SQIL would set
                                    r=+1 here too, teaching Q(death)=+1)
  - Online non-terminal:            r = 0
  - Online terminal (death):        r = -1 (we keep the death penalty;
                                    vanilla SQIL uses 0 but Flappy
                                    needs the negative signal)

Reads the latest synth corpus + the current BC weights from data/,
writes SQIL-fine-tuned weights to data/models/flappy_qnet_sqil.pt.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_sqil" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import os, time
from flappy_dqn import (train, evaluate_endless, _MODEL_DIR, _DEMO_DIR)

WEIGHTS       = str(_MODEL_DIR / "flappy_qnet_sqil.pt")
WEIGHTS_INIT  = str(_MODEL_DIR / "flappy_qnet_bc_synth.pt")   # warm-start from BC
REPLAY        = str(_DEMO_DIR / "flappy_replay_sqil.npz")
OPT_STATE     = str(_MODEL_DIR / "flappy_opt_sqil.pt")

# Pin the latest synth corpus.
_synth_paths = sorted(_DEMO_DIR.glob("flappy_demos_synth_*.npz"))
DEMOS = str(_synth_paths[-1]) if _synth_paths else None

# Cold-start the SQIL-specific files so a fresh run starts from BC.
for p in [WEIGHTS, REPLAY, OPT_STATE]:
    if os.path.exists(p):
        os.remove(p); print(f"removed {p}")

assert os.path.exists(WEIGHTS_INIT), \
    f"BC init weights not found at {WEIGHTS_INIT} — run run_bc_synth.py first"
assert DEMOS is not None and os.path.exists(DEMOS), \
    f"synth corpus not found in {_DEMO_DIR} — run run_record_demos_synth_parallel.py first"

print("=== run_sqil started ===")
print(f"  init weights : {WEIGHTS_INIT}")
print(f"  pinned demos : {DEMOS}")

t0 = time.time()
train(
    total_episodes=300,
    log_path="/tmp/flappy_sqil_log.csv",
    weights_path=WEIGHTS,
    init_weights_path=WEIGHTS_INIT,
    replay_path=REPLAY,
    replay_capacity=20_000,
    optimizer_path=OPT_STATE,
    pinned_demos_path=DEMOS,
    sqil=True,
    sqil_pinned_frac=0.5,           # half-batch from demos, half from online
    eps_start=0.10,                 # tiny exploration; BC already near-good
    eps_end=0.02,
    decay_steps=2000,
    warmup=0,                       # pinned demos already populate batches
    shaping=False,                  # SQIL rewrites rewards anyway
    use_screencast=True,
    use_state_wedge=False,
    viz_port=8200,
    lr=1e-5,                        # small steps to refine BC, not overwrite
)
print(f"\nSQIL training: {time.time()-t0:.0f}s")

print("\n--- 5-min greedy eval on SQIL weights ---")
print("    open http://127.0.0.1:8200/ in another tab to watch the agent's POV")
runs = evaluate_endless(weights_path=WEIGHTS,
                        duration_s=300,
                        report_every_s=30.0,
                        use_screencast=True,
                        use_state_wedge=True,
                        viz_port=8200)
