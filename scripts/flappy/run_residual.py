"""Residual Policy Learning on top of frozen BC base.

The BC weights stay completely frozen; only a small zero-init residual
head learns Q-corrections via standard DQN. Final action is argmax of
(base_Q + residual_Q). At step 0 residual_Q == 0, so the policy starts
EXACTLY at BC. Worst case the residual stays small and policy ≈ BC;
best case the residual learns to fix BC's distribution-shift errors
in states where BC mispredicts.

Why this should beat DAgger / DQfD / SQIL: those methods all updated
the BC weights themselves, and Q-restructuring kept overwriting BC's
useful priors (we saw the BC eval avg drop from 11.16s to 4.55s under
SQIL). With a frozen base, RL can only ADD a bias on top — it cannot
move the BC features.

Reward: standard env reward (-1 on death, +0.1 per step alive, no
shaping). The TD signal flows only through res_fc1/res_fc2. The base
network's gradients are blocked via no_grad in ResidualQNet.forward.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_residual" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import os, time
from flappy_dqn import (train, evaluate_endless, _MODEL_DIR, _DEMO_DIR)

WEIGHTS       = str(_MODEL_DIR / "flappy_qnet_residual.pt")
WEIGHTS_INIT  = str(_MODEL_DIR / "flappy_qnet_bc_synth.pt")    # frozen BC base
REPLAY        = str(_DEMO_DIR / "flappy_replay_residual.npz")
OPT_STATE     = str(_MODEL_DIR / "flappy_opt_residual.pt")

# Pin the latest synth corpus as demos for the replay buffer.
_synth_paths = sorted(_DEMO_DIR.glob("flappy_demos_synth_*.npz"))
DEMOS = str(_synth_paths[-1]) if _synth_paths else None

# Cold-start residual-specific files so a fresh run starts from BC + zero residual.
for p in [WEIGHTS, REPLAY, OPT_STATE]:
    if os.path.exists(p):
        os.remove(p); print(f"removed {p}")

assert os.path.exists(WEIGHTS_INIT), \
    f"BC base weights not found at {WEIGHTS_INIT} — run run_bc_synth.py first"
assert DEMOS is not None and os.path.exists(DEMOS), \
    f"synth corpus not found in {_DEMO_DIR}"

print("=== run_residual started ===")
print(f"  frozen BC base : {WEIGHTS_INIT}")
print(f"  pinned demos   : {DEMOS}")

t0 = time.time()
train(
    total_episodes=300,
    log_path="/tmp/flappy_residual_log.csv",
    weights_path=WEIGHTS,
    init_weights_path=WEIGHTS_INIT,
    replay_path=REPLAY,
    replay_capacity=20_000,
    optimizer_path=OPT_STATE,
    pinned_demos_path=DEMOS,
    residual=True,                 # frozen base + trainable residual head
    residual_hidden=64,            # ~33K trainable params (~2% of base)
    eps_start=0.05,                # small exploration; BC is already decent
    eps_end=0.02,
    decay_steps=2000,
    warmup=200,                    # short warmup; pinned demos populate batches
    shaping=False,                 # standard env reward
    use_screencast=True,
    use_state_wedge=False,
    viz_port=8200,
    lr=3e-4,                       # higher than SQIL's 1e-5 — only 33K params,
                                   # zero-init means we can take bigger steps
                                   # without destabilising BC (which is frozen)
)
print(f"\nresidual training: {time.time()-t0:.0f}s")

print("\n--- 5-min greedy eval on residual weights ---")
print("    open http://127.0.0.1:8200/ in another tab to watch the agent's POV")
runs = evaluate_endless(weights_path=WEIGHTS,
                        duration_s=300,
                        report_every_s=30.0,
                        use_screencast=True,
                        use_state_wedge=True,
                        viz_port=8200,
                        residual=True,
                        residual_hidden=64)
