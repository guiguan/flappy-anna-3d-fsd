"""Round-39 — R32 recipe + h=512 (network capacity test).

The R32→R35→R38 sweep showed seed variance dominates the small-net
(h=128, 210k params) result. R32 hit 20.31s on a lucky seed; R35
landed at 11.93s on a different seed. The 210k network might be
capacity-limited and that limit is why variance is so wide.

R39 quadruples FC1 (128 → 512) — same conv backbone, same algorithm,
same reward. Params: ~605k (3× R32). Closer to R3's full QNet (1.7M)
but with the AvgPool compression that lets us train on 128×208 input
without the FC1 ballooning to 9M.

Per-layer breakdown:
  conv1 (4→32, k=8, s=4)      8,224
  conv2 (32→64, k=4, s=2)    32,832
  conv3 (64→64, k=3, s=2)    36,928
  AvgPool(2)                       0
  fc1 (960→512)             492,032
  fc2 (512→2)                 1,026
  aux_fc1 (512→64)           32,832
  aux_fc2 (64→4)                260
  TOTAL                     604,134

Hypothesis: if R39 lands at 25-30s eval consistently across runs,
the small-net cap was real. If R39 still lands at 10-20s, capacity
isn't the bottleneck and we should pivot.
"""
import sys, os, pathlib

os.environ["BU_DEVICE"] = "mps"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.3"
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]  = "0.2"
sys.path.insert(0, "/Users/guiguan/Documents/Projects/flappy-anna-3d-fsd/scripts/flappy")

import time
import flappy_dqn
from flappy_dqn import (train_dagger, evaluate_endless, QNetAuxCompact,
                       INPUT_C_SALIENT, RESIZE_SALIENT_HW,
                       PIXEL_FORMAT_PERFECT128, _MODEL_DIR, _DEMO_DIR)

# Explicit baseline reward (defensive — make sure no module-level state
# leaked from a previous R36/R37/R38 launch in the same Python session).
flappy_dqn.SCORE_REWARD = 25.0
print(f"!!! SCORE_REWARD = {flappy_dqn.SCORE_REWARD} (R32 baseline)")

WEIGHTS   = str(_MODEL_DIR / "flappy_qnet_rl_score_wd_r39.pt")
REPLAY    = str(_DEMO_DIR  / "flappy_replay_rl_score_wd_r39.npz")
OPT_STATE = str(_MODEL_DIR / "flappy_opt_rl_score_wd_r39.pt")
SUPER     = str(_DEMO_DIR  / "flappy_supervision_rl_score_wd_r39.npz")
DUMP_DIR  = str(pathlib.Path(_MODEL_DIR).parent / "death_dumps" / "r39")

for p in [WEIGHTS, WEIGHTS + ".best.pt", WEIGHTS + ".longest.pt",
          REPLAY, OPT_STATE, SUPER]:
    if os.path.exists(p):
        os.remove(p); print(f"removed {p}")

def model_factory():
    return QNetAuxCompact(in_channels=INPUT_C_SALIENT,
                          input_hw=RESIZE_SALIENT_HW,
                          hidden_dim=512,                # ← 4× R32's 128
                          aux_hidden=64)

_smoke = model_factory()
n_params = sum(p.numel() for p in _smoke.parameters())
del _smoke

print("=== run_rl_score_wd_r39 started (R32 recipe + h=512) ===")
print(f"  init          : RANDOM (no warm-start)")
print(f"  SCORE_REWARD  : 25.0  (R32 baseline)")
print(f"  encoder       : PERFECT (state-rendered)")
print(f"  network       : QNetAuxCompact(h=512) — {n_params:,} params  (~3× R32)")
print(f"  algorithm     : pure DQN (α=0, β=0) + aux MSE 1.0")
print(f"  ε             : 0.3 → 0.02 linear over 6000 steps")
print(f"  lr            : 1e-4 → 1e-6 cosine over 500 episodes")

js("window.__hardMode = false;")

t0 = time.time()
try:
    train_dagger(
        total_episodes=500,
        log_path="/tmp/flappy_rl_score_wd_r39_log.csv",
        weights_path=WEIGHTS,
        init_weights_path=None,
        replay_path=REPLAY,
        replay_capacity=10_000,
        optimizer_path=OPT_STATE,
        lr=1e-4, lr_final=1e-6, weight_decay=1e-4,
        alpha_start=0.0, alpha_end=0.0,
        warmup_episodes=0,
        eps_start=0.3, eps_end=0.02, decay_steps=6_000,
        mixed_mode=True, hard_mode_frac=0.4,
        use_screencast=True,
        viz_port=8200,
        aux_weight=1.0, aux_hidden=64,
        supervision_capacity=20_000,
        best_checkpoint=True, best_window=20,
        death_dump_dir=DUMP_DIR,
        pixel_format=PIXEL_FORMAT_PERFECT128,
        bc_class_weighted=False,
        target_sync_every=100,
        grad_clip_norm=1.0,
        parallel_gradient=True,
        supervision_path=SUPER,
        use_double_dqn=True,
        beta_start=0.0, beta_end=0.0,
        learn_every=4,
        model_factory=model_factory,
    )
finally:
    js("window.__hardMode = false;")
print(f"RL-score-wd-r39 training: {time.time()-t0:.0f}s")

for tag in ["best", "longest"]:
    ckpt = WEIGHTS + f".{tag}.pt"
    if not os.path.exists(ckpt):
        print(f"\n[skip] {tag}.pt not found at {ckpt}")
        continue
    print(f"\n--- 5-min greedy eval on {os.path.basename(ckpt)} (NORMAL mode) ---")
    evaluate_endless(weights_path=ckpt,
                     duration_s=300,
                     report_every_s=30.0,
                     use_screencast=True,
                     use_state_wedge=True,
                     viz_port=8200,
                     model_class=model_factory,
                     pixel_format=PIXEL_FORMAT_PERFECT128)
