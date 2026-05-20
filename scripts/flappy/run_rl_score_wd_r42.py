"""Round-42 — R39 recipe with VPN piggyback training.

R39 (PERFECT128, h=512) reached 40.43 s eval. Best so far. But the
deployable path (R39+VPN_b) only gets 9.73 s — VPN is the bottleneck.

R39 was trained on PERFECT masks (rendered from agent_state). VPN was
trained offline on synth-expert trajectory data — states the synth
expert visits, NOT the states R39 visits at deployment. Distribution
mismatch.

R42 trains BOTH simultaneously:
  • R39 (policy)  : SAME recipe as R39 — PERFECT128 input, h=512,
                    Q-learning over 500 eps. Same 40 s ceiling.
  • VPN (encoder) : warm-started from VPN_b, trained supervised on the
                    (raw_RGB, perfect_mask, wedge) triples R39's play
                    produces. Fresh data from R39's deployment
                    distribution.

VPN training runs in a parallel worker thread (mirrors the existing
policy gradient_worker). No env-loop slowdown. No BC degradation of
R39 (R39 keeps Q-learning unchanged). Just fresh distribution-matched
data for the encoder.

Expected: R39 → ~40 s on perfect (matches R39). VPN_r42 → trained on
R39 deployment states → R39+VPN_r42 deployable better than 9.73 s.
"""
import sys, os, pathlib

os.environ["BU_DEVICE"] = "mps"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.3"
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]  = "0.2"
sys.path.insert(0, "/Users/guiguan/Documents/Projects/flappy-anna-3d-fsd/scripts/flappy")

import time
from flappy_dqn import (train_dagger, evaluate_endless, QNetAuxCompact,
                       ViewParsingEncoder, _pick_device,
                       INPUT_C_SALIENT, RESIZE_SALIENT_HW,
                       PIXEL_FORMAT_PERFECT128, PIXEL_FORMAT_PIGGYBACK_VPN,
                       PIXEL_FORMAT_SALIENT128,
                       _MODEL_DIR, _DEMO_DIR, _load_encoder)
import torch

INIT_VPN     = str(_MODEL_DIR / "vpn_encoder_d.pt")           # warm-start VPN (128×208 native output)

WEIGHTS      = str(_MODEL_DIR / "flappy_qnet_rl_score_wd_r42.pt")
REPLAY       = str(_DEMO_DIR  / "flappy_replay_rl_score_wd_r42.npz")
OPT_STATE    = str(_MODEL_DIR / "flappy_opt_rl_score_wd_r42.pt")
SUPER        = str(_DEMO_DIR  / "flappy_supervision_rl_score_wd_r42.npz")
DUMP_DIR     = str(pathlib.Path(_MODEL_DIR).parent / "death_dumps" / "r42")
VPN_OUTPUT   = str(_MODEL_DIR / "vpn_encoder_r42.pt")

assert os.path.exists(INIT_VPN), f"missing {INIT_VPN}"

for p in [WEIGHTS, WEIGHTS + ".best.pt", WEIGHTS + ".longest.pt",
          REPLAY, OPT_STATE, SUPER, VPN_OUTPUT]:
    if os.path.exists(p):
        os.remove(p); print(f"removed {p}")

def model_factory():
    return QNetAuxCompact(in_channels=INPUT_C_SALIENT,
                          input_hw=RESIZE_SALIENT_HW,
                          hidden_dim=512, aux_hidden=64)

_smoke = model_factory()
n_params = sum(p.numel() for p in _smoke.parameters())
del _smoke

# Build trainable VPN, warm-start from VPN_b.
device = _pick_device()
vpn = ViewParsingEncoder(base=32).to(device)
sd = torch.load(INIT_VPN, map_location=device)
missing, unexpected = vpn.load_state_dict(sd, strict=False)
print(f"VPN warm-started from {INIT_VPN}")
if missing:
    print(f"  randomly-init keys: {missing[:5]}")
n_vpn_params = sum(p.numel() for p in vpn.parameters())

print("=== run_rl_score_wd_r42 started (R39 + VPN piggyback) ===")
print(f"  R39 init     : RANDOM (R39 recipe — fresh Q-learning)")
print(f"  R39 network  : QNetAuxCompact(h=512) — {n_params:,} params")
print(f"  encoder fmt  : PERFECT128 (R39 reads perfect-rendered masks)")
print(f"  VPN init     : {INIT_VPN} (warm-start)")
print(f"  VPN params   : {n_vpn_params:,}")
print(f"  VPN trains   : supervised on (RGB, perfect_mask, wedge) triples")
print(f"                 collected during R39's play (deployment-distribution)")
print(f"  ε            : 0.3 → 0.02 over 6k steps (R39 recipe)")
print(f"  lr (R39)     : 1e-4 → 1e-6 cosine (R39 recipe)")
print(f"  lr (VPN)     : 1e-4 → 1e-5")

js("window.__hardMode = false;")

t0 = time.time()
try:
    train_dagger(
        total_episodes=500,
        log_path="/tmp/flappy_rl_score_wd_r42_log.csv",
        weights_path=WEIGHTS,
        init_weights_path=None,                  # fresh R39 (R39 recipe)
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
        pixel_format=PIXEL_FORMAT_PIGGYBACK_VPN,  # ← perfect mask + push pairs
        bc_class_weighted=False,
        target_sync_every=100,
        grad_clip_norm=1.0,
        parallel_gradient=True,
        supervision_path=SUPER,
        use_double_dqn=True,
        beta_start=0.0, beta_end=0.0,
        learn_every=4,
        model_factory=model_factory,
        # VPN piggyback args
        vpn=vpn,
        vpn_lr=1e-4,
        vpn_batch_size=16,
        vpn_buffer_capacity=2_000,        # raw RGB at source res ~2.7MB each → ~5.4 GB max
        vpn_wedge_coef=5.0,
        vpn_save_path=VPN_OUTPUT,
    )
finally:
    js("window.__hardMode = false;")
print(f"RL-score-wd-r42 training: {time.time()-t0:.0f}s")

# Eval 1: R42 policy with PERFECT encoder (apples-to-apples with R39 baseline)
for tag in ["best", "longest"]:
    ckpt = WEIGHTS + f".{tag}.pt"
    if not os.path.exists(ckpt):
        print(f"\n[skip] {tag}.pt not found at {ckpt}")
        continue
    print(f"\n--- 5-min greedy eval: R42 policy + PERFECT encoder ({os.path.basename(ckpt)}) ---")
    evaluate_endless(weights_path=ckpt,
                     duration_s=300,
                     report_every_s=30.0,
                     use_screencast=True,
                     use_state_wedge=True,
                     viz_port=8200,
                     model_class=model_factory,
                     pixel_format=PIXEL_FORMAT_PERFECT128)

# Eval 2: R42 policy with the freshly-trained VPN_r42 (deployable number)
if os.path.exists(VPN_OUTPUT):
    print(f"\n--- 5-min greedy eval: R42 policy + VPN_r42 (DEPLOYABLE) ---")
    _load_encoder(VPN_OUTPUT, arch="vpn")
    eval_path = WEIGHTS + ".best.pt"
    if os.path.exists(eval_path):
        evaluate_endless(weights_path=eval_path,
                         duration_s=300,
                         report_every_s=30.0,
                         use_screencast=True,
                         use_state_wedge=True,
                         viz_port=8200,
                         model_class=model_factory,
                         pixel_format=PIXEL_FORMAT_SALIENT128)
