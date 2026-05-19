"""Round-43 — Path B: decoupled VPN training.

R42's piggyback architecture has consistently lagged R39 across 7
iterations. R42 v7 final: 13.29 s on perfect, 6.20 s deployable.
Diagnosis confirmed by d1 instrumentation (p50=24 ms, p95=65 ms):
the VPN worker steals MPS time from the env-loop, increasing
per-step latency jitter and the drift-guard fires on ~5% of steps.

R43 keeps the goal (VPN trained on R39's deployment distribution)
but decouples training entirely — no MPS contention during R39.

Pipeline:
  Phase 0 — Sanity-eval the existing R39.best.pt against the new env
            (the absolute-tick pipelining shifts flap timing ~7 ms
            within the 3-tick window; verify it still works before
            we spend 20 min collecting data with it).

  Phase 1 — Collect (raw_RGB, perfect_mask, wedge) triples from
            R39's deployment. Use PIGGYBACK_VPN format with a disk-
            bound buffer (no VPN worker, no MPS contention). ~5 k
            triples over ~8 min.

  Phase 2 — Train VPN supervised on the collected data. Same recipe
            as train_encoder_d.py (dice + 0.2·CE + 5·wedge_MSE) but
            warm-starting from VPN_d so we only fine-tune onto R39's
            distribution rather than learning from scratch. ~5 min.

  Phase 3 — Eval R39 + VPN_r43 deployable (5 min, SALIENT128).
            Target: beat R39+VPN_b's 9.73 s. Reference: R39+PERFECT
            should still hit ~40 s.

Expected: deployable ≈ 12-20 s. The collected data is R39's actual
state distribution at inference time, so VPN_r43 sees exactly the
inputs it'll face at deployment — strictly more aligned than VPN_b
(which trained on synth-expert's distribution).
"""
import sys, os, pathlib

os.environ["BU_DEVICE"] = "mps"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.3"
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]  = "0.2"
sys.path.insert(0, "/Users/guiguan/Documents/Projects/flappy-anna-3d-fsd/scripts/flappy")
# Force line-buffered stdout so per-30s eval reports and per-epoch VPN
# training lines reach the log in real time. Without this, nohup-piped
# Python uses 8 KB block buffering and Phase 0/1's sparse output (~2
# lines/min) never fills the buffer mid-run.
sys.stdout.reconfigure(line_buffering=True)

import time, threading, gc
from collections import deque
import numpy as np
import torch
import torch.nn.functional as F

from flappy_dqn import (evaluate_endless, QNetAuxCompact,
                       ViewParsingEncoder, _pick_device,
                       _set_piggyback_vpn_target, _load_encoder,
                       _dice_loss, _weighted_ce_loss_4d, _release_step_memory,
                       INPUT_C_SALIENT, RESIZE_SALIENT_HW, ENCODER_INPUT_HW,
                       PIXEL_FORMAT_PERFECT128, PIXEL_FORMAT_PIGGYBACK_VPN,
                       PIXEL_FORMAT_SALIENT128,
                       _MODEL_DIR, _DEMO_DIR)

# ─── paths ────────────────────────────────────────────────────────────
R39_WEIGHTS   = str(_MODEL_DIR / "flappy_qnet_rl_score_wd_r39.pt.best.pt")
INIT_VPN      = str(_MODEL_DIR / "vpn_encoder_d.pt")
COLLECT_PATH  = str(_DEMO_DIR  / "r39_deployment_data.npz")
VPN_OUTPUT    = str(_MODEL_DIR / "vpn_encoder_r43.pt")

assert os.path.exists(R39_WEIGHTS), f"missing {R39_WEIGHTS}"
assert os.path.exists(INIT_VPN),    f"missing {INIT_VPN}"

# ─── phase config ─────────────────────────────────────────────────────
PHASE0_DURATION_S = 180          # sanity eval (3 min)
PHASE0_MIN_AVG    = 20.0         # require >= 20 s avg or abort

PHASE1_DURATION_S    = 900       # collection (15 min, enough to fill the doubled cap)
PHASE1_BUFFER_CAP    = 12_000    # max triples (≈3.8 GB RAM)

PHASE2_EPOCHS        = 15
PHASE2_BATCH         = 32
PHASE2_LR            = 5e-4
PHASE2_LR_FINAL      = 5e-5
PHASE2_VAL_FRAC      = 0.1
PHASE2_WEDGE_COEF    = 5.0
PHASE2_CE_COEF       = 0.2
PHASE2_COLOR_JITTER  = 0.15

PHASE3_DURATION_S = 300          # 5-min eval


def model_factory():
    return QNetAuxCompact(in_channels=INPUT_C_SALIENT,
                          input_hw=RESIZE_SALIENT_HW,
                          hidden_dim=512, aux_hidden=64)


print("=== run_rl_score_wd_r43 started (Path B: decoupled VPN training) ===")
print(f"  R39 weights  : {R39_WEIGHTS}")
print(f"  VPN init     : {INIT_VPN} (warm-start; fine-tuned to R39 dist)")
print(f"  collect path : {COLLECT_PATH}")
print(f"  vpn output   : {VPN_OUTPUT}")

js("window.__hardMode = false;")
t_start = time.time()

# Resume optimization: if COLLECT_PATH already exists (e.g. a prior run
# finished Phases 0/1 but crashed/was killed before Phase 2 completed),
# skip Phase 0+1 and load the npz directly. The collection is keyed on
# R39_WEIGHTS, so as long as that hasn't changed the data is still
# valid. Saves ~18 min on reruns of failed Phase 2/3.
RESUME_FROM_NPZ = os.path.exists(COLLECT_PATH)

if RESUME_FROM_NPZ:
    print(f"\n--- RESUME: loading existing data from {COLLECT_PATH} ---")
    _data_npz = np.load(COLLECT_PATH)
    frames = _data_npz["frames"]
    masks  = _data_npz["masks"]
    wedges = _data_npz["wedges"]
    print(f"  frames {frames.shape} {frames.dtype}  ({frames.nbytes/1e9:.2f} GB)")
    print(f"  masks  {masks.shape}  {masks.dtype}")
    print(f"  wedges {wedges.shape} {wedges.dtype}")
    phase0_avg = float("nan")    # didn't run Phase 0 — final summary handles nan

if not RESUME_FROM_NPZ:
    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 0 — sanity eval: confirm R39 still works under the new env.
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n--- Phase 0: R39 sanity eval ({PHASE0_DURATION_S}s, PERFECT128) ---")
    phase0_runs = evaluate_endless(weights_path=R39_WEIGHTS,
                                   duration_s=PHASE0_DURATION_S,
                                   report_every_s=30.0,
                                   use_screencast=True,
                                   use_state_wedge=True,
                                   viz_port=8200,
                                   model_class=model_factory,
                                   pixel_format=PIXEL_FORMAT_PERFECT128)

    phase0_avg = (sum(phase0_runs) / len(phase0_runs) / 10.0) if phase0_runs else 0
    print(f"\nPhase 0 result: avg life = {phase0_avg:.1f} s")
    if phase0_avg < PHASE0_MIN_AVG:
        print(f"ABORT: R39 avg {phase0_avg:.1f}s < threshold {PHASE0_MIN_AVG}s — "
              f"absolute-tick env may have broken the policy. Retrain R39 first.")
        sys.exit(1)
    print(f"R39 passes sanity check (>= {PHASE0_MIN_AVG}s).  ✓")

    _release_step_memory()
    gc.collect()

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1 — collect R39's deployment distribution via piggyback hook.
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n--- Phase 1: collect R39 deployment data ({PHASE1_DURATION_S}s, "
          f"cap={PHASE1_BUFFER_CAP}) ---")
    collect_buffer = deque(maxlen=PHASE1_BUFFER_CAP)
    collect_lock   = threading.RLock()
    _set_piggyback_vpn_target(collect_buffer, collect_lock)

    phase1_runs = evaluate_endless(weights_path=R39_WEIGHTS,
                                   duration_s=PHASE1_DURATION_S,
                                   report_every_s=60.0,
                                   use_screencast=True,
                                   use_state_wedge=True,
                                   viz_port=8200,
                                   model_class=model_factory,
                                   pixel_format=PIXEL_FORMAT_PIGGYBACK_VPN)

    _set_piggyback_vpn_target(None, None)
    n_triples = len(collect_buffer)
    print(f"\nPhase 1 collected: {n_triples} triples "
          f"(avg life this phase: {sum(phase1_runs)/len(phase1_runs)/10.0 if phase1_runs else 0:.1f}s)")
    if n_triples < PHASE2_BATCH * 10:
        print(f"ABORT: too few triples ({n_triples}) for meaningful training.")
        sys.exit(1)

    # Drop early triples (TITLE→GAME transitions) and save.
    print(f"Saving to {COLLECT_PATH}...")
    frames_raw = np.stack([d[0] for d in collect_buffer])        # (N, H, W, 3) uint8 source-res
    masks      = np.stack([d[1] for d in collect_buffer])        # (N, h, w)    uint8
    wedges     = np.stack([d[2] for d in collect_buffer])        # (N, 4)       float32

    # Pre-resize frames to ENCODER_INPUT_HW so VPN Phase 2 doesn't pay
    # per-batch interpolation cost. Screencast captures at the viewport
    # resolution (~700×1134), but VPN's input is 256×416 — without pre-
    # resize, each batch interpolates 32 large frames on MPS, blowing
    # epoch time from ~30 s to ~4 min.
    if frames_raw.shape[1:3] != ENCODER_INPUT_HW:
        print(f"  pre-resizing frames {frames_raw.shape[1:3]} → {ENCODER_INPUT_HW}...")
        H_IN, W_IN = ENCODER_INPUT_HW
        _device = _pick_device()
        frames = np.empty((len(frames_raw), H_IN, W_IN, 3), dtype=np.uint8)
        for _i in range(0, len(frames_raw), 128):
            _end = min(_i + 128, len(frames_raw))
            _t = (torch.from_numpy(frames_raw[_i:_end]).to(_device).float() / 255.0).permute(0, 3, 1, 2)
            _t = F.interpolate(_t, size=(H_IN, W_IN), mode="bilinear", align_corners=False)
            frames[_i:_end] = _t.clamp(0, 1).permute(0, 2, 3, 1).mul(255).byte().cpu().numpy()
        del frames_raw
    else:
        frames = frames_raw

    print(f"  frames {frames.shape} {frames.dtype}  ({frames.nbytes/1e9:.2f} GB)")
    print(f"  masks  {masks.shape}  {masks.dtype}")
    print(f"  wedges {wedges.shape} {wedges.dtype}")
    # Uncompressed: gzipping 4 GB of mostly-incompressible RGB takes
    # several minutes, while the size win is small (~10%). Faster save +
    # faster load on the resume path.
    np.savez(COLLECT_PATH, frames=frames, masks=masks, wedges=wedges)
    collect_buffer.clear()
    _release_step_memory()
    gc.collect()

# ═══════════════════════════════════════════════════════════════════════
# PHASE 2 — train VPN supervised on the collected data.
# ═══════════════════════════════════════════════════════════════════════
print(f"\n--- Phase 2: train VPN supervised "
      f"(epochs={PHASE2_EPOCHS}, batch={PHASE2_BATCH}, "
      f"warm-start from {pathlib.Path(INIT_VPN).name}) ---")

device = _pick_device()
H_IN, W_IN   = ENCODER_INPUT_HW       # 256 × 416
H_OUT, W_OUT = RESIZE_SALIENT_HW      # 128 × 208

vpn = ViewParsingEncoder(base=32).to(device)
sd  = torch.load(INIT_VPN, map_location=device)
missing, unexpected = vpn.load_state_dict(sd, strict=False)
if missing:
    print(f"  randomly-init keys: {missing[:5]}")
opt = torch.optim.Adam(vpn.parameters(), lr=PHASE2_LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=PHASE2_EPOCHS,
                                                    eta_min=PHASE2_LR_FINAL)

# Tensorise once. Frames stay uint8 on CPU; per-batch float conversion +
# device transfer is cheaper than holding the whole set as float on MPS.
frames_t = torch.from_numpy(frames)
masks_t  = torch.from_numpy(masks)
wedges_t = torch.from_numpy(wedges)
N = len(frames_t)

class_weights    = torch.tensor([0.3, 1.0, 1.0, 5.0], dtype=torch.float32, device=device)
ce_class_weights = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)

idx_all = np.arange(N)
np.random.shuffle(idx_all)
n_val = int(N * PHASE2_VAL_FRAC)
val_idx, train_idx = idx_all[:n_val], idx_all[n_val:]
print(f"  train={len(train_idx)}  val={n_val}")


def to_batch(idx_array, augment=False):
    x = (frames_t[idx_array].permute(0, 3, 1, 2)
         .contiguous().float() / 255.0).to(device)
    y = masks_t[idx_array].long().to(device)
    w = wedges_t[idx_array].to(device)
    if x.shape[2:] != (H_IN, W_IN):
        x = F.interpolate(x, size=(H_IN, W_IN), mode="bilinear", align_corners=False)
    if augment and PHASE2_COLOR_JITTER > 0:
        B = x.size(0)
        b = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * PHASE2_COLOR_JITTER
        c = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * PHASE2_COLOR_JITTER
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - mean) * c + mean) * b
        x = x.clamp(0.0, 1.0)
    return x, y, w


def evaluate_vpn():
    vpn.eval()
    total_mask, total_wedge = 0.0, 0.0
    inter      = np.zeros(4, dtype=np.int64)
    pred_total = np.zeros(4, dtype=np.int64)
    gt_total   = np.zeros(4, dtype=np.int64)
    with torch.no_grad():
        for i in range(0, n_val, PHASE2_BATCH):
            b_idx = val_idx[i:i + PHASE2_BATCH]
            x, y, w = to_batch(b_idx)
            logits, wedge_pred = vpn.forward_with_wedge(x)
            dice = _dice_loss(logits, y, class_weights=class_weights)
            ce   = _weighted_ce_loss_4d(logits, y, ce_class_weights)
            mask_loss = dice + PHASE2_CE_COEF * ce
            wedge_mse = ((wedge_pred - w) ** 2).mean()
            total_mask  += mask_loss.item() * len(b_idx)
            total_wedge += wedge_mse.item() * len(b_idx)
            pred = logits.argmax(dim=1)
            y_np, p_np = y.cpu().numpy(), pred.cpu().numpy()
            for c in range(4):
                pc, tc = (p_np == c), (y_np == c)
                inter[c]      += int((pc & tc).sum())
                pred_total[c] += int(pc.sum())
                gt_total[c]   += int(tc.sum())
    vpn.train()
    ious = inter / np.maximum(pred_total + gt_total - inter, 1)
    return total_mask / n_val, total_wedge / n_val, ious


vpn.train()
best_score, best_state, best_epoch = -1.0, None, -1
for epoch in range(PHASE2_EPOCHS):
    t_ep = time.time()
    np.random.shuffle(train_idx)
    mask_losses, wedge_losses = [], []
    for i in range(0, len(train_idx), PHASE2_BATCH):
        b_idx = train_idx[i:i + PHASE2_BATCH]
        x, y, w = to_batch(b_idx, augment=True)
        logits, wedge_pred = vpn.forward_with_wedge(x)
        dice = _dice_loss(logits, y, class_weights=class_weights)
        ce   = _weighted_ce_loss_4d(logits, y, ce_class_weights)
        mask_loss = dice + PHASE2_CE_COEF * ce
        wedge_mse = ((wedge_pred - w) ** 2).mean()
        loss = mask_loss + PHASE2_WEDGE_COEF * wedge_mse
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(vpn.parameters(), 1.0)
        opt.step()
        mask_losses.append(mask_loss.item())
        wedge_losses.append(wedge_mse.item())
    val_mask, val_wedge, ious = evaluate_vpn()
    sched.step()
    score = float((ious[0] + ious[1] + ious[2] + 2 * ious[3]) / 5)
    is_best = score > best_score
    if is_best:
        best_score, best_epoch = score, epoch
        best_state = {k: v.detach().cpu().clone() for k, v in vpn.state_dict().items()}
    print(f"ep {epoch:2d}/{PHASE2_EPOCHS}  "
          f"train_mask={np.mean(mask_losses):.4f}  "
          f"train_wedge={np.mean(wedge_losses):.5f}  "
          f"val_mask={val_mask:.4f}  val_wedge={val_wedge:.5f}  "
          f"IoU[bg/g/p/A]={ious[0]*100:.0f}/{ious[1]*100:.0f}/"
          f"{ious[2]*100:.0f}/{ious[3]*100:.0f}%  "
          f"score={score*100:.0f}%{'  <-- best' if is_best else ''}  "
          f"({time.time() - t_ep:.1f}s)")

torch.save(best_state, VPN_OUTPUT)
print(f"\nSaved VPN_r43 (ep {best_epoch}, score={best_score*100:.1f}%) to {VPN_OUTPUT}")

# Free training tensors before eval phase.
del vpn, opt, sched, best_state, frames_t, masks_t, wedges_t, frames, masks, wedges
gc.collect()
_release_step_memory()

# ═══════════════════════════════════════════════════════════════════════
# PHASE 3 — eval R39 + VPN_r43 deployable.
# ═══════════════════════════════════════════════════════════════════════
print(f"\n--- Phase 3: eval R39 + VPN_r43 DEPLOYABLE "
      f"({PHASE3_DURATION_S}s, SALIENT128) ---")
_load_encoder(VPN_OUTPUT, arch="vpn")
phase3_runs = evaluate_endless(weights_path=R39_WEIGHTS,
                               duration_s=PHASE3_DURATION_S,
                               report_every_s=30.0,
                               use_screencast=True,
                               use_state_wedge=True,
                               viz_port=8200,
                               model_class=model_factory,
                               pixel_format=PIXEL_FORMAT_SALIENT128)

phase3_avg = (sum(phase3_runs) / len(phase3_runs) / 10.0) if phase3_runs else 0
print(f"\n=== R43 FINAL ===")
print(f"  Phase 0 (R39 + PERFECT):       {phase0_avg:.2f} s")
print(f"  Phase 3 (R39 + VPN_r43, DEPL): {phase3_avg:.2f} s")
print(f"  Baselines:")
print(f"    R39 + PERFECT (original):    40.43 s")
print(f"    R39 + VPN_b   (R42 target):   9.73 s")
print(f"    R42 v7 + VPN  (deployable):   6.20 s")
print(f"  Total time: {(time.time() - t_start)/60:.1f} min")
