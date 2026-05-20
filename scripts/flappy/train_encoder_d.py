"""Train ViewParsingEncoder with 128×208 native output (the refactored VPN).

The earlier VPN architectures output 4-class logits at 256×416 — same
resolution as their input. The decoder had to upsample 4× to get
there. But the policy only ever reads the mask at 128×208, so the
extra resolution was downsampled away by the deployment glue (and
required a SEPARATE 256×416 render at piggyback training time).

This refactor drops the final upsample+decoder block. VPN now outputs
at 128×208 natively — same as the policy input, same as the perfect
mask `_to_perfect_128` renders for R39. One canonical resolution.

Train data: encoder_data.npz (RGB at 256×416, agent_state). Targets
are perfect masks rendered at 128×208 (was 256×416). Combined loss:

  dice(mask) + 0.2·CE(mask) + 5·MSE(wedge)

Saves to vpn_encoder_d.pt. Architecture differs from VPN_b — the old
checkpoint can't be loaded (different decoder shape), so this trains
from scratch.
"""
import sys, os, pathlib

os.environ["BU_DEVICE"] = "mps"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.3"
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]  = "0.2"
sys.path.insert(0, "/Users/guiguan/Documents/Projects/flappy-anna-3d-fsd/scripts/flappy")
import sys as _sys; _sys.stdout.reconfigure(line_buffering=True)

import time, gc
import numpy as np
import torch
import torch.nn.functional as F
from flappy_dqn import (ViewParsingEncoder, _render_target_2d, _aux_target_from_state,
                       _pick_device, _dice_loss, _weighted_ce_loss_4d,
                       _DEMO_DIR, _MODEL_DIR, ENCODER_INPUT_HW,
                       RESIZE_SALIENT_HW, _AUX_DIM, _release_step_memory)

DATA_PATH    = str(_DEMO_DIR  / "encoder_data.npz")
OUTPUT_PATH  = str(_MODEL_DIR / "vpn_encoder_d.pt")
EPOCHS       = 15
BATCH_SIZE   = 32
LR           = 5e-4
LR_FINAL     = 5e-5
GRAD_CLIP    = 1.0
CE_COEF      = 0.2
WEDGE_COEF   = 5.0
WEIGHT_DECAY = 1e-4
COLOR_JITTER = 0.15
VAL_FRAC     = 0.1

H_IN, W_IN  = ENCODER_INPUT_HW       # 256 × 416 (VPN input)
H_OUT, W_OUT = RESIZE_SALIENT_HW     # 128 × 208 (VPN output, target mask res)

print("=== train_encoder_d started (128×208 native output) ===")
print(f"  data         : {DATA_PATH}")
print(f"  output       : {OUTPUT_PATH}")
print(f"  input HW     : {ENCODER_INPUT_HW}  (RGB resized to this)")
print(f"  output HW    : {RESIZE_SALIENT_HW}  (mask logits, policy input res)")
print(f"  epochs={EPOCHS}  batch={BATCH_SIZE}  lr={LR}  WEDGE_COEF={WEDGE_COEF}")

device = _pick_device()
print(f"  device       : {device}")

print("\nloading data...")
data = np.load(DATA_PATH, allow_pickle=True)
frames = data["frames"]
states = data["states"]
N = len(frames)
print(f"  loaded {N} pairs")

print("\nrendering perfect mask targets + wedge labels (128×208)...")
t0 = time.time()
targets = np.zeros((N, H_OUT, W_OUT), dtype=np.uint8)
wedges  = np.zeros((N, _AUX_DIM), dtype=np.float32)
in_game = np.zeros(N, dtype=bool)
for i in range(N):
    targets[i] = _render_target_2d(states[i], H=H_OUT, W=W_OUT)
    wedges[i]  = _aux_target_from_state(states[i])
    in_game[i] = isinstance(states[i], dict) and states[i].get("mode") == 1
    if (i + 1) % 2000 == 0:
        print(f"  rendered {i + 1}/{N}")
print(f"  rendered in {time.time() - t0:.1f}s, in_game={int(in_game.sum())}/{N}")

class_weights    = torch.tensor([0.3, 1.0, 1.0, 5.0], dtype=torch.float32, device=device)
ce_class_weights = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32, device=device)

idx = np.arange(N)
np.random.shuffle(idx)
n_val = int(N * VAL_FRAC)
val_idx, train_idx = idx[:n_val], idx[n_val:]
print(f"\ntrain={len(train_idx)}  val={n_val}")

frames_t  = torch.from_numpy(frames)
targets_t = torch.from_numpy(targets)
wedges_t  = torch.from_numpy(wedges)
in_game_t = torch.from_numpy(in_game.astype(np.float32))

net = ViewParsingEncoder(base=32).to(device)
opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR_FINAL)
n_params = sum(p.numel() for p in net.parameters())
print(f"\nViewParsingEncoder params: {n_params:,}")


def to_batch(idx_array, augment=False):
    batch_frames = (frames_t[idx_array].permute(0, 3, 1, 2)
                    .contiguous().float() / 255.0)
    batch_targets = targets_t[idx_array].long()
    batch_wedges  = wedges_t[idx_array]
    batch_mask    = in_game_t[idx_array]
    x = batch_frames.to(device)
    y = batch_targets.to(device)
    w = batch_wedges.to(device)
    wm = batch_mask.to(device)
    if x.shape[2:] != (H_IN, W_IN):
        x = F.interpolate(x, size=(H_IN, W_IN), mode="bilinear", align_corners=False)
    if augment and COLOR_JITTER > 0:
        B = x.size(0)
        b = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * COLOR_JITTER
        c = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * COLOR_JITTER
        mean = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - mean) * c + mean) * b
        x = x.clamp(0.0, 1.0)
    return x, y, w, wm


def evaluate():
    net.eval()
    total_mask_loss = 0.0
    total_wedge_mse = 0.0
    total_correct, total_pixels = 0, 0
    inter      = np.zeros(4, dtype=np.int64)
    pred_total = np.zeros(4, dtype=np.int64)
    gt_total   = np.zeros(4, dtype=np.int64)
    with torch.no_grad():
        for i in range(0, n_val, BATCH_SIZE):
            b_idx = val_idx[i:i + BATCH_SIZE]
            x, y, w, wm = to_batch(b_idx)
            logits, wedge_pred = net.forward_with_wedge(x)
            dice = _dice_loss(logits, y, class_weights=class_weights)
            ce   = _weighted_ce_loss_4d(logits, y, ce_class_weights)
            mask_loss = dice + CE_COEF * ce
            sq = (wedge_pred - w) ** 2
            wedge_mse = (sq.mean(dim=1) * wm).sum() / wm.sum().clamp_min(1)
            total_mask_loss += mask_loss.item() * len(b_idx)
            total_wedge_mse += wedge_mse.item() * len(b_idx)
            pred = logits.argmax(dim=1)
            correct = (pred == y).cpu().numpy()
            y_np, p_np = y.cpu().numpy(), pred.cpu().numpy()
            for c in range(4):
                pc, tc = (p_np == c), (y_np == c)
                inter[c]      += int((pc & tc).sum())
                pred_total[c] += int(pc.sum())
                gt_total[c]   += int(tc.sum())
            total_correct += int(correct.sum())
            total_pixels  += correct.size
    net.train()
    union = pred_total + gt_total - inter
    ious  = inter / np.maximum(union, 1)
    return (total_mask_loss / n_val, total_wedge_mse / n_val,
            total_correct / total_pixels, ious)


print("\n=== training ===")
best_score = -1.0
best_state, best_epoch, best_per_class = None, -1, None
for epoch in range(EPOCHS):
    t_ep = time.time()
    np.random.shuffle(train_idx)
    mask_losses, wedge_losses = [], []
    for i in range(0, len(train_idx), BATCH_SIZE):
        b_idx = train_idx[i:i + BATCH_SIZE]
        x, y, w, wm = to_batch(b_idx, augment=True)
        logits, wedge_pred = net.forward_with_wedge(x)
        dice = _dice_loss(logits, y, class_weights=class_weights)
        ce   = _weighted_ce_loss_4d(logits, y, ce_class_weights)
        mask_loss = dice + CE_COEF * ce
        sq = (wedge_pred - w) ** 2
        wedge_mse = (sq.mean(dim=1) * wm).sum() / wm.sum().clamp_min(1)
        loss = mask_loss + WEDGE_COEF * wedge_mse
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
        opt.step()
        mask_losses.append(mask_loss.item())
        wedge_losses.append(wedge_mse.item())
    val_mask, val_wedge, val_acc, ious = evaluate()
    lr_sched.step()
    score = float((ious[0] + ious[1] + ious[2] + 2 * ious[3]) / 5)
    is_best = score > best_score
    if is_best:
        best_score, best_epoch, best_per_class = score, epoch, ious
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    print(f"ep {epoch:2d}/{EPOCHS}  "
          f"train_mask={np.mean(mask_losses):.4f}  train_wedge={np.mean(wedge_losses):.5f}  "
          f"val_mask={val_mask:.4f}  val_wedge={val_wedge:.5f}  "
          f"acc={val_acc*100:.1f}%  "
          f"IoU[bg/g/p/A]={ious[0]*100:.0f}/{ious[1]*100:.0f}/"
          f"{ious[2]*100:.0f}/{ious[3]*100:.0f}%  "
          f"score={score*100:.0f}%"
          f"{'  <-- best' if is_best else ''}  ({time.time() - t_ep:.1f}s)")

if best_state is not None:
    torch.save(best_state, OUTPUT_PATH)
    print(f"\nsaved BEST encoder (ep {best_epoch}, score={best_score*100:.1f}%) to {OUTPUT_PATH}")
else:
    torch.save(net.state_dict(), OUTPUT_PATH)
    print(f"\nsaved encoder weights to {OUTPUT_PATH}")

del net, opt, lr_sched, best_state
del frames_t, targets_t, wedges_t, in_game_t
del frames, states, targets, wedges, in_game
gc.collect()
_release_step_memory()
print("released MPS cache; done")
