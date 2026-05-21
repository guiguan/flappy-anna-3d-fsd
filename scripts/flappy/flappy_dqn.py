"""Flappy Anna 3D DQN agent — single-file implementation."""
import csv
import gc
import json
import math
import os
import pathlib
import queue
import random
import threading
import time, base64, io
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image

# Pre-imported by browser-harness when this is `exec`d in its scope:
#   cdp, js, click_at_xy, press_key, capture_screenshot, ...
# When this file is *imported* (rather than exec'd directly), the helpers
# live in __main__ (run.py) which does `from .helpers import *`.
# Look them up lazily at call-time so `import flappy_dqn` succeeds without
# the helpers being present at module-load time.
import sys as _sys

def _get_helper(name):
    # browser-harness exec()s scripts with run.py's globals, which has all
    # helpers from `from .helpers import *`. Look there first, then try __main__.
    for mod_name in ("browser_harness.run", "__main__"):
        mod = _sys.modules.get(mod_name)
        if mod and hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"browser-harness helper '{name}' not found — run via browser-harness -c")

# Cache helper resolution on first call. If browser-harness patches a helper at
# runtime the cache will freeze the old reference — safe for our startup-fixed use.
def _make_proxy(name):
    cache = []
    def call(*a, **kw):
        if not cache:
            cache.append(_get_helper(name))
        return cache[0](*a, **kw)
    return call

cdp         = _make_proxy("cdp")
js          = _make_proxy("js")
click_at_xy = _make_proxy("click_at_xy")

# --- Config ---
CLIP    = {"x": 0, "y": 50, "width": 1134, "height": 700, "scale": 0.4}
CENTER  = (567, 396)
HOLD_MS = 50
VK_SPACE = 32
FRAME_STACK = 4
RESIZE  = (84, 84)

# --- RGB widescreen pipeline (R21+) -----------------------------------------
# Higher-resolution colour preprocessing for the DAgger+Q hybrid. The legacy
# 84×84 grayscale pipeline stays available (still the default for FlappyEnv
# and QNet); the new pipeline is opt-in via FlappyEnv(pixel_format="rgb128")
# and QNet(in_channels=12, input_hw=(128, 208)).
#
# The game's CLIP region is 1134×700 (1.62:1 widescreen). Squashing that
# into a 128×128 square compresses the horizontal axis 1.62×, hiding the
# second pillar in the model's view. The 208×128 size below preserves
# aspect ratio so two-pillar lookahead is actually visible.
RESIZE_RGB_WH = (208, 128)                 # PIL convention: img.resize((W, H))
RESIZE_RGB_HW = (128, 208)                 # numpy/torch convention: (H, W)
CHANNELS_RGB  = 3                          # RGB instead of grayscale
INPUT_C_128   = FRAME_STACK * CHANNELS_RGB  # = 12 channels stacked
# Back-compat aliases — earlier code referenced these names.
RESIZE_128 = RESIZE_RGB_WH

# Pixel format identifiers — used by FlappyEnv to dispatch between the
# preprocessing pipelines. String constants keep grep-ability without the
# weight of an Enum class.
PIXEL_FORMAT_GRAY84    = "gray84"
PIXEL_FORMAT_RGB128    = "rgb128"
PIXEL_FORMAT_SALIENT128 = "salient128"
# Perfect-encoder format — renders the 4-class mask directly from
# agent_state via _render_target_2d. Zero perception error. Used to
# isolate RL learning issues from encoder mistakes.
PIXEL_FORMAT_PERFECT128 = "perfect128"
# Piggyback-encoder format — returns the perfect mask (like PERFECT128)
# AND atomically enqueues the (raw_RGB, agent_state) pair for online
# supervised VPN training. R39 sees clean perfect masks; VPN trains
# on R39's deployment-distribution data. The (RGB, mask) pair is
# temporally aligned by construction — both come from the same env
# step's post-tick game state. Use with train_dagger(vpn=...).
PIXEL_FORMAT_PIGGYBACK_VPN = "piggyback_vpn"

# --- Salient-grayscale pipeline (R22+) ---------------------------------------
# Color-segment the raw screencast into {Anna, pillar, ground, bg}, encode the
# class as pixel intensity in a single-channel grayscale image at 128×208
# (aspect 1.625, matches the game's 1.62:1 widescreen). R21's 12-channel RGB
# input gave the network ~80k pixels of mostly irrelevant visual clutter
# (clouds, water, animals, boats, particles, sky gradient) and the convnet
# had to learn to ignore it from gradient signal alone. Salient drops the
# input to 4 channels of pre-segmented features at the same spatial size,
# so Anna's pixel footprint (~5px) and pillar geometry stay legible while
# the network is freed from learning to mask out decorative pixels.
#
# Pipeline order: PIL BILINEAR resize source → target size, then segment.
# Resizing first (in optimized C) is ~14× faster than segmenting at source
# resolution (~2 ms/frame vs 28 ms), and Anna's 27px source footprint
# downsamples to ~5px which is well above the 1-pixel detection floor.
RESIZE_SALIENT_WH = (208, 128)   # PIL (W, H) — policy input
RESIZE_SALIENT_HW = (128, 208)   # numpy/torch (H, W) — policy input
# Encoder runs at 2× the policy's resolution so Anna (~5 px at 128×208)
# spans ~10 px and can be precisely localized. Output is downsampled to
# RESIZE_SALIENT_HW on GPU before returning, so the policy interface is
# unchanged. A small encoder underfit this resolution (val_loss == train
# at 468k params, anna IoU=12%) — we now use base=64 (1.85M params).
ENCODER_INPUT_HW  = (256, 416)
ENCODER_INPUT_WH  = (416, 256)
CHANNELS_SALIENT  = 1
INPUT_C_SALIENT   = FRAME_STACK * CHANNELS_SALIENT  # = 4

# Class-encoded pixel intensities, spread evenly across [0,255].
SALIENT_BG     = 0
SALIENT_GROUND = 85
SALIENT_PILLAR = 170
SALIENT_ANNA   = 255

# HSV-space classification thresholds. Picked from the actual game's
# color palette (main.ts, ObstacleSpawner.ts) converted via PIL's HSV
# (H, S, V each in [0, 255]):
#
#   Anna body  (0xe8734a): H≈13  S≈174  V≈232    bright red-orange
#   Anna head  (0xffcc99): H≈21  S≈102  V≈255    peach — collides with fog
#   Anna wings (0xfff8dc): H≈39  S≈35   V≈255    cream — collides with sun
#   Pillar body(0xc8b896): H≈30  S≈64   V≈200    medium tan
#   Pillar band(0xa89878): H≈30  S≈76   V≈168    darker tan
#   Pillar cap (0xd4c8a8): H≈30  S≈51   V≈212    lighter tan
#   Ground     (0x7ec850): H≈80  S≈153  V≈200    bright green
#   Sky        (0x7ec8e3): H≈134 S≈115  V≈227    light blue
#   Fog        (0xffcc88): H≈24  S≈119  V≈255    warm haze (NEAR head!)
#   Sun        (0xfff5e0): H≈38  S≈30   V≈255    cream-yellow
#
# Hue separates classes cleanly. We skip Anna's head/wings (their hues
# overlap fog/sun and the network rarely needs the head pixels — the
# body is the dominant Anna signal at this resolution anyway). Pillar
# saturation is bounded [40, 100] to exclude both fog (S≈119) and sun
# (S≈30). Ground is hue-only — catches any shade of green from bright
# terrain to deep shadow, so shadows blend seamlessly into the ground
# mask instead of appearing as black holes.
#
# Thresholds widened from the pure reference colors above to account for
# PIL BILINEAR resize blending neighbors. Empirical hue distribution from
# real game frames: ground clusters at H≈51-76 (not pure 68), pillars at
# H≈22-40, sky at H≈130-150. Wide ranges catch the actual blended pixels
# without crossing class boundaries.
_HUE_ANNA   = (5,   18)    # red-orange — body only (head overlaps fog hue)
_SAT_ANNA   = (140, 256)   # high saturation required (excludes pale)
_HUE_PILLAR = (18,  45)    # warm tan
_SAT_PILLAR = (30,  110)   # excludes fog (S≈119) and sun (S≈30)
_HUE_GROUND = (45,  110)   # any green (widened from 60 to catch blended pixels)


def _slow_press():
    cdp("Input.dispatchKeyEvent", type="keyDown", key=" ",
        code="Space", windowsVirtualKeyCode=VK_SPACE, nativeVirtualKeyCode=VK_SPACE)
    time.sleep(HOLD_MS / 1000)
    cdp("Input.dispatchKeyEvent", type="keyUp", key=" ",
        code="Space", windowsVirtualKeyCode=VK_SPACE, nativeVirtualKeyCode=VK_SPACE)


def _install_warn_hook():
    js("""
      if (!window.__annaLog) {
        window.__annaLog = [];
        const orig = console.warn;
        console.warn = function(...args) {
          const s = args.map(a => typeof a === 'string' ? a : JSON.stringify(a)).join(' ');
          window.__annaLog.push({t: performance.now(), msg: s});
          if (window.__annaLog.length > 600) window.__annaLog.shift();
          orig.apply(console, args);
        };
      }
      window.__annaLog.length = 0;
      window.__annaLastDeathT = performance.now();
      return 1;
    """)


def _latest_new_death():
    return js("""
      const log = window.__annaLog || [];
      const last = window.__annaLastDeathT || 0;
      const news = log.filter(e => e.t > last && e.msg.includes('death'));
      if (news.length) {
        window.__annaLastDeathT = news[news.length - 1].t;
        return {n: news.length, msg: news[news.length - 1].msg};
      }
      return null;
    """)


def _grab_rgb():
    res = cdp("Page.captureScreenshot", format="jpeg", quality=55, clip=CLIP)
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(res["data"]))))


# --- Screencast capture (no flicker) -----------------------------------------
# Page.captureScreenshot forces a synchronous frame composite on every call,
# which on macOS shows up as a brief flicker. Page.startScreencast taps the
# browser's existing render pipeline instead — the user sees the same smooth
# gameplay a real player would. We must ACK every frame or screencast pauses.
_SCREENCAST_STARTED = False
_SCREENCAST_LAST = None     # cached numpy array, used as fallback if no frame yet
_drain_events    = _make_proxy("drain_events")


def _start_screencast(every_nth_frame=3, max_width=1134, max_height=793,
                       quality=55, format="png"):
    """Begin a Page.startScreencast stream. Idempotent.

    Defaults to PNG (lossless) so the encoder trains on the same pixel
    statistics it will see in the browser-deployed (post-ONNX) version —
    where the canvas pixels are uncompressed RGBA, not JPEG-decoded
    with 4:2:0 chroma subsampling. Pass format="jpeg" + quality for the
    legacy faster path (smaller wire, slightly faster CDP transmission)
    when training data fidelity isn't critical.

    PNG vs JPEG cost: ~3× larger payload (~300 KB vs 100 KB per frame),
    but JPEG decode time on the Python side actually dominates the
    payload-size difference, so PNG is at most ~1-2 ms slower per frame."""
    global _SCREENCAST_STARTED
    if _SCREENCAST_STARTED:
        return
    if format == "jpeg":
        cdp("Page.startScreencast", format="jpeg", quality=quality,
            maxWidth=max_width, maxHeight=max_height,
            everyNthFrame=every_nth_frame)
    else:
        cdp("Page.startScreencast", format="png",
            maxWidth=max_width, maxHeight=max_height,
            everyNthFrame=every_nth_frame)
    _SCREENCAST_STARTED = True


def _stop_screencast():
    global _SCREENCAST_STARTED
    if not _SCREENCAST_STARTED:
        return
    cdp("Page.stopScreencast")
    _SCREENCAST_STARTED = False


def _grab_rgb_screencast(deadline_s=0.4):
    """Drain CDP events; return latest screencastFrame as a numpy array, with the
    same crop region as `_grab_rgb()` (CLIP). ACKs the frame so the stream
    continues. Falls back to the last cached frame, then to captureScreenshot,
    if no fresh screencast frame has arrived yet."""
    global _SCREENCAST_LAST
    deadline = time.time() + deadline_s
    while True:
        events = _drain_events()
        latest_params = None
        latest_session = None
        for e in events:
            if e.get("method") == "Page.screencastFrame":
                latest_params  = e["params"]
                latest_session = e.get("session_id")
        if latest_params:
            cdp("Page.screencastFrameAck",
                sessionId=latest_params["sessionId"],
                session_id=latest_session)
            arr = np.asarray(Image.open(io.BytesIO(
                base64.b64decode(latest_params["data"]))))
            # Crop to match CLIP region. Screencast emits the whole viewport,
            # scaled by maxWidth/maxHeight ratio. We crop top-strip (sky/score)
            # and right-most edge so the network sees the same image as before.
            H, W = arr.shape[:2]
            # CLIP was {x:0, y:50, w:1134, h:700} of the 1134×793 viewport.
            y0 = int(round(H * 50  / 793))
            y1 = int(round(H * 750 / 793))
            x1 = int(round(W * 1134 / 1134))   # full width
            arr = arr[y0:y1, :x1, :]
            _SCREENCAST_LAST = arr
            return arr
        if time.time() >= deadline:
            break
        time.sleep(0.005)
    if _SCREENCAST_LAST is not None:
        return _SCREENCAST_LAST
    # Hard fallback — first frame hasn't arrived yet.
    return _grab_rgb()


def _state_label(arr):
    """Coarse screen-state label used only for restart driving, not for the agent.
    Thresholds are scaled by image area so the same calibration works whether
    the input is a small captureScreenshot (~454x280, 127k px) or a full
    screencast frame (~1134x700, 794k px)."""
    H, W = arr.shape[:2]
    scale = (W * H) / (454 * 280)
    pink_thresh  =  500 * scale
    cream_thresh = 1500 * scale
    r = arr[:, :, 0].astype(int); g = arr[:, :, 1].astype(int); b = arr[:, :, 2].astype(int)
    pink  = ((r > 200) & (g > 130) & (g < 180) & (b > 130) & (b < 180)).sum()
    cream = ((r > 220) & (g > 180) & (g < 230) & (b > 130) & (b < 200)).sum()
    if pink  > pink_thresh:  return "GAMEOVER"
    if cream > cream_thresh: return "TITLE"
    return "GAME"


def _resize_norm(arr, size, mode="L"):
    """RGB input array (H, W, 3) → resized/normalized float32 in [0,1].
    mode="L"   → grayscale (H_out, W_out), 2-D.
    mode="RGB" → colour (3, H_out, W_out), CHW for direct conv input.
    BILINEAR throughout — LANCZOS was tried for rgb128 but cost ~3 ms/frame
    on the env hot path (R21 efficiency review) for negligible quality gain
    at this downsample ratio."""
    img = Image.fromarray(arr)
    if mode == "L":
        img = img.convert("L")
    a = np.asarray(img.resize(size, Image.BILINEAR), dtype=np.float32) / 255.0
    return a if mode == "L" else np.transpose(a, (2, 0, 1))


def _to_84(arr):
    return _resize_norm(arr, RESIZE, mode="L")


def _to_rgb_128(arr):
    return _resize_norm(arr, RESIZE_128, mode="RGB")


def _block_max_pool(arr, out_h, out_w):
    """Block-max downsample a 2-D uint8 array to (out_h, out_w). For each
    output cell, take the max value over the corresponding source block.
    Preserves small high-intensity features (Anna at ~25-30 source pixels)
    that BILINEAR resize would blend away, and respects the class-intensity
    ordering bg<ground<pillar<anna so the foreground class wins per cell."""
    H, W = arr.shape
    bh = (H + out_h - 1) // out_h
    bw = (W + out_w - 1) // out_w
    pad_H = bh * out_h - H
    pad_W = bw * out_w - W
    if pad_H or pad_W:
        arr = np.pad(arr, ((0, pad_H), (0, pad_W)))
    return arr.reshape(out_h, bh, out_w, bw).max(axis=(1, 3))


# --- 2D state-rendered target generator -------------------------------------
# Pure 2D Anna-centric view of the game state. The 3D rendering is decorative —
# the actual gameplay is a 2D side-scroller. This renders the *ideal* mask
# directly from agent_state without any perspective projection or color noise.
# Used as: (a) supervised training target for the SalientEncoder, and
# (b) optionally as the model's preprocessing input (training-time only —
# requires the wedge).
_RENDER_X_AHEAD   = 15.0    # world units ahead — matches 3D camera visible range
_RENDER_X_BEHIND  =  1.5    # world units behind Anna's reference position
# The 3D camera (main.ts: FOV 55°, position worldOffset+15, lookat
# worldOffset+3) shows ~16 world units horizontally — typically 2
# pillars at OBSTACLE_INTERVAL=8. The 2D mask must NOT extend past this:
# the encoder maps 3D RGB → 2D mask, so distant content not in the
# 3D frame can't be inferred. Total render range 16.5 units → scale_x
# ~12.6 px/unit (anisotropic with scale_y ~8.5).
# Effective collision AABBs (raw player+pillar extents from src/main.ts
# and src/systems/ObstacleSpawner.ts, both shrunk by 0.1 per the game's
# CollisionSystem.expandByScalar(-0.1)). Pixel overlap between Anna and
# pillar in the rendered mask = exact death condition.
_RENDER_ANNA_TOP    = 1.06   # cap dome top (1.16 raw) − shrink
_RENDER_ANNA_BOT    = 0.55   # body bottom (0.65 raw) − shrink
_RENDER_ANNA_HALF_W = 0.575  # wing tip (0.675 raw) − shrink
_RENDER_PILLAR_HALF_W = 0.52 # cylinder max radius (0.62 raw) − shrink
_RENDER_GAP_HALF      = 2.4  # half of GAP=5.0 − shrink
# Game rotates playerGroup.rotation.z by (vY/MAX_FALL) × π/6, so AABB
# grows with |vY|. Rotation pivots around the body center (NOT the
# rectangle's geometric center), so corners must be tracked individually.
_RENDER_MAX_ROT       = math.pi / 6   # ±30° at max fall speed
_RENDER_GROUND_BAR_PX = 5             # height of the cosmetic ground band


def _render_target_2d(agent_state, H=128, W=208):
    """Render the ideal 2D segmentation mask from agent_state.
    Returns int64 array of class indices: 0=bg, 1=ground, 2=pillar, 3=anna.
    Used as the supervised target during encoder training (and optionally
    as the env's preprocessing when use_state_wedge is on)."""
    mask = np.zeros((H, W), dtype=np.int64)
    if not agent_state or agent_state.get("mode") != 1:
        return mask  # not in GAME — leave all bg
    scale_x = W / (_RENDER_X_AHEAD + _RENDER_X_BEHIND)
    # Ground band TOP placed so that Anna's body bottom touches it
    # *exactly* at the game's actual collision moment (playerY < GROUND_Y).
    # Anna's body bottom = playerY - ANNA_BOT, so at game-death
    # (playerY = GROUND_Y), body bottom = GROUND_Y - ANNA_BOT.
    # Unifies the collision rule with pillars: pixel overlap = death.
    band_top_world_y = _GROUND_Y - _RENDER_ANNA_BOT     # = -0.05
    Y_RANGE = _CEILING_Y - band_top_world_y             # 15.05
    scale_y = (H - _RENDER_GROUND_BAR_PX) / Y_RANGE

    def proj_x(world_x_rel_anna):
        return int((world_x_rel_anna + _RENDER_X_BEHIND) * scale_x)

    def proj_y(world_y):
        # world Y bottom = ground; image Y top = ceiling
        return int((_CEILING_Y - world_y) * scale_y)

    # 1. Ground band — TOP at the world y where Anna's body bottom is
    # at the moment of game-death (= GROUND_Y - ANNA_BOT). Body-overlap
    # with this band = game collision condition. Band is GROUND_BAR_PX
    # rows tall (currently 5).
    ground_top = proj_y(band_top_world_y)
    mask[ground_top:, :] = 1
    # 2. Pillars: filled rectangles using effective collision AABB
    # (z-order: drawn before Anna so Anna wins overlap)
    pX = float(agent_state.get("worldOffset") or 0.0)
    pillar_half_w_px = int(_RENDER_PILLAR_HALF_W * scale_x)
    for obs in agent_state.get("obstacles") or []:
        rel_x = obs["x"] - pX
        if rel_x < -_RENDER_X_BEHIND or rel_x > _RENDER_X_AHEAD:
            continue
        cx = proj_x(rel_x)
        x0, x1 = max(0, cx - pillar_half_w_px), min(W, cx + pillar_half_w_px)
        gap_y = float(obs["gapCenterY"])
        top_iy = proj_y(gap_y + _RENDER_GAP_HALF)   # bottom edge of upper pillar
        bot_iy = proj_y(gap_y - _RENDER_GAP_HALF)   # top edge of lower pillar
        mask[:max(0, top_iy), x0:x1] = 2
        mask[min(H, bot_iy):ground_top, x0:x1] = 2
    # 3. Anna: rotated rectangle with STABLE body size — gives the
    # network a direct visual cue for vertical velocity (free-fall =
    # pitched forward, jumping = pitched back) without the AABB-growth
    # confound. Body shape uses isotropic pixel size (scale_y on both
    # axes) so the rectangle dimensions don't change with rotation;
    # only the orientation does. Anna's CENTER position still uses the
    # anisotropic projection so she's positioned correctly in the scene.
    pY = float(agent_state.get("playerY") or 0.0)
    vY = float(agent_state.get("playerVelocityY") or 0.0)
    theta = max(-1.0, min(1.0, vY / _MAX_FALL_SPEED)) * _RENDER_MAX_ROT
    # Body half-extents in IMAGE pixels (isotropic, constant w.r.t. rotation)
    body_hw  = _RENDER_ANNA_HALF_W * scale_y
    body_top = _RENDER_ANNA_TOP    * scale_y
    body_bot = _RENDER_ANNA_BOT    * scale_y
    ax, ay = proj_x(0.0), proj_y(pY)
    # In image coords y is flipped, so a positive world rotation appears
    # as a negative image rotation (head moves to upper-left when jumping).
    theta_img = -theta
    c, s = math.cos(theta_img), math.sin(theta_img)
    # Anna's body corners in image-local frame (y+ is DOWN):
    #   top: -body_top, bot: +body_bot, sides: ±body_hw
    # Compute the bounding pixel range of the rotated rectangle.
    cs = [(-body_hw, -body_top), (body_hw, -body_top),
          (body_hw, body_bot),   (-body_hw, body_bot)]
    rx = [x*c - y*s for x, y in cs]
    ry = [x*s + y*c for x, y in cs]
    i0 = max(0, ax + int(min(rx)))
    i1 = min(W, ax + int(max(rx)) + 1)
    j0 = max(0, ay + int(min(ry)))
    j1 = min(H, ay + int(max(ry)) + 1)
    if i1 > i0 and j1 > j0:
        # For each pixel in the bbox, transform to local frame
        # (inverse rotation = +theta_img back to upright) and test
        # whether it lies inside the upright rectangle.
        ys, xs = np.mgrid[j0:j1, i0:i1]
        dx = xs - ax
        dy = ys - ay
        ic, is_ = math.cos(theta_img), -math.sin(theta_img)  # inverse rotation
        lx = dx * ic - dy * is_
        ly = dx * is_ + dy * ic
        inside = ((np.abs(lx) <= body_hw)
                  & (ly >= -body_top) & (ly <= body_bot))
        mask[j0:j1, i0:i1][inside] = 3
    return mask


# --- Trained encoder for 3D→2D preprocessing --------------------------------
# Maps raw 128×208×3 RGB → 4-class segmentation, trained against the
# _render_target_2d output. Replaces the HSV color filter at deploy time
# (pixel-only inference, no wedge needed). Loaded lazily.
_ENCODER = None
_ENCODER_DEVICE = None
# (H, W, 3) uint8 of the most recent resized RGB the encoder consumed —
# stashed by _to_salient_encoder so the agent viz can show "what VPN
# sees" alongside "what VPN outputs". None until the first encoder call.
_LAST_ENCODER_INPUT = None


def _load_encoder(path, arch="vpn", base=32):
    """Load a trained encoder from disk. Once loaded, subsequent
    _to_salient_128 calls use the encoder instead of the HSV filter.

    arch="vpn" (default) loads a ViewParsingEncoder — the architecture
    that broke the U-Net's plateau (anna IoU 26% → 97%, pillar 32% → 96%)
    by replacing skip connections with a View Relation Module that does
    the global 3D→2D projection-inversion the U-Net couldn't.

    arch="unet" is kept for loading the legacy `salient_encoder.pt`-style
    SalientEncoder checkpoints (v1, v6, etc.) for back-compat."""
    global _ENCODER, _ENCODER_DEVICE, _SALIENT_INTENSITY_GPU
    _ENCODER_DEVICE = _pick_device()
    if arch == "vpn":
        net = ViewParsingEncoder(base=base).to(_ENCODER_DEVICE)
    else:
        net = SalientEncoder(base=base).to(_ENCODER_DEVICE)
    # strict=False so a legacy vpn_encoder.pt (no wedge_head keys) still
    # loads into the multi-task-extended ViewParsingEncoder. The wedge
    # head stays randomly initialised in that case but is never invoked
    # at inference (forward() doesn't touch it).
    net.load_state_dict(torch.load(path, map_location=_ENCODER_DEVICE),
                        strict=False)
    net.eval()
    _ENCODER = net
    _SALIENT_INTENSITY_GPU = torch.from_numpy(_SALIENT_INTENSITY).to(_ENCODER_DEVICE)
    return net


_SALIENT_INTENSITY = np.array([0, SALIENT_GROUND, SALIENT_PILLAR, SALIENT_ANNA],
                              dtype=np.float32) / 255.0
# GPU LUT for the same mapping, populated lazily by _load_encoder so
# the inference path stays GPU-resident end-to-end (no per-pixel CPU
# mapping after argmax).
_SALIENT_INTENSITY_GPU = None


def push_state_render_to_viz(viz, frame_stack_deque, agent_state, episode=0,
                              step=0, epsilon=0.0):
    """Render the 2D state-mask for the current agent_state, append to
    the supplied frame-stack deque, and push the stack to the live viz.
    Used by both collect_encoder_data.py and viz_state_render.py."""
    mask = _render_target_2d(agent_state, H=RESIZE_SALIENT_HW[0],
                              W=RESIZE_SALIENT_HW[1])
    frame_stack_deque.append(_SALIENT_INTENSITY[mask])
    next_gap = None
    ahead = [o for o in (agent_state.get("obstacles") or [])
             if o["x"] >= agent_state["worldOffset"] - 0.1]
    if ahead:
        next_gap = min(ahead, key=lambda o: o["x"])["gapCenterY"]
    viz.update(frame_stack=np.stack(list(frame_stack_deque), axis=0),
               episode=episode, step=step, epsilon=epsilon,
               playerY=agent_state.get("playerY"), gapY=next_gap)


def _to_salient_encoder(arr):
    """Encoder-based preprocessing: raw RGB → 4-class mask using the
    trained encoder (the VPN). Full pipeline GPU-resident.

    VPN's output is now at RESIZE_SALIENT_HW (128×208) natively, so the
    historical 256→128 logit interpolate step is gone. One MPS transfer
    in, one MPS transfer out."""
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    x = x.to(_ENCODER_DEVICE)
    with torch.no_grad():
        x = F.interpolate(x, size=ENCODER_INPUT_HW, mode="bilinear",
                          align_corners=False)
        # Stash the resized encoder input as (H, W, 3) uint8 so the viz
        # can show "what VPN actually sees" — useful for tracing input
        # pixels → output mask visually. ~1 ms GPU→CPU copy.
        global _LAST_ENCODER_INPUT
        _LAST_ENCODER_INPUT = (x.squeeze(0).permute(1, 2, 0)
                               .clamp(0, 1).mul(255).byte().cpu().numpy())
        logits = _ENCODER(x)                          # (1, 4, 128, 208) native
        cls = logits.argmax(dim=1).squeeze(0)
        out = _SALIENT_INTENSITY_GPU[cls]
    return out.cpu().numpy()


# Populated by FlappyEnv before each _to_perfect_128 call so that
# format reads agent_state without an extra CDP round-trip. Falls back
# to a live _agent_state() fetch when empty (e.g., out-of-env callers).
_PERFECT_STATE_CACHE = None


def _render_perfect_state_mask():
    """Render the perfect 4-class mask at policy resolution (128×208)
    from `_PERFECT_STATE_CACHE` (or live state if cache is unset).
    Returns (state, mask_uint8) — both `_to_perfect_128` and
    `_to_piggyback_vpn` consume this, so there's exactly one render per
    env step regardless of which encoder is active."""
    state = _PERFECT_STATE_CACHE if _PERFECT_STATE_CACHE is not None else _agent_state()
    mask = _render_target_2d(state, H=RESIZE_SALIENT_HW[0],
                              W=RESIZE_SALIENT_HW[1]).astype(np.uint8)
    return state, mask


def _to_perfect_128(arr):
    """Perfect-encoder pixel format: 4-class mask rendered directly
    from agent_state, then intensity-mapped to float32 in [0, 1] for
    the policy. Bypasses all perception."""
    _, mask = _render_perfect_state_mask()
    return _SALIENT_INTENSITY[mask]


# Wired up by train_dagger when VPN piggyback is active. The piggyback
# encoder enqueues (raw_RGB, mask, wedge) triples into _BUFFER under
# _LOCK; a worker thread samples them for supervised training.
_PIGGYBACK_VPN_BUFFER = None
_PIGGYBACK_VPN_LOCK = None
# env.step sets this to True before _to_input on done=True so the
# encoder skips the buffer push for that one frame. The cached state
# is from the previous (live) step — pairing it with the post-death
# RGB would be a temporal mismatch. Auto-reset to False after each push.
_PIGGYBACK_SUPPRESS_NEXT_PUSH = False


def _set_piggyback_vpn_target(buffer, lock):
    """Connect or disconnect the piggyback encoder from a buffer/lock.
    Pass (buffer, lock) to enable; pass (None, None) to detach."""
    global _PIGGYBACK_VPN_BUFFER, _PIGGYBACK_VPN_LOCK
    _PIGGYBACK_VPN_BUFFER = buffer
    _PIGGYBACK_VPN_LOCK = lock


def _to_piggyback_vpn(arr):
    """Perfect-encoder pixel format that also enqueues a fully-prepared
    (RGB, perfect_mask, wedge) training triple for the VPN worker.

    Mask is rendered once at policy resolution (shared with the policy
    input), avoiding a redundant 256×416 render. Wedge is computed from
    the same state snapshot — temporally aligned with the mask.

    Rendering happens on the env-loop main thread (not in the worker)
    so the worker stays MPS-bound and doesn't hold the GIL while doing
    pure-Python rendering — critical for not starving the env loop."""
    global _PIGGYBACK_SUPPRESS_NEXT_PUSH
    state, mask = _render_perfect_state_mask()
    if (not _PIGGYBACK_SUPPRESS_NEXT_PUSH
            and _PIGGYBACK_VPN_BUFFER is not None and arr is not None
            and state is not None and state.get("mode") == 1):
        wedge = _aux_target_from_state(state).astype(np.float32)
        with _PIGGYBACK_VPN_LOCK:
            _PIGGYBACK_VPN_BUFFER.append((arr, mask, wedge))
    _PIGGYBACK_SUPPRESS_NEXT_PUSH = False
    return _SALIENT_INTENSITY[mask]


def _to_salient_128(arr):
    """Segment raw RGB into {bg, ground, pillar, anna} grayscale at
    (128, 208) single-channel float32 in [0,1].

    Pipeline: convert source-resolution RGB to HSV, threshold each class
    on hue (and saturation for the high-saturation classes), then block-
    max pool to target size. Segmenting BEFORE resize avoids the BILINEAR-
    blend problem — anti-aliased edge pixels and small features (Anna)
    keep their original pure colors at source resolution. Block-max pool
    preserves any class label that appears anywhere in each output block,
    so Anna's ~25-pixel source footprint always survives downsampling.

    If a trained encoder has been loaded via _load_encoder(), use it
    instead — it's strictly cleaner and handles edge cases color filtering
    can't (lighting/shading variance, anti-aliased edges)."""
    if _ENCODER is not None:
        return _to_salient_encoder(arr)
    hsv = np.asarray(Image.fromarray(arr).convert("HSV"))
    h, s = hsv[..., 0], hsv[..., 1]
    # Z-order: ground < pillar < anna. Block-max pool below uses these
    # intensity values, so the foreground class wins per output cell.
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    mask[(h >= _HUE_GROUND[0]) & (h <  _HUE_GROUND[1])] = SALIENT_GROUND
    mask[(h >= _HUE_PILLAR[0]) & (h <  _HUE_PILLAR[1]) &
         (s >= _SAT_PILLAR[0]) & (s <  _SAT_PILLAR[1])] = SALIENT_PILLAR
    mask[(h >= _HUE_ANNA[0])   & (h <  _HUE_ANNA[1]) &
         (s >= _SAT_ANNA[0])   & (s <  _SAT_ANNA[1])]   = SALIENT_ANNA
    pooled = _block_max_pool(mask, RESIZE_SALIENT_HW[0], RESIZE_SALIENT_HW[1])
    return pooled.astype(np.float32) / 255.0


# --- Source-driven state read (training time only) -------------------------
# When the game is served from a dev build with the agent-wedge applied
# (see /Users/guiguan/Documents/Projects/flappy-anna-3d/src/main.ts —
# `window.__agentState` is set every physics tick at fixed 60Hz), we can
# read playerY, worldOffset, mode, and the active obstacles' gapCenterY
# directly. This is TRAINING-TIME ONLY — the deployed policy still acts
# on pixels.
def _agent_state():
    """Return dict from window.__agentState, or None if not exposed."""
    return js("return window.__agentState ? window.__agentState : null;")


def ensure_game_tab(url="http://127.0.0.1:5173/"):
    """Make sure the current Chrome tab is the game tab. If the wedge is
    already exposed (i.e., we're on a game build), this is a no-op —
    saves spawning duplicate tabs on every launcher invocation."""
    if js("return typeof window.__agentState") != "undefined":
        return  # already on the right tab
    new_tab(url)
    wait_for_load()


# --- Physics-tick-synchronous control + observation ------------------------
# The game increments __agentState.tick once per 60Hz physics step. These
# helpers let FlappyEnv.step send a jump request that's applied atomically
# on the NEXT tick (not async via dispatchKeyEvent) and wait for an exact
# number of physics ticks to elapse (not real-time). Under CPU contention
# real-time slows but game-time per agent step stays exact.
def _agent_tick():
    """Current physics tick count, or 0 if the wedge is absent."""
    return int(js("return (window.__agentState && window.__agentState.tick) || 0;"))


def _send_agent_jump():
    """Schedule a jump for the NEXT physics tick (atomic, tick-aligned)."""
    js("window.__agentJumpRequest = true;")


def _send_jump_and_read_state(jump):
    """Single-CDP-roundtrip: set the jump flag AND read current state.
    Saves a ~5ms CDP hop vs calling _send_agent_jump() + _agent_state()
    separately. The jump flag is set BEFORE the state is captured, so the
    returned state reflects Anna's position at the moment of decision
    (before the upcoming tick applies the jump) — same semantics as
    sequential calls but one roundtrip less of in-flight game time."""
    return js(f"window.__agentJumpRequest = {'true' if jump else 'false'}; "
              "return window.__agentState ? window.__agentState : null;")


def _wait_for_tick(target_tick, timeout_s=5.0):
    """Wait until __agentState.tick >= target_tick using a JS Promise that
    polls inside the browser. ONE CDP roundtrip per env step instead of the
    10-50 a Python polling loop produced.

    Uses setTimeout (not requestAnimationFrame) for the polling — rAF
    pauses completely on inactive tabs, so when the user switched away
    from the game tab the Promise never resolved and Python's IPC timed
    out (~30 s) instead of the intended 5 s tick timeout. setTimeout still
    fires on background tabs (Chrome throttles to ~1 s but it runs), and
    we add an independent hard-deadline setTimeout so rejection happens
    even if the polling loop is throttled."""
    timeout_ms = int(timeout_s * 1000)
    try:
        t = js(f"""
            return new Promise((resolve, reject) => {{
                const target = {int(target_tick)};
                let timer = null;
                const poll = () => {{
                    const t = (window.__agentState && window.__agentState.tick) || 0;
                    if (t >= target) {{
                        if (timer) clearTimeout(timer);
                        resolve(t);
                        return;
                    }}
                    setTimeout(poll, 16);
                }};
                timer = setTimeout(() => {{
                    const t = (window.__agentState && window.__agentState.tick) || 0;
                    reject(new Error('tick timeout at ' + t + ' target ' + target));
                }}, {timeout_ms});
                poll();
            }});
        """)
        return int(t)
    except Exception as e:
        # Promise rejection → js() raises an Exception with "tick timeout";
        # IPC timeout (daemon/browser hung) → RuntimeError("Runtime.evaluate
        # timed out"). Both indicate the game stopped advancing — surface
        # as TimeoutError so env.step's existing handler can recover.
        raise TimeoutError(str(e)) from e


def _step_jump_and_wait_until(jump, target_tick, timeout_s=5.0):
    """Set the jump flag, wait until __agentState.tick >= target_tick
    (absolute, Python-owned), return [tick_reached, gap_ms].

    Absolute target (not "now + delta") lets Python's per-step compute
    overlap the next wait — the game's RAF loop keeps ticking while
    Python is busy, so JS only waits whatever's left. Returns
    immediately when target has already passed.

    gap_ms is the wall time between the previous resolve() and this
    call's entry — the JS-side measurement of slack we're harvesting.
    -1 on the first call after page load. Raises TimeoutError on stall."""
    timeout_ms = int(timeout_s * 1000)
    try:
        return js(f"""
            return new Promise((resolve, reject) => {{
                const now    = performance.now();
                const gap_ms = (window.__lastReplyTime !== undefined)
                                 ? now - window.__lastReplyTime
                                 : -1;
                window.__agentJumpRequest = {'true' if jump else 'false'};
                const target = {int(target_tick)};
                let timer = null;
                const poll = () => {{
                    const t = (window.__agentState && window.__agentState.tick) || 0;
                    if (t >= target) {{
                        if (timer) clearTimeout(timer);
                        window.__lastReplyTime = performance.now();
                        resolve([t, gap_ms]);
                        return;
                    }}
                    setTimeout(poll, 8);
                }};
                timer = setTimeout(() => {{
                    const t = (window.__agentState && window.__agentState.tick) || 0;
                    reject(new Error('tick timeout at ' + t + ' target ' + target));
                }}, {timeout_ms});
                poll();
            }});
        """)
    except Exception as e:
        raise TimeoutError(str(e)) from e


# Auxiliary regression targets: physical quantities the convnet should
# learn to predict from pixels. Supervised at TRAIN time only (loss adds
# MSE on these heads); at deploy the aux heads are unused. Forces the
# convnet to extract velocity / altitude / gap-position features instead
# of relying purely on the action gradient. All targets normalised to
# roughly [-1, 1] so plain MSE balances cleanly with cross-entropy.
_AUX_DIM = 4
_AUX_NAMES = ("pY_norm", "vY_norm", "gap_dx_norm", "gap_y_norm")


def _aux_target_from_state(state):
    """4-dim aux target derived from window.__agentState. Returns
    np.zeros(_AUX_DIM) if state is None or not in GAME mode (TITLE / GAMEOVER
    frames don't carry meaningful values).
    Components: (pY-7.5)/7.5, vY/5, min(gap_dx,16)/16, (gap_y-7.5)/7.5."""
    if state is None or state.get("mode") != 1:
        return np.zeros(_AUX_DIM, dtype=np.float32)
    pY = float(state.get("playerY") or 0.0)
    vY = float(state.get("playerVelocityY") or 0.0)
    pX = float(state.get("worldOffset") or 0.0)
    obstacles = state.get("obstacles") or []
    ahead = [o for o in obstacles if o["x"] >= pX - 0.1]
    if ahead:
        nxt = min(ahead, key=lambda o: o["x"])
        gap_dx = float(nxt["x"]) - pX
        gap_y  = float(nxt["gapCenterY"])
    else:
        gap_dx = 16.0
        gap_y  = 7.5
    return np.array([
        (pY - 7.5) / 7.5,
        vY / 5.0,
        min(gap_dx, 16.0) / 16.0,
        (gap_y - 7.5) / 7.5,
    ], dtype=np.float32)


# Per-pillar reward when the game's `score` field advances. Bumped from
# the original 5 to make pillar passage a clear milestone signal rather
# than being washed out by per-step shaping (a typical good pillar
# accumulates ~67 units of α·P over 27 steps; +25 puts the event in the
# same order of magnitude without making Q-targets spike unstably).
SCORE_REWARD         = 25.0

# Thread-probability shaping: weight on the geometric P(thread next 2
# pillars) added as a dense per-step reward. `_thread_probability_2pillar`
# returns values in [-1, +1], so α=5 scales per-step shaping to [-5, +5].
THREAD_PROB_ALPHA    = 5.0

# R22 reward bundle (A+B+C): adds continuous within-safe-band gradient
# that thread_prob's plateau (~+0.45 in any "comfortable" state) lacks.
# Each term is sized to ≤ thread_prob's plateau, so it nudges without
# dominating: total per-step alive reward stays in the [+0, +4] range.
#   A. CENTER bonus    — proximity to gap center in the safe band
#   B. TRAJECTORY bonus — current ballistic lands at next gap
#   C. EDGE-RISK penalty — discourages high |vY| near band edges
CENTER_ALPHA        = 1.0   # × in-band-center weight; 0 = disabled
TRAJECTORY_ALPHA    = 1.0   # × on-glide-path weight
EDGE_RISK_ALPHA     = 0.5   # × edge-with-velocity penalty (NEGATIVE contribution)
# Distance inside the safe-band edge at which edge_risk_penalty ramps from
# 0 to 1. 0.5 world units ≈ Anna's body half-width — a state where her
# extent already touches the edge gets full risk.
_EDGE_RISK_REACH    = 0.5

# Safety buffer: extra distance from any collision surface (top/bot
# pillar walls, ground, ceiling). Used uniformly by both the RL reward
# (likelihood estimation) and the expert tree-search sim — every
# clearance check in this module reads it through _body_extents /
# _safe_gap_band / _safe_world_band.
#
# Note: the original benchmark (hard mode A+B fixes) picked 0.20 because
# `_Y_GAP_*_BASE` was inflated by 0.15-0.16 wu (used stale Anna body
# extents that excluded the cap dome). After updating the bases to
# match the renderer's accurate geometry (1.34 / 1.85), the buffer
# became pure conservativeness rather than a fudge factor. We dropped
# to 0.05 so the EFFECTIVE safe band matches the old empirical result
# (gap_top ≈ +1.30, gap_bot ≈ -1.80) while the constants now mean what
# their names say. Net expert/reward behavior unchanged within 0.05 wu.
_SAFETY_BUFFER       = 0.05


def _lock_viewport():
    """Force the page to 1134x793 with deviceScaleFactor=2. Idempotent —
    safe to call repeatedly. Required because CLIP, _state_label thresholds,
    and gap detection are calibrated for that resolution."""
    cdp("Emulation.setDeviceMetricsOverride",
        width=1134, height=793, deviceScaleFactor=2, mobile=False)


class FlappyEnv:
    """Gym-like wrapper. Action: {0, 1}.

    Observation shape depends on `pixel_format`:
      • "gray84" (default): (4, 84, 84) float32, grayscale, 4 stacked frames
      • "rgb128"           : (12, 128, 128) float32, RGB, 4 frames × 3 channels
    The new RGB-128 pipeline is used by QNet(in_channels=12, input_hw=128)
    via train_dagger (R21+)."""

    def __init__(self, shaping=False, use_screencast=False, use_state_wedge=False,
                 death_dump_dir=None, death_dump_window=15,
                 pixel_format=PIXEL_FORMAT_GRAY84):
        _lock_viewport()
        _install_warn_hook()
        self._frames = deque(maxlen=FRAME_STACK)
        self._shaping = shaping
        self._use_screencast = use_screencast
        self._use_state_wedge = use_state_wedge
        _format_dispatch = {
            PIXEL_FORMAT_GRAY84:    _to_84,
            PIXEL_FORMAT_RGB128:    _to_rgb_128,
            PIXEL_FORMAT_SALIENT128: _to_salient_128,
            PIXEL_FORMAT_PERFECT128: _to_perfect_128,
            PIXEL_FORMAT_PIGGYBACK_VPN: _to_piggyback_vpn,
        }
        if pixel_format not in _format_dispatch:
            raise ValueError(f"unknown pixel_format: {pixel_format}")
        self._pixel_format = pixel_format
        self._to_input = _format_dispatch[pixel_format]
        # Live death-frame dumper. When death_dump_dir is set, every death
        # writes the trailing `death_dump_window` frames + per-step actions
        # + per-step agent_state to disk as a PNG strip + JSON sidecar.
        # Useful for post-mortem of policy failures during long training.
        self._death_dump_dir = death_dump_dir
        if death_dump_dir is not None:
            pathlib.Path(death_dump_dir).mkdir(parents=True, exist_ok=True)
        self._death_buffer = deque(maxlen=death_dump_window)
        # Absolute tick the next step() should reach; anchored in reset().
        self._target_tick = None
        self._d1_samples = deque(maxlen=200)
        if use_screencast:
            # JPEG decode is ~3-5 ms faster per frame than PNG on the env
            # hot path. The encoder was originally trained on PNG-decoded
            # data, but in deployment VPN sees JPEG-compressed screencast
            # frames anyway via the same pipeline — the small per-pixel
            # diff from 4:2:0 chroma subsampling matters less than the
            # per-step latency, and supervised retraining on JPEG-collected
            # data closed that distribution-shift gap (VPN_d).
            _start_screencast(format="jpeg", quality=85)
        self._grab = _grab_rgb_screencast if use_screencast else _grab_rgb
        # Sanity check: if asked for the state wedge, confirm it's available.
        if use_state_wedge:
            s = _agent_state()
            if s is None:
                raise RuntimeError(
                    "use_state_wedge=True but window.__agentState is undefined. "
                    "Make sure the dev build with the wedge in main.ts is loaded."
                )
        # Formats that render the mask from agent_state need the wedge.
        if (pixel_format in (PIXEL_FORMAT_PERFECT128, PIXEL_FORMAT_PIGGYBACK_VPN)
                and not use_state_wedge):
            raise ValueError(
                f"{pixel_format} requires use_state_wedge=True "
                "(the mask is rendered from window.__agentState).")

    def _stack(self):
        # gray84: each frame is (84, 84) → stack along new axis → (4, 84, 84).
        # rgb128: each frame is (3, 128, 128) → concat channels → (12, 128, 128).
        if self._pixel_format == PIXEL_FORMAT_RGB128:
            return np.concatenate(list(self._frames), axis=0)
        return np.stack(list(self._frames), axis=0)

    def _state(self, arr):
        """Return one of 'GAME' / 'TITLE' / 'GAMEOVER'. Prefers the wedge
        (mode int → label) when available, falls back to pixel detection."""
        if self._use_state_wedge:
            s = _agent_state()
            if s is not None:
                m = s.get("mode")
                return {1: "GAME", 0: "TITLE", 2: "GAMEOVER"}.get(m, "GAMEOVER")
        return _state_label(arr)

    def _reach_game(self, deadline_s=6.0):
        # Belt-and-braces: send BOTH click_at_xy (mousedown -> game's
        # jumpJustPressed) AND slow_press (Space -> jumpStarted via keys set).
        # Either alone has failed in different browser/focus states; one of
        # the two reliably advances the state machine.
        #
        # Recovery layers, applied in order when the basic input dance fails:
        #   1. Force-reset hook: js sets window.__forceReset = true; the
        #      game side (main.ts) honours it on the next physics tick and
        #      jumps straight to Title, bypassing DEATH_DELAY_FRAMES and
        #      the two-press Title-transition requirement.
        #   2. Page reload: if the rAF loop appears dead (game tick not
        #      advancing across a 250 ms probe), reload the tab and let the
        #      wedge re-initialise.
        t0 = time.time()
        iter_count = 0
        last_tick = None
        while time.time() - t0 < deadline_s:
            arr = self._grab()
            st = self._state(arr)
            if st == "GAME":
                return True, arr
            # Loop-dead detector: probe `tick` twice with a small gap. If
            # both reads return the same value, the game's rAF loop has
            # stopped firing and no amount of input will advance it.
            if self._use_state_wedge and iter_count > 0:
                s1 = _agent_state()
                t1 = (s1 or {}).get("tick") if s1 else None
                if t1 is not None and t1 == last_tick:
                    time.sleep(0.25)
                    s2 = _agent_state()
                    t2 = (s2 or {}).get("tick") if s2 else None
                    if t2 is not None and t2 == t1:
                        print(f"[_reach_game] game tick frozen at {t1}; reloading page")
                        try:
                            js("window.location.reload()")
                        except Exception:
                            pass
                        time.sleep(3.0)   # wait for reload + game init
                        # Reset the absolute-tick anchor since the page (and
                        # window.__agentState.tick counter) just restarted.
                        self._target_tick = None
                        continue
                last_tick = t1
            # Escalation: after 2 unsuccessful input cycles, use the
            # game-side force-reset hook to bypass the state machine.
            if iter_count >= 2 and st == "GAMEOVER":
                try:
                    js("window.__forceReset = true;")
                except Exception:
                    pass
                time.sleep(0.20)
                iter_count += 1
                continue
            if st == "GAMEOVER":
                time.sleep(0.55)        # GAME OVER 30-frame input cooldown
                click_at_xy(*CENTER)
                _slow_press()
                time.sleep(0.30)
            else:  # TITLE
                click_at_xy(*CENTER)
                _slow_press()
                time.sleep(0.30)
            iter_count += 1
        return False, arr

    def reset(self):
        click_at_xy(*CENTER)
        time.sleep(0.30)
        ok, arr = self._reach_game()
        if not ok:
            raise RuntimeError("FlappyEnv.reset(): could not reach GAME state within deadline")
        # Drain any death warns from the start-up jitter
        _latest_new_death()
        # Reset the per-pillar score tracker. Read the game's score now so
        # any pre-existing pillar credit (e.g. continuing from a paused state)
        # is treated as the baseline rather than triggering a phantom +5.
        if self._use_state_wedge:
            s = _agent_state()
            self._prev_score = int((s or {}).get("score") or 0)
            # Reuse the wedge read above to anchor the absolute tick target —
            # avoids a second CDP roundtrip on the first step() of the episode.
            self._target_tick = int((s or {}).get("tick") or 0) + _ENV_TICKS_PER_STEP
        else:
            s = None
            self._prev_score = 0
            self._target_tick = None
        # Drop any cached agent_state from the previous episode — defensive
        # so a stale value can't leak into the first step() of this episode.
        self.last_agent_state = None
        self._death_buffer.clear()
        if self._pixel_format in (PIXEL_FORMAT_PERFECT128,
                                   PIXEL_FORMAT_PIGGYBACK_VPN):
            global _PERFECT_STATE_CACHE
            _PERFECT_STATE_CACHE = s if s is not None else _agent_state()
        f = self._to_input(arr)
        self._frames.clear()
        for _ in range(FRAME_STACK):
            self._frames.append(f)
        return self._stack()

    def step(self, action):
        if self._use_state_wedge:
            self._target_tick += _ENV_TICKS_PER_STEP
            try:
                tick_reached, gap_ms = _step_jump_and_wait_until(
                    action == 1, self._target_tick)
                # Drift guard: if Python's d1 outruns the per-step slack
                # (>1 tick / 16 ms), re-anchor so the "ticks owed" backlog
                # doesn't grow unbounded — drop a frame once, don't chase.
                if tick_reached - self._target_tick > 1:
                    self._target_tick = tick_reached
                # Filter: -1 sentinel (first call after page load) AND reset
                # outliers (window.__lastReplyTime persists across reset(),
                # so the first step of each episode sees gap ≈ reset duration
                # ~400-600 ms). 100 ms = 2× the 50 ms cycle budget; legit
                # per-step d1 is well under, episode-boundary spikes are well
                # over.
                if 0 <= gap_ms < 100:
                    self._d1_samples.append(float(gap_ms))
            except TimeoutError:
                # Stall — fall through to grab whatever frame we have and
                # let the death detector / state read decide whether the
                # episode is dead. Avoids hard-crashing a long run.
                pass
        else:
            if action == 1:
                _slow_press()
            else:
                time.sleep(HOLD_MS / 1000)   # match the slow_press cadence
        # perfect128 derives every pixel from agent_state, so the RGB
        # grab is dead weight (~5-15 ms saved per step). piggyback_vpn
        # still needs the RGB for the supervised training buffer.
        arr = None if self._pixel_format == PIXEL_FORMAT_PERFECT128 else self._grab()
        d = _latest_new_death()
        done = d is not None
        # Cache the wedge read so train()'s aux capture / viz can reuse it via
        # `env.last_agent_state` instead of doing a second CDP round-trip. Set
        # to None when wedge is off or we're done.
        self.last_agent_state = None
        # Reward structure (BOTH modes, intentionally): NO terminal death
        # penalty. Anna's episode always ends in death, so a constant
        # negative terminal would just shift every Q by a near-constant
        # amount without adding directional info. Survival is incentivised
        # by per-step positive rewards (threading-prob plateau ≈ +2.25,
        # score +25 per pillar passed) — longer episodes accumulate more.
        # The "doom approaching" signal comes from `_thread_probability_2pillar`
        # saturating at -1 BEFORE the death frame (so policy learns to
        # avoid states from which all strategies fail).
        if self._shaping and self._use_state_wedge:
            reward = 0.0
            if not done:
                self.last_agent_state = _agent_state()
                ag = self.last_agent_state
                # R22 multi-term shaping. Threading-prob is the dominant
                # signal; A/B/C add continuous gradient within the safe
                # band (where thread-prob saturates at +0.45). All four
                # are computed from the same wedge snapshot — one CDP
                # read for the lot.
                reward += THREAD_PROB_ALPHA   * _thread_probability_2pillar(ag)
                reward += CENTER_ALPHA        * _center_bonus(ag)
                reward += TRAJECTORY_ALPHA    * _trajectory_bonus(ag)
                reward -= EDGE_RISK_ALPHA     * _edge_risk_penalty(ag)
                if ag is not None:
                    cur_score = int(ag.get("score") or 0)
                    if cur_score > self._prev_score:
                        reward += SCORE_REWARD * (cur_score - self._prev_score)
                        self._prev_score = cur_score
        else:
            # Unshaped: per-step survival bonus; terminal is 0 (no penalty).
            reward = 0.0 if done else 0.10
        # perfect128/piggyback_vpn read state from _PERFECT_STATE_CACHE
        # rather than doing a second CDP read. Reuse the shaping fetch
        # if present, otherwise fetch once here. On done=True we KEEP
        # the previous cache — live state has mode=2 (GAMEOVER) which
        # _render_target_2d short-circuits to an all-bg mask, so the
        # death frame would otherwise render as solid black in the viz.
        if self._pixel_format in (PIXEL_FORMAT_PERFECT128,
                                   PIXEL_FORMAT_PIGGYBACK_VPN):
            global _PERFECT_STATE_CACHE
            if not done:
                if self.last_agent_state is None:
                    self.last_agent_state = _agent_state()
                _PERFECT_STATE_CACHE = self.last_agent_state
        # PIGGYBACK_VPN death-frame mismatch guard: the cached state is from
        # the LIVE pre-death step but `arr` is the post-death RGB. Suppress
        # the buffer push so the (RGB, mask, wedge) triple isn't temporally
        # misaligned. The mask still renders from the cache for the viz.
        if done and self._pixel_format == PIXEL_FORMAT_PIGGYBACK_VPN:
            global _PIGGYBACK_SUPPRESS_NEXT_PUSH
            _PIGGYBACK_SUPPRESS_NEXT_PUSH = True
        f = self._to_input(arr)
        self._frames.append(f)
        if self._death_dump_dir is not None:
            self._death_buffer.append((f, int(action), self.last_agent_state))
            if done:
                self._dump_death()
        return self._stack(), float(reward), bool(done)

    def _dump_death(self):
        """Write the trailing window of frames + actions + agent_state for the
        episode that just ended. PNG strip (frames left-to-right) + JSON sidecar."""
        if not self._death_buffer:
            return
        try:
            from PIL import Image  # lazy import — only paid when dumping
        except ImportError:
            return
        import json
        # Convert each stored frame to a HWC uint8 image. The stored entry
        # is the latest single frame (not the stack):
        #   gray84 → 2-D (H, W)        → uint8
        #   rgb128 → 3-D (3, H, W) CHW → uint8 (H, W, 3) after transpose
        frames = []
        for b in self._death_buffer:
            f = np.asarray(b[0])
            if f.ndim == 3:               # (3, H, W) → (H, W, 3)
                f = (f.transpose(1, 2, 0) * 255).astype(np.uint8)
            else:                          # (H, W) grayscale
                f = (f * 255).astype(np.uint8)
            frames.append(f)
        H, W = frames[0].shape[:2]
        if frames[0].ndim == 3:
            strip = np.zeros((H, len(frames) * (W + 2) - 2, 3), dtype=np.uint8)
        else:
            strip = np.zeros((H, len(frames) * (W + 2) - 2), dtype=np.uint8)
        for k, fr in enumerate(frames):
            strip[:, k*(W+2):k*(W+2)+W] = fr
        ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time()*1e6) % 1_000_000:06d}"
        png_path  = pathlib.Path(self._death_dump_dir) / f"death_{ts}.png"
        json_path = png_path.with_suffix(".json")
        Image.fromarray(strip).save(png_path)
        meta = {
            "timestamp": ts,
            "frames": len(self._death_buffer),
            "actions": [int(b[1]) for b in self._death_buffer],
            "agent_states": [
                {k: v for k, v in (ag or {}).items()
                 if k in ("playerY", "playerVelocityY", "worldOffset", "score", "mode")}
                if ag else None
                for _, _, ag in self._death_buffer
            ],
        }
        with open(json_path, "w") as fp:
            json.dump(meta, fp, indent=2)


def _pick_device():
    """Pick the torch device. CUDA > CPU; MPS is opt-in only via the
    BU_DEVICE=mps env var because empirically class-weighted
    cross-entropy on MPS produces 0-loss / no-update behaviour from
    epoch 2 onward (PyTorch 2.11; QNet at 222k params, batch 64). CPU
    runs the full BC pipeline in ~10 minutes which is fine for our
    scale, and inference per agent step is well under the screencast
    frame interval — neither path is a real bottleneck."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    forced = os.environ.get("BU_DEVICE", "").lower()
    if forced == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if forced in ("cpu", ""):
        return torch.device("cpu")
    return torch.device(forced)


def _release_step_memory():
    """End-of-episode cleanup: drop Python-side garbage and tell the MPS
    allocator to return cached pages to the OS.

    Without this, MPS holds GPU memory in its private cache indefinitely
    even after every tensor has gone out of scope. macOS counts that as
    'compressed footprint' and at some point its jetsam policy SIGKILLs
    the process — we've seen this kill long-running RL training around
    the 60-90 min mark with no Python-side OOM signal.

    Call once per episode. Costs a few ms; saves runs."""
    gc.collect()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _warn_if_no_mps_watermark():
    """Print a warning if PYTORCH_MPS_HIGH_WATERMARK_RATIO isn't set when
    we're about to run a long MPS workload. Without the cap, MPS holds
    cache up to ~170% of system memory by default — virtually guaranteed
    to trigger macOS jetsam on multi-hour training. Launchers should set
    this env var BEFORE importing torch (it's read at MPS init time)."""
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return
    if not os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO"):
        print("[WARN] PYTORCH_MPS_HIGH_WATERMARK_RATIO not set — MPS cache "
              "may grow until jetsam kills the process. Recommended: set "
              "env vars to 0.3/0.2 BEFORE torch import in your launcher.")


class QNet(nn.Module):
    """Standard Atari-DQN architecture (Mnih et al. 2015): 32→64→64 conv
    channels, 512-unit fc layer, ~1.68M params. Original repo used a
    half-width version (16→32→32, fc 128, ~222K params) which trained
    faster but plateaued at val_jP=24% — i.e. it found the right *jump
    timing* (recall 87 %) but couldn't learn *when not to jump*
    (precision 24 %). The bigger network gives the convnet enough
    capacity to disambiguate jump-needed from no-jump-needed pixel
    states, which is the failure mode that capped BC at ~10 s avg life."""

    HIDDEN_DIM = 512  # default for raw-pixel pipelines (gray84, rgb128)

    def __init__(self, n_actions=2, in_channels=FRAME_STACK, input_hw=84,
                 hidden_dim=None):
        """Atari-style 32→64→64 conv backbone. `input_hw` may be an int (for
        square inputs, e.g. 84) or a (H, W) tuple (for widescreen-aspect
        inputs like the rgb128 pipeline's 128×208). Flatten dim is auto-
        computed from a dummy forward pass.

        `hidden_dim` overrides the class default 512 — useful for salient
        pipelines where the input is already class-segmented and the FC1
        layer doesn't need 512 units to disambiguate raw pixel patterns."""
        super().__init__()
        self.hidden_dim = hidden_dim if hidden_dim is not None else self.HIDDEN_DIM
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        H, W = (input_hw, input_hw) if isinstance(input_hw, int) else input_hw
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, H, W)
            n_flat = self._conv_features(dummy).flatten(1).shape[1]
        self.fc1   = nn.Linear(n_flat, self.hidden_dim)
        self.fc2   = nn.Linear(self.hidden_dim, n_actions)

    def _conv_features(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return F.relu(self.conv3(x))

    def features(self, x):
        """Conv→fc1 stack producing the HIDDEN_DIM hidden vector. Used by
        QNetAux and ResidualQNet to avoid re-implementing the backbone."""
        return F.relu(self.fc1(self._conv_features(x).flatten(1)))

    def forward(self, x):
        return self.fc2(self.features(x))


class QNetAux(QNet):
    """QNet plus an auxiliary regression head, used for representation
    learning during BC. The aux head sits on the 512-dim fc1 representation
    and predicts physical state targets (see `_aux_target_from_state`):
    playerY, playerVelocityY, gap_dx, gap_y — all normalised to roughly
    [-1, 1].

    At train time `forward_aux(x)` returns BOTH the action logits (used for
    cross-entropy supervision) and the aux predictions (used for MSE
    supervision). The combined loss forces the convnet to learn features
    that linearly predict velocity / altitude / gap position, even though
    only action is needed at deploy.

    At deploy time, callers use plain `forward(x)` (inherited from QNet)
    and the aux head is dead weight — never executed. A `QNetAux`
    state_dict can be loaded into a regular `QNet` via strict=False; the
    `aux_*` keys are ignored. Conversely, a `QNet` checkpoint loads into
    `QNetAux` cleanly because the inherited param names match exactly,
    and the new `aux_*` params init randomly."""

    def __init__(self, n_actions=2, in_channels=FRAME_STACK, input_hw=84,
                 n_aux=_AUX_DIM, aux_hidden=64, hidden_dim=None):
        super().__init__(n_actions=n_actions, in_channels=in_channels,
                         input_hw=input_hw, hidden_dim=hidden_dim)
        self.n_aux = n_aux
        self.aux_fc1 = nn.Linear(self.hidden_dim, aux_hidden)
        self.aux_fc2 = nn.Linear(aux_hidden, n_aux)

    def forward_aux(self, x):
        """Return (action_logits, aux_pred). Use during training only —
        deployment should call forward() (inherited) which skips the aux
        path entirely."""
        h = self.features(x)
        action = self.fc2(h)
        aux = self.aux_fc2(F.relu(self.aux_fc1(h)))
        return action, aux


class QNetAuxCompact(nn.Module):
    """Compact QNet+aux for encoder-frontended pipelines.

    With a frozen perception encoder (VPN at anna IoU 97%) the policy
    input is already class-segmented, so the FC1 doesn't need to
    disambiguate raw pixel patterns. But the input grid is large
    (128×208) and the salient mask is highly redundant — most cells are
    background/ground. The R27/R28/R30 line ran a too-tiny h=32 head on
    the full 16,896-d flatten; this variant takes the opposite tack: a
    stride-2 third conv plus AdaptiveAvgPool to 4×4 compresses the
    feature map to 1024 dims, then a modest 128-unit FC1. The aux head
    rides on that 128-d representation, supplying physics-aware
    supervision (playerY, vY, gap_dx, gap_y) — the same inductive bias
    QNetAux uses to amplify R3's raw-pixel pipeline.

    ~218k params total (8.2k+33k+37k conv backbone + 131k fc1 + 258 fc2
    + 8.5k aux). About 1/8 of R3's QNetAux (gray84, h=512, 1.72M) and
    about 3× R30's mini-net but with the FC1 capacity restored."""

    def __init__(self, n_actions=2, in_channels=FRAME_STACK,
                 input_hw=(128, 208), n_aux=_AUX_DIM,
                 hidden_dim=128, aux_hidden=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=2)
        # Plain AvgPool — MPS doesn't support AdaptiveAvgPool2d when
        # input is not divisible by output (conv3 output is 6×11).
        self.pool  = nn.AvgPool2d(kernel_size=2, stride=2)
        H, W = (input_hw, input_hw) if isinstance(input_hw, int) else input_hw
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, H, W)
            n_flat = self.pool(self._conv_features(dummy)).flatten(1).shape[1]
        self.fc1   = nn.Linear(n_flat, hidden_dim)
        self.fc2   = nn.Linear(hidden_dim, n_actions)
        self.aux_fc1 = nn.Linear(hidden_dim, aux_hidden)
        self.aux_fc2 = nn.Linear(aux_hidden, n_aux)

    def _conv_features(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return F.relu(self.conv3(x))

    def features(self, x):
        return F.relu(self.fc1(self.pool(self._conv_features(x)).flatten(1)))

    def forward(self, x):
        return self.fc2(self.features(x))

    def forward_aux(self, x):
        h = self.features(x)
        return self.fc2(h), self.aux_fc2(F.relu(self.aux_fc1(h)))


class SalientEncoder(nn.Module):
    """U-Net mapping 128×208 RGB → 4-class segmentation mask.
    Trained against `_render_target_2d` outputs (perfect 2D state-rendered
    masks) so it learns to invert the 3D perspective + filter background
    noise in one step.

    Channel base controls capacity:
      base=16 → ~117k params   (plateaued at anna IoU=16% at 128×208)
      base=32 → ~468k params   (good at 128×208 → anna IoU=25%;
                                   underfit at 256×416 → anna IoU=12%)
      base=48 → ~1.05M params  (current default at 256×416 — 35 ms
                                   inference, 15 ms margin under tick)
      base=64 → ~1.85M params  (too slow for tick: 49.4 ms pipeline)"""

    @staticmethod
    def _block(c_in, c_out):
        # BatchNorm added at the higher capacity to stabilize training —
        # without it the larger net's logits drift unbounded under focal
        # loss, same failure mode the 117k variant hit.
        return nn.Sequential(
            nn.Conv2d(c_in,  c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def __init__(self, base=48, use_skips=True):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        self._use_skips = use_skips
        # Encoder: 3 levels, 2× downsample between each.
        self.enc1 = self._block(3,   c1)            # 128 × 208
        self.enc2 = self._block(c1,  c2)            #  64 × 104
        self.enc3 = self._block(c2,  c3)            #  32 ×  52
        # Decoder. With skips the dec blocks take 2× channels (upsampled +
        # skip concatenated); without skips they take 1× (upsampled only).
        # use_skips=False turns the U-Net into a pure bottleneck auto-
        # encoder — the decoder must reconstruct output-frame geometry
        # from the latent rather than copying input-frame detail through
        # the skips. This matters because the encoder's task is a 3D→2D
        # PROJECTION INVERSION: an object at input-(x,y) maps to a
        # different output-(x,y), so skip connections (which copy
        # features at the *same* (x,y)) anchor features to the wrong
        # place. Diagnostic confirmed: Anna sits ~147px off between the
        # 3D frame and the 2D target; pillars are offset perspective-
        # dependently.
        self.up2  = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = self._block(c2 * (2 if use_skips else 1), c2)
        self.up1  = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = self._block(c1 * (2 if use_skips else 1), c1)
        self.out  = nn.Conv2d(c1, 4, 1)             # 4-class logits

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        if self._use_skips:
            d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        else:
            d2 = self.dec2(self.up2(e3))
            d1 = self.dec1(self.up1(d2))
        return self.out(d1)


class ViewParsingEncoder(nn.Module):
    """View Parsing Network for the 3D→2D projection-inversion encoder.

    The SalientEncoder (U-Net) plateaued because skip connections copy
    features at the same (x,y) — fine for same-view segmentation, wrong
    for our task: an object in the 3D-perspective input frame lands at a
    *different* (x,y) in the 2D side-view target (diagnostic: Anna ~147px
    off, pillars offset perspective-dependently). Ablation confirmed
    skips cause over-prediction (FP halved when removed) but removing
    them alone trades FP for FN — a plain bottleneck only does *local*
    remapping.

    VPN (Pan et al. 2020, "Cross-view Semantic Segmentation") replaces
    skips with a View Relation Module: an MLP over the *flattened*
    spatial grid at the bottleneck. Because it's a dense layer over
    H·W positions, it can map feature at input-position i to output-
    position j for any (i, j) — a global, learned reprojection with no
    spatial-locality assumption. The MLP weights are shared across
    channels and batch, so it stays cheap.

      encoder: 4 conv blocks, 4 downsamples → 16×26 bottleneck
      VRM:     MLP over the 416-position grid (per-channel, shared)
      decoder: 3 conv blocks, 3 upsamples → 128×208 (policy input res),
               NO skip connections. Output stops at policy resolution
               so the deployment path skips a downstream interpolate,
               AND the env-loop perfect-mask render at this resolution
               is shared with the policy's _to_perfect_128 input.

    All ops (Conv, ConvTranspose, BatchNorm, ReLU, MaxPool, Reshape,
    Gemm) are ONNX-standard and WebGPU-supported for browser deploy.

    base=32 → ~2.1M params. Input must be 256×416 (→ 16×26 bottleneck)."""

    @staticmethod
    def _block(c_in, c_out):
        return nn.Sequential(
            nn.Conv2d(c_in,  c_out, 3, padding=1),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )

    def __init__(self, base=32, bottleneck_hw=(16, 26)):
        super().__init__()
        b = base
        c1, c2, c3, c4 = b, b * 2, b * 4, b * 8
        bh, bw = bottleneck_hw
        hw = bh * bw                                # 416 spatial positions
        self._bottleneck_hw = bottleneck_hw

        # Encoder: 4 blocks, a 2× max-pool before each of 2,3,4 + one
        # more pool into the bottleneck (4 pools total: 256→16, 416→26).
        self.enc1 = self._block(3,  c1)             # 256 × 416
        self.enc2 = self._block(c1, c2)             # 128 × 208
        self.enc3 = self._block(c2, c3)             #  64 × 104
        self.enc4 = self._block(c3, c4)             #  32 ×  52
        #                       max_pool             →  16 ×  26

        # View Relation Module: MLP over the flattened bottleneck grid.
        # Linear acts on the last dim (H·W) so it mixes spatial positions,
        # shared across channels + batch — this is the global reprojection.
        self.vrm_fc1 = nn.Linear(hw, hw)
        self.vrm_fc2 = nn.Linear(hw, hw)

        # Decoder: 3 upsamples back to 128×208, NO skip connections.
        # Output stops at the policy's input resolution — eliminates the
        # downstream F.interpolate(256→128) and lets the policy consume
        # VPN's mask directly, AND lets _to_piggyback_vpn share a single
        # render with _to_perfect_128 (both at 128×208).
        self.up4  = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.dec4 = self._block(c3, c3)             #  32 ×  52
        self.up3  = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec3 = self._block(c2, c2)             #  64 × 104
        self.up2  = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec2 = self._block(c1, c1)             # 128 × 208 — output
        self.out  = nn.Conv2d(c1, 4, 1)             # 4-class logits

        # Multi-task wedge regression head on the post-VRM bottleneck.
        # Predicts (playerY_norm, vY_norm, gap_dx_norm, gap_y_norm) —
        # the same 4-d target QNetAux's aux head uses. Forces the conv
        # backbone to encode game geometry, not just per-pixel class
        # labels. Only consulted via forward_with_wedge() at training;
        # forward() (deploy path) doesn't touch it, so existing inference
        # pipelines stay identical. AdaptiveAvgPool(1) is divisible-safe
        # for MPS since input is already a fixed (Hb, Wb) bottleneck.
        self.wedge_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),                # (B, c4, 1, 1)
            nn.Flatten(),                            # (B, c4)
            nn.Linear(c4, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, _AUX_DIM),                # (B, 4)
        )

    def _trunk(self, x):
        """Shared encoder + VRM. Returns post-VRM bottleneck (B, c4, Hb, Wb)."""
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))
        z  = F.max_pool2d(e4, 2)                    # (B, c4, 16, 26)

        # View Relation Module — flatten spatial, MLP-mix, reshape back.
        B, C, Hb, Wb = z.shape
        z = z.reshape(B, C, Hb * Wb)
        z = F.relu(self.vrm_fc1(z))
        z = self.vrm_fc2(z)
        return z.reshape(B, C, Hb, Wb).contiguous()

    def _decode(self, z):
        """Decoder pass: post-VRM bottleneck → 4-class logits at 128×208
        (the policy input resolution — see ctor comment)."""
        d4 = self.dec4(self.up4(z))
        d3 = self.dec3(self.up3(d4))
        d2 = self.dec2(self.up2(d3))
        return self.out(d2)

    def forward(self, x):
        return self._decode(self._trunk(x))

    def forward_with_wedge(self, x):
        """Used at training only. Returns (mask_logits, wedge_pred)."""
        z = self._trunk(x)
        return self._decode(z), self.wedge_head(z)


class DynamicsModel(nn.Module):
    """World-model dynamics: predict the next single frame f_{t+1} given
    the 4-frame stack s_t and action a_t.

    Why this is the right shape: in our env, s_{t+1} is just s_t shifted
    by one with a new frame appended on the right (deque maxlen=4). The
    three "old" frames in s_{t+1} are exact copies of s_t[1:] — no
    prediction needed. Only the *newest* frame is novel and depends on
    the action. So the model predicts that single 4-class (H, W) mask.

    Architecture: small U-Net (skip connections appropriate here — input
    and output ARE spatially aligned, unlike the VPN encoder's projection
    inversion task). Action conditioning via broadcast: a ∈ {0, 1} becomes
    a constant H×W channel concatenated with the 4 input channels → 5-ch
    input."""

    @staticmethod
    def _block(c_in, c_out):
        return nn.Sequential(
            nn.Conv2d(c_in,  c_out, 3, padding=1),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )

    def __init__(self, base=32):
        super().__init__()
        c1, c2, c3 = base, base * 2, base * 4
        # 4 frame channels + 1 action channel = 5
        self.enc1 = self._block(5,  c1)             # 128 × 208
        self.enc2 = self._block(c1, c2)             #  64 × 104
        self.enc3 = self._block(c2, c3)             #  32 ×  52
        self.up2  = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.dec2 = self._block(c2 * 2, c2)
        self.up1  = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.dec1 = self._block(c1 * 2, c1)
        self.out  = nn.Conv2d(c1, 4, 1)             # 4-class next-frame logits

    def forward(self, s, a):
        """s: (B, 4, H, W) frame stack;  a: (B,) int 0/1.
        Returns (B, 4, H, W) class logits for the new frame f_{t+1}."""
        B, _, H, W = s.shape
        a_ch = a.view(B, 1, 1, 1).float().expand(B, 1, H, W)
        x = torch.cat([s, a_ch], dim=1)              # (B, 5, H, W)
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


def _strip_aux_state_dict(net):
    """Return CPU-tensor state dict with aux_* keys stripped. Used at save
    time so the deployed file is a plain QNet — callers don't need to know
    QNetAux exists or pass strict=False."""
    return {k: v.cpu() for k, v in net.state_dict().items()
            if not k.startswith("aux_")}


def _save_supervision(path, supervision):
    """Persist the supervision deque as a single compressed .npz. Three
    arrays: states (N, C, H, W) uint8, actions (N,) int64, aux (N, K)
    float32 — aux key omitted when any entry's aux is None. Uses
    savez_compressed because uint8 frames compress ~50% in zlib."""
    if not supervision:
        return
    states  = np.stack([x[0] for x in supervision])
    actions = np.array([x[1] for x in supervision], dtype=np.int64)
    aux_list = [x[2] for x in supervision]
    kwargs = {"states": states, "actions": actions}
    if all(x is not None for x in aux_list):
        kwargs["aux"] = np.stack(aux_list).astype(np.float32)
    np.savez_compressed(path, **kwargs)


def _load_supervision(path):
    """Inverse of _save_supervision. Returns a list of (s_uint8, action,
    aux) tuples ready to feed into a deque.extend(). Returns [] if path
    doesn't exist."""
    if not pathlib.Path(path).exists():
        return []
    z = np.load(path)
    states  = z["states"]
    actions = z["actions"]
    aux     = z["aux"] if "aux" in z.files else None
    return [
        (states[i], int(actions[i]), (aux[i] if aux is not None else None))
        for i in range(len(states))
    ]


class ResidualQNet(nn.Module):
    """Residual Policy Learning (Silver et al. 2018, Johannink et al. 2019).
    BC base is FROZEN; a tiny residual head learns Q-corrections via RL.
    Final Q = base_Q + residual_Q. The residual head's last layer is zero-
    initialised so the policy starts EXACTLY at BC and can only diverge
    as RL finds genuine improvements. This is the structural fix for the
    failure mode we hit with DAgger / DQfD / SQIL — those methods updated
    the BC weights themselves, so RL-driven Q-restructuring kept overwriting
    BC's useful priors. Here BC's parameters never move, so the residual
    can degrade only if its own weights drift, and at worst the policy
    falls back to the base."""

    def __init__(self, base_qnet, n_actions=2, hidden=64):
        super().__init__()
        self.base = base_qnet
        for p in self.base.parameters():
            p.requires_grad = False
        self.res_fc1 = nn.Linear(self.base.HIDDEN_DIM, hidden)
        self.res_fc2 = nn.Linear(hidden, n_actions)
        # Zero-init the OUTPUT layer so residual=0 at step 0 → Q == base_Q.
        nn.init.zeros_(self.res_fc2.weight)
        nn.init.zeros_(self.res_fc2.bias)

    def forward(self, x):
        with torch.no_grad():
            h = self.base.features(x)
            base_q = self.base.fc2(h)
        res = self.res_fc2(F.relu(self.res_fc1(h)))
        return base_q + res


class ReplayBuffer:
    def __init__(self, capacity=10_000, uint8_storage=False):
        # gray84 entries: (4, 84, 84) float32 → ~225 KB/entry, 10k ≈ 2.25 GB.
        # rgb128 entries: (12, 128, 128) float32 → ~1.5 MB/entry, 10k ≈ 15 GB.
        # For rgb128 set uint8_storage=True — frames stored as uint8 in memory
        # (×4 smaller) and converted to float32 at sample time.
        self._buf    = deque(maxlen=capacity)   # FIFO self-play
        self._pinned = []                        # never-evicted (e.g. demos)
        self._uint8  = uint8_storage

    def _maybe_quantize(self, s):
        if not self._uint8:
            return s
        # No-op if already uint8 — lets the caller pre-quantize and pass
        # the same buffer to multiple consumers without re-multiplying.
        return s if s.dtype == np.uint8 else (s * 255.0).astype(np.uint8)

    def _maybe_dequantize(self, s_b):
        return (s_b.astype(np.float32) / 255.0) if self._uint8 else s_b

    def push(self, s, a, r, s2, d, aux=None):
        self._buf.append((self._maybe_quantize(s), a, r,
                          self._maybe_quantize(s2), d, aux))

    def push_pinned(self, s, a, r, s2, d, aux=None):
        self._pinned.append((self._maybe_quantize(s), a, r,
                             self._maybe_quantize(s2), d, aux))

    def sample(self, batch_size, pinned_frac=0.25):
        """Sample a batch. If pinned transitions exist, allocate up to
        `pinned_frac` of the batch to them — guarantees demo experience is
        in every gradient update regardless of self-play eviction.

        Returns (s, a, r, s2, d, aux). `aux` is a (B, K) float32 array if
        EVERY sampled transition carries an aux target, else None — callers
        that requested aux supervision can assert it's not None."""
        n_main = batch_size
        n_pinned = 0
        if self._pinned:
            target_pinned = int(round(batch_size * pinned_frac))
            n_pinned = min(target_pinned, len(self._pinned))
            n_main = batch_size - n_pinned
            if n_main > len(self._buf):
                # Self-play buffer too small — take more from pinned.
                shortfall = n_main - len(self._buf)
                extra = min(shortfall, len(self._pinned) - n_pinned)
                n_pinned += extra
                n_main -= extra
        main_items   = random.sample(self._buf, n_main) if n_main > 0 else []
        pinned_items = random.sample(self._pinned, n_pinned) if n_pinned > 0 else []
        items = main_items + pinned_items
        s_b  = self._maybe_dequantize(np.stack([x[0] for x in items])).astype(np.float32, copy=False)
        a_b  = np.array([x[1] for x in items], dtype=np.int64)
        r_b  = np.array([x[2] for x in items], dtype=np.float32)
        s2_b = self._maybe_dequantize(np.stack([x[3] for x in items])).astype(np.float32, copy=False)
        d_b  = np.array([x[4] for x in items], dtype=np.float32)
        aux_list = [x[5] for x in items]
        if all(a is not None for a in aux_list):
            aux_b = np.stack(aux_list).astype(np.float32, copy=False)
        else:
            aux_b = None
        return s_b, a_b, r_b, s2_b, d_b, aux_b

    def __len__(self):
        return len(self._buf) + len(self._pinned)

    def n_main(self):
        return len(self._buf)

    def n_pinned(self):
        return len(self._pinned)

    def save(self, path, aux=None):
        """Persist the buffer as a single .npz. Stacks all entries into 5
        contiguous arrays (sb, a, r, s2, d) so loading is one mmap-friendly
        call. Saves uint8-quantized states to keep file size bounded
        (~50 MB for 5 k entries vs ~1.1 GB raw float32).

        If `aux` is supplied (shape (n, K) or list of K-vectors, one per
        transition in `self._buf` order), an extra 'aux' key is added to
        the npz. Old loaders ignore unknown keys — backward compatible."""
        n = len(self._buf)
        if n == 0:
            return
        # Infer the per-frame shape from the first stored entry so both
        # gray84 ((4,84,84)) and rgb128 ((12,128,128)) pipelines work.
        sample_s = self._buf[0][0]
        frame_shape = sample_s.shape   # e.g. (4, 84, 84) or (12, 128, 128)
        s_arr  = np.empty((n, *frame_shape), dtype=np.uint8)
        s2_arr = np.empty((n, *frame_shape), dtype=np.uint8)
        a_arr  = np.empty(n, dtype=np.int64)
        r_arr  = np.empty(n, dtype=np.float32)
        d_arr  = np.empty(n, dtype=np.float32)
        per_entry_aux = []
        for i, entry in enumerate(self._buf):
            s, a_, r, s2, d = entry[:5]
            ent_aux = entry[5] if len(entry) > 5 else None
            # Already-uint8 entries (uint8_storage=True) → copy as-is.
            # Float32-entries (legacy gray84) → quantize.
            s_arr[i]  = s  if s.dtype == np.uint8  else (s  * 255.0).astype(np.uint8)
            s2_arr[i] = s2 if s2.dtype == np.uint8 else (s2 * 255.0).astype(np.uint8)
            a_arr[i]  = a_
            r_arr[i]  = r
            d_arr[i]  = d
            per_entry_aux.append(ent_aux)
        kwargs = dict(s=s_arr, a=a_arr, r=r_arr, s2=s2_arr, d=d_arr)
        # Explicit aux= param wins; otherwise persist per-entry aux when EVERY
        # entry carries one.
        if aux is not None:
            aux_arr = np.asarray(aux, dtype=np.float32)
            if len(aux_arr) != n:
                raise ValueError(f"aux length {len(aux_arr)} != buffer length {n}")
            kwargs["aux"] = aux_arr
        elif all(a is not None for a in per_entry_aux):
            kwargs["aux"] = np.stack(per_entry_aux).astype(np.float32, copy=False)
        np.savez(path, **kwargs)

    def _materialize_entry(self, s_byte, a_, r_, s2_byte, d_, aux_):
        """Convert disk-format uint8 frames to the in-memory representation
        (uint8 if self._uint8 else float32 in [0,1])."""
        if self._uint8:
            s_arr  = s_byte
            s2_arr = s2_byte
        else:
            s_arr  = s_byte.astype(np.float32) / 255.0
            s2_arr = s2_byte.astype(np.float32) / 255.0
        return (s_arr, int(a_), float(r_), s2_arr, bool(d_),
                aux_.astype(np.float32) if aux_ is not None else None)

    def load(self, path):
        """Inverse of save(). Pushes loaded transitions onto the FIFO self-play
        buffer; if the file holds more than `capacity`, only the most recent
        entries survive (deque eviction). Carries 'aux' if present in the npz."""
        data = np.load(path)
        s_arr  = data["s"];  a_arr = data["a"];  r_arr = data["r"]
        s2_arr = data["s2"]; d_arr = data["d"]
        aux_arr = data["aux"] if "aux" in data.files else None
        for i in range(len(a_arr)):
            self._buf.append(self._materialize_entry(
                s_arr[i], a_arr[i], r_arr[i], s2_arr[i], d_arr[i],
                aux_arr[i] if aux_arr is not None else None))

    def load_pinned(self, path):
        """Load transitions into the pinned section (never evicted). Use for
        DQfD-style demonstrations that should appear in every gradient batch.
        Carries 'aux' if present in the npz. Accepts a string path OR a list
        of paths — multiple corpora are concatenated into one pinned set."""
        if isinstance(path, (list, tuple)):
            for p in path:
                self.load_pinned(p)
            return
        data = np.load(path)
        s_arr  = data["s"];  a_arr = data["a"];  r_arr = data["r"]
        s2_arr = data["s2"]; d_arr = data["d"]
        aux_arr = data["aux"] if "aux" in data.files else None
        for i in range(len(a_arr)):
            self._pinned.append(self._materialize_entry(
                s_arr[i], a_arr[i], r_arr[i], s2_arr[i], d_arr[i],
                aux_arr[i] if aux_arr is not None else None))


def _linear_decay(start, end, t, horizon):
    """Linearly interpolate `start` → `end` over [0, horizon]. Saturates at
    `end` once `t >= horizon`. Shared by the exploration ε schedule, the
    BC/Q-mix α schedule, and the DAgger β schedule."""
    frac = min(t / max(1, horizon), 1.0)
    return start + (end - start) * frac


def _epsilon(step, eps_start=1.0, eps_end=0.05, decay_steps=5_000):
    return _linear_decay(eps_start, eps_end, step, decay_steps)


# --- Live agent-view visualization (HTTP server) ---------------------------
# Stands up a tiny HTTP server inside the training process. Open the URL it
# prints in a browser tab and watch the agent's POV in real time:
#   * 4 stacked grayscale frames (the network's actual input)
#   * chosen action this step (NO-OP / JUMP)
#   * Q-values for both actions
#   * episode/step counters

_VIZ_HTML_PATH = pathlib.Path(__file__).parent / "agent_view.html"


def _read_viz_html():
    """Read the viz page from disk on every call so HTML edits take effect on
    the next page-reload without needing to restart the training process.
    Falls back to a minimal placeholder if the file is missing."""
    try:
        return _VIZ_HTML_PATH.read_bytes()
    except FileNotFoundError:
        return (b"<!doctype html><body style='font-family:sans-serif;padding:20px'>"
                b"agent_view.html not found at " + str(_VIZ_HTML_PATH).encode() +
                b"</body>")


_VIZ_INSTANCES = {}   # port -> _AgentVizServer (singleton per port)


class _AgentVizServer:
    """Lightweight HTTP server publishing the latest (frame_stack, action, ...)
    so a browser tab can render the agent's POV in real time. Singleton per
    port — multiple constructors return the same instance so train()→eval()
    transitions don't disconnect the viz tab."""

    def __new__(cls, port=8200):
        if port in _VIZ_INSTANCES:
            return _VIZ_INSTANCES[port]
        inst = super().__new__(cls)
        _VIZ_INSTANCES[port] = inst
        return inst

    def __init__(self, port=8200):
        if hasattr(self, "_inited") and self._inited:
            return
        self._inited = True
        self.port = port
        self._latest = {"frames": None, "raw": None,
                        "action": None, "q0": None, "q1": None,
                        "episode": None, "step": None, "epsilon": None,
                        "reward": None, "ret": None, "playerY": None, "gapY": None,
                        # Online BC / DAgger training metrics (None when not training).
                        "bc_step": None, "bc_train_loss": None,
                        "bc_val_loss": None, "bc_val_acc": None,
                        "bc_val_jR": None, "bc_val_jP": None,
                        "bc_status": None, "bc_beta": None}
        self._lock = threading.Lock()
        self._server = None
        self._thread = None
        # Build server
        viz = self
        class _H(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/" or self.path == "/index.html":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(_read_viz_html())
                elif self.path.startswith("/state.json"):
                    with viz._lock:
                        body = json.dumps(viz._latest).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404); self.end_headers()
            def log_message(self, *args, **kwargs):
                pass  # quiet
        self._server = HTTPServer(("127.0.0.1", port), _H)
        self._thread = threading.Thread(target=self._server.serve_forever,
                                         daemon=True)
        self._thread.start()
        # Background worker for the heavy viz work (PNG encode + base64
        # of the encoder input + 4 mask frames per env step, ~10-15 ms).
        # The env loop's update() now just snapshots arrays and enqueues;
        # this thread does the encoding off the env-loop critical path.
        # Bounded queue + put_nowait → never blocks env loop; if the
        # worker falls behind we drop frames (cosmetic only).
        self._job_queue = queue.Queue(maxsize=4)
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()
        print(f"[viz] open http://127.0.0.1:{port}/ in a new tab to watch the agent")

    def _worker_loop(self):
        """Consume (frame_stack, raw_frame) jobs, do PNG/base64 work,
        update the shared dict. Off the env loop critical path."""
        while True:
            try:
                fs, rf = self._job_queue.get()
            except Exception:
                continue
            upd = {}
            try:
                if rf is not None:
                    buf = io.BytesIO()
                    Image.fromarray(rf, mode="RGB").save(buf, format="PNG")
                    upd["raw"] = base64.b64encode(buf.getvalue()).decode()
                if fs is not None:
                    arr = fs
                    # rgb128 → reshape (N·3, H, W) into (N, H, W, 3) for PIL RGB
                    if arr.ndim == 3 and arr.shape[0] >= 6 and arr.shape[0] % 3 == 0:
                        N = arr.shape[0] // 3
                        rgb = arr.reshape(N, 3, arr.shape[1], arr.shape[2]) \
                                 .transpose(0, 2, 3, 1)
                        frames_iter = ((rgb[i] * 255).astype(np.uint8) for i in range(N))
                        mode = "RGB"
                    else:
                        frames_iter = ((arr[i] * 255).astype(np.uint8) for i in range(arr.shape[0]))
                        mode = "L"
                    frames_b64 = []
                    for img_arr in frames_iter:
                        buf = io.BytesIO()
                        Image.fromarray(img_arr, mode=mode).save(buf, format="PNG")
                        frames_b64.append(base64.b64encode(buf.getvalue()).decode())
                    upd["frames"] = frames_b64
            except Exception as e:
                print(f"[viz worker] encode error: {e}")
                continue
            if upd:
                with self._lock:
                    self._latest.update(upd)

    def update(self, frame_stack=None, raw_frame=None, action=None, q_values=None,
               episode=None, step=None, epsilon=None, reward=None, ret=None,
               playerY=None, gapY=None,
               bc_step=None, bc_train_loss=None, bc_val_loss=None,
               bc_val_acc=None, bc_val_jR=None, bc_val_jP=None,
               bc_status=None, bc_beta=None):
        """Push latest data. frame_stack shape:
          • (4, 84, 84)    gray84  — 4 stacked grayscale frames
          • (12, 128, 128) rgb128  — 4 frames × 3 RGB channels, channel-first
        raw_frame: optional (H, W, 3) uint8 RGB image — the encoder input.
        q_values: tensor or array of shape (2,).

        Heavy work (PNG encodes) is dispatched to the background worker via
        _job_queue.put_nowait — the env loop's only cost is a numpy copy +
        queue put. Scalars are applied to the shared dict inline."""
        # Dispatch heavy frame-encoding work to the worker thread. Copy
        # arrays because callers reuse buffers (especially _LAST_ENCODER_
        # INPUT, which is overwritten on every env step).
        if frame_stack is not None or raw_frame is not None:
            fs_copy = frame_stack.copy() if frame_stack is not None else None
            rf_copy = raw_frame.copy()   if raw_frame   is not None else None
            try:
                self._job_queue.put_nowait((fs_copy, rf_copy))
            except queue.Full:
                pass   # viz fell behind; drop the frame (cosmetic only)

        # Scalars are cheap to apply inline.
        upd = {}
        if action is not None:
            upd["action"] = int(action)
        if q_values is not None:
            try:
                qv = q_values.detach().cpu().numpy().reshape(-1)
            except AttributeError:
                qv = np.asarray(q_values).reshape(-1)
            upd["q0"] = float(qv[0])
            upd["q1"] = float(qv[1])
        for k, v in [("episode", episode), ("step", step),
                     ("epsilon", epsilon), ("reward", reward),
                     ("ret", ret), ("playerY", playerY), ("gapY", gapY),
                     ("bc_step", bc_step),
                     ("bc_train_loss", bc_train_loss),
                     ("bc_val_loss", bc_val_loss),
                     ("bc_val_acc", bc_val_acc),
                     ("bc_val_jR", bc_val_jR),
                     ("bc_val_jP", bc_val_jP),
                     ("bc_beta", bc_beta)]:
            if v is not None:
                # NaN floats stringify as "NaN" which JSON.parse rejects;
                # surface them as null instead.
                import math
                if isinstance(v, float) and math.isnan(v):
                    upd[k] = None
                elif isinstance(v, (int, float, np.floating)):
                    upd[k] = float(v)
                else:
                    upd[k] = v
        if bc_status is not None:
            upd["bc_status"] = str(bc_status)

        with self._lock:
            self._latest.update(upd)

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server = None


def train(total_episodes=100, log_path="/tmp/flappy_train_log.csv",
          weights_path=None, warmup=500,
          init_weights_path=None, eps_start=1.0, eps_end=0.05,
          decay_steps=5_000, shaping=False,
          replay_path=None, replay_capacity=10_000,
          use_screencast=False, optimizer_path=None, lr=1e-4,
          lr_final=None,        # if set, cosine-anneal lr → lr_final over total_episodes
          weight_decay=0.0,
          demos_path=None, pinned_demos_path=None,
          use_state_wedge=False, viz_port=None,
          sqil=False, sqil_pinned_frac=0.5,
          residual=False, residual_hidden=64,
          aux_weight=0.0, aux_hidden=64,
          best_checkpoint=True, best_window=20,
          death_dump_dir=None,
          reset_optimizer=False):
    """Train DQN. If `init_weights_path` is set, warm-start the online net
    (useful for continuation). If `replay_path` is set, load the replay buffer
    from that .npz on entry (if it exists) and save back to it on exit so
    trajectory data persists across runs. If `optimizer_path` is set, the Adam
    optimizer's m/v moments are loaded on entry and saved on exit so momentum
    survives across train() calls (avoids per-round destabilization).

    `eps_start` / `eps_end` / `decay_steps` control the exploration schedule.
    If `shaping=True`, the env adds a per-step gap-alignment bonus.
    If `use_screencast=True`, the env reads frames from Page.startScreencast
    instead of Page.captureScreenshot — flicker-free for a watching user."""
    if weights_path is None:
        weights_path = str(_ensure_dir(_MODEL_DIR) / "flappy_qnet.pt")
    env       = FlappyEnv(shaping=shaping, use_screencast=use_screencast,
                          use_state_wedge=use_state_wedge,
                          death_dump_dir=death_dump_dir)
    viz       = _AgentVizServer(port=viz_port) if viz_port else None
    device    = _pick_device()
    _warn_if_no_mps_watermark()
    print(f"train: device={device}")
    if residual:
        if init_weights_path is None:
            raise ValueError("residual=True requires init_weights_path (frozen BC base)")
        base_state = torch.load(init_weights_path, map_location=device)
        base_online = QNet().to(device)
        base_target = QNet().to(device)
        base_online.load_state_dict(base_state)
        base_target.load_state_dict(base_state)
        online = ResidualQNet(base_online, hidden=residual_hidden).to(device)
        target = ResidualQNet(base_target, hidden=residual_hidden).to(device)
        # Mirror residual head weights: zero on both at start.
        target.load_state_dict(online.state_dict())
        n_res = sum(p.numel() for p in online.parameters() if p.requires_grad)
        n_base = sum(p.numel() for p in online.base.parameters())
        print(f"residual mode: BC base FROZEN ({n_base} params), residual head TRAINABLE ({n_res} params)")
        print(f"  loaded frozen base from {init_weights_path}")
    else:
        if aux_weight > 0:
            online = QNetAux(aux_hidden=aux_hidden).to(device)
            target = QNetAux(aux_hidden=aux_hidden).to(device)
            n_aux_params = sum(p.numel() for n, p in online.named_parameters()
                               if n.startswith("aux_"))
            print(f"aux supervision ON: aux_weight={aux_weight} aux_hidden={aux_hidden} "
                  f"({n_aux_params} extra trainable params; stripped at save)")
        else:
            online = QNet().to(device)
            target = QNet().to(device)
        if init_weights_path is not None:
            # strict=False so a plain QNet BC checkpoint loads cleanly into
            # QNetAux (the aux_* keys initialize randomly).
            online.load_state_dict(
                torch.load(init_weights_path, map_location=device),
                strict=(aux_weight == 0),
            )
            print(f"warm-started online net from {init_weights_path}")
        target.load_state_dict(online.state_dict())
    target.eval()
    rb        = ReplayBuffer(capacity=replay_capacity)
    if replay_path is not None and pathlib.Path(replay_path).exists():
        rb.load(replay_path)
        print(f"loaded {len(rb)} transitions from {replay_path}")
    if demos_path is not None and pathlib.Path(demos_path).exists():
        before = len(rb)
        rb.load(demos_path)
        if sqil:
            # r=+1 on non-terminals teaches imitation via Q-learning. Drop
            # terminals — r=+1 at done=True would teach Q(death)=+1.
            n_dropped = _sqil_relabel_in_place(rb._buf)
            if n_dropped:
                print(f"  SQIL: dropped {n_dropped} terminal demo transitions")
        n_loaded = len(rb) if sqil else len(rb) - before
        print(f"loaded {n_loaded} demo transitions from {demos_path}")
    if pinned_demos_path is not None:
        # Accept either a single path or a list — multiple corpora are
        # concatenated into the pinned set so the policy sees a mix in
        # every gradient batch (e.g. [normal, hardmode]).
        _pp = pinned_demos_path if isinstance(pinned_demos_path, (list, tuple)) \
              else [pinned_demos_path]
        _pp = [p for p in _pp if pathlib.Path(p).exists()]
        if _pp:
            rb.load_pinned(_pp if len(_pp) > 1 else _pp[0])
            if sqil:
                n_dropped = _sqil_relabel_in_place(rb._pinned)
                if n_dropped:
                    print(f"  SQIL: dropped {n_dropped} terminal pinned-demo transitions")
            print(f"loaded {rb.n_pinned()} PINNED demo transitions from {_pp}")
    opt       = optim.Adam([p for p in online.parameters() if p.requires_grad],
                           lr=lr, weight_decay=weight_decay)
    if reset_optimizer:
        # Skip the load even if the file exists — Adam starts fresh with
        # m=v=0. Use this when the gradient distribution is materially
        # different from the previous round (reward formula change, new
        # training env distribution, etc.) so stale momentum doesn't pull
        # weights in directions calibrated for the old setup.
        print(f"Adam state RESET (m=v=0, fresh moments)")
    elif optimizer_path is not None and pathlib.Path(optimizer_path).exists():
        opt.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
        print(f"loaded optimizer state from {optimizer_path}")

    # Cosine LR annealing: lr → lr_final over total_episodes, stepped once
    # per episode. Use when starting with a high initial lr (aggressive early
    # refinement) and a low final lr (fine convergence near the optimum).
    lr_scheduler = None
    if lr_final is not None:
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=total_episodes, eta_min=lr_final)
        print(f"cosine LR decay: {lr:.1e} → {lr_final:.1e} over {total_episodes} episodes")

    BATCH = 32
    GAMMA = 0.99
    LEARN_EVERY = 4
    SYNC_EVERY = 500

    def eps_now(s):
        return _epsilon(s, eps_start=eps_start, eps_end=eps_end, decay_steps=decay_steps)

    step = 0
    log_rows = []
    log_f = open(log_path, "w", newline="")
    # Rolling-window best-policy tracking. Keep the last `best_window`
    # episode lengths; whenever the rolling avg beats the previous best,
    # snapshot weights to `weights_path + ".best.pt"`. Q-learning has no
    # built-in "remember the best policy" mechanism — final-episode
    # weights can be much worse than peak-of-training weights (we saw
    # this with r1: peaked 39.6s at ep 160, eval at end was 7.4s avg).
    recent_lengths = deque(maxlen=best_window)
    # Parallel CPU snapshots so the saved best.pt is the longest single
    # episode's weights within the winning window (see train_dagger for
    # rationale). ~17 MB at default best_window=20.
    recent_snapshots = deque(maxlen=best_window)
    best_rolling_len = -1.0
    best_single_len  = -1
    best_path = (weights_path + ".best.pt") if best_checkpoint else None
    longest_path = (weights_path + ".longest.pt") if best_checkpoint else None
    # Companion snapshots so a future round can RESUME exactly where the
    # peak was: Adam state + replay buffer captured at the same moment as
    # the best weights. Without these, the next round inherits mismatched
    # (peak weights + post-peak Adam/replay) and Adam's momentum drags
    # the policy back along the descent direction that followed the peak.
    # Empty string if best_checkpoint is False or the corresponding
    # source path was not provided.
    best_opt_path    = (optimizer_path + ".best.pt") if (best_checkpoint and optimizer_path) else None
    best_replay_path = (replay_path    + ".best.npz") if (best_checkpoint and replay_path)   else None
    log = csv.writer(log_f); log.writerow(["episode", "return", "length", "epsilon", "avg_loss"])

    try:
        for ep in range(total_episodes):
            s = env.reset()
            done = False
            ep_return = 0.0
            ep_length = 0
            ep_losses = []
            while not done:
                eps = eps_now(step)
                with torch.no_grad():
                    qv = online(torch.from_numpy(s).unsqueeze(0).to(device))
                if random.random() < eps:
                    a = random.choice([0, 1])
                else:
                    a = int(qv.argmax(dim=1).item())

                s2, r, done = env.step(a)
                # SQIL: online experience pushed with reward 0 (vs demos at +1).
                # Q-learning then favours states from the demo distribution by
                # construction. Death transitions also r=0 (vanilla SQIL) —
                # consistent with the project-wide "no death penalty" choice
                # (Anna always dies eventually; penalising the inevitable adds
                # no directional info beyond the per-step positive reward).
                r_buffer = 0.0 if sqil else r
                # Reuse env.step's wedge read instead of doing a second CDP
                # round-trip. `env.last_agent_state` is None when shaping is
                # off or the env was in done-state — handle both.
                ag = getattr(env, "last_agent_state", None)
                if ag is None and use_state_wedge and (viz is not None or aux_weight > 0):
                    ag = _agent_state()
                aux_now = _aux_target_from_state(ag) if aux_weight > 0 else None
                rb.push(s, a, r_buffer, s2, done, aux_now)

                if viz is not None:
                    # Pull current world state for the viz only — never leaks
                    # into the policy.
                    pY = ag.get("playerY") if ag else None
                    next_gap = None
                    if ag and (ag.get("obstacles") or []):
                        ahead = [o for o in ag["obstacles"] if o["x"] >= ag["worldOffset"] - 0.1]
                        if ahead:
                            next_gap = min(ahead, key=lambda o: o["x"])["gapCenterY"]
                    viz.update(frame_stack=s, action=a, q_values=qv[0],
                               episode=ep, step=ep_length, epsilon=eps,
                               reward=r, ret=ep_return + r,
                               playerY=pY, gapY=next_gap)

                s = s2
                step += 1
                ep_return += r
                ep_length += 1

                if len(rb) > warmup and step % LEARN_EVERY == 0:
                    # SQIL: sample 50/50 (default) from pinned demos vs online
                    # to balance the +1 demo signal against 0/online learning.
                    pinned_frac = sqil_pinned_frac if sqil else 0.25
                    s_b, a_b, r_b, s2_b, d_b, aux_b = rb.sample(BATCH, pinned_frac=pinned_frac)
                    s_t   = torch.from_numpy(s_b).to(device)
                    s2_t  = torch.from_numpy(s2_b).to(device)
                    a_t   = torch.from_numpy(a_b).to(device)
                    r_t   = torch.from_numpy(r_b).to(device)
                    d_t   = torch.from_numpy(d_b).to(device)
                    if aux_weight > 0 and aux_b is not None:
                        logits, aux_pred = online.forward_aux(s_t)
                        aux_t = torch.from_numpy(aux_b).to(device)
                        with torch.no_grad():
                            q_next = target(s2_t).max(dim=1).values
                            q_target = r_t + GAMMA * q_next * (1.0 - d_t)
                        q_pred = logits.gather(1, a_t.unsqueeze(1)).squeeze(1)
                        td_loss = F.smooth_l1_loss(q_pred, q_target)
                        aux_mse = F.mse_loss(aux_pred, aux_t)
                        loss = td_loss + aux_weight * aux_mse
                    else:
                        q_pred = online(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
                        with torch.no_grad():
                            q_next = target(s2_t).max(dim=1).values
                            q_target = r_t + GAMMA * q_next * (1.0 - d_t)
                        loss = F.smooth_l1_loss(q_pred, q_target)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(online.parameters(), 10.0)
                    opt.step()
                    ep_losses.append(loss.item())

                if step % SYNC_EVERY == 0:
                    target.load_state_dict(online.state_dict())

            avg_loss = (sum(ep_losses) / len(ep_losses)) if ep_losses else 0.0
            row = (ep, round(ep_return, 2), ep_length, round(eps, 3), round(avg_loss, 4))
            log.writerow(row); log_f.flush()
            log_rows.append(row)
            if lr_scheduler is not None:
                lr_scheduler.step()
            best_note = ""
            if best_checkpoint:
                recent_lengths.append(ep_length)
                snap = {k: v.detach().cpu().clone()
                        for k, v in online.state_dict().items()
                        if not k.startswith("aux_")}
                recent_snapshots.append(snap)
                if ep_length > best_single_len:
                    best_single_len = ep_length
                    torch.save(snap, longest_path)
                    best_note = (f"  ✦ new longest ep={ep_length} → "
                                 f"{pathlib.Path(longest_path).name}")
                if len(recent_lengths) >= best_window:
                    rolling = sum(recent_lengths) / best_window
                    if rolling > best_rolling_len:
                        best_rolling_len = rolling
                        lens = list(recent_lengths)
                        max_idx = max(range(len(lens)), key=lambda i: lens[i])
                        peak_ep_len = lens[max_idx]
                        torch.save(recent_snapshots[max_idx], best_path)
                        # Snapshot Adam state + replay buffer at the same
                        # moment so a future round can resume from this peak
                        # without component mismatch (see best_*_path comments).
                        if best_opt_path is not None:
                            torch.save(opt.state_dict(), best_opt_path)
                        if best_replay_path is not None:
                            rb.save(best_replay_path)
                        best_note += (f"  ★ new best avg={rolling:.1f}  "
                                      f"(peak-in-window len={peak_ep_len}) → "
                                      f"{pathlib.Path(best_path).name}")
            print(f"ep={ep:3d}  R={ep_return:6.2f}  len={ep_length:3d}  eps={eps:.3f}  loss={avg_loss:.4f}{best_note}")
            _release_step_memory()
    except KeyboardInterrupt:
        print("\ninterrupted — saving checkpoint before exit so training can be resumed")
    finally:
        log_f.close()
        # Save inside finally so SIGINT preserves the in-memory policy.
        torch.save(_strip_aux_state_dict(online), weights_path)
        print(f"saved weights to {weights_path}")
        if replay_path is not None:
            rb.save(replay_path)
            print(f"saved {len(rb)} transitions to {replay_path}")
        if optimizer_path is not None:
            torch.save(opt.state_dict(), optimizer_path)
            print(f"saved optimizer state to {optimizer_path}")
        # Release MPS allocator + Python heap before returning so a
        # subsequent in-session call (training round 2, eval) starts
        # without inheriting fragmented MPS memory from this run.
        _release_step_memory()
    return log_rows


def train_dagger(total_episodes=300, log_path="/tmp/flappy_train_dagger_log.csv",
                 weights_path=None, init_weights_path=None,
                 replay_path=None, replay_capacity=5_000,
                 optimizer_path=None, lr=5e-5, lr_final=1e-6, weight_decay=1e-4,
                 alpha_start=0.9, alpha_end=0.1, warmup_episodes=20,
                 eps_start=0.05, eps_end=0.01, decay_steps=3_000,
                 mixed_mode=True, hard_mode_frac=0.4,
                 use_screencast=True, viz_port=None,
                 aux_weight=1.0, aux_hidden=64,
                 supervision_capacity=20_000,
                 best_checkpoint=True, best_window=20,
                 death_dump_dir=None,
                 pixel_format=PIXEL_FORMAT_SALIENT128,
                 bc_class_weighted=True,
                 hidden_dim=None,
                 target_sync_every=500,
                 grad_clip_norm=10.0,
                 parallel_gradient=False,
                 supervision_path=None,
                 use_double_dqn=False,
                 beta_start=0.0, beta_end=0.0,
                 learn_every=4,
                 model_factory=None,
                 vpn=None, vpn_lr=1e-4, vpn_weight_decay=1e-4,
                 vpn_batch_size=16, vpn_buffer_capacity=10_000,
                 vpn_wedge_coef=5.0, vpn_save_path=None):
    """DAgger + Q-learning hybrid training.

    Combined loss: `α(ep) · BC + (1 − α(ep)) · Q`, where α linearly decays
    from `alpha_start` → `alpha_end`. The first `warmup_episodes` run the
    expert directly (filling the supervision buffer before the model
    starts driving). When `mixed_mode=True`, each episode toggles
    `window.__hardMode` with probability `hard_mode_frac`.

    `pixel_format` selects the input pipeline (salient128 default for R22+,
    rgb128 for R21 reproducibility). When `bc_class_weighted=True` the BC
    cross-entropy is reweighted balanced-style from the supervision buffer's
    action distribution — without this the policy collapses to always-no-jump
    (90% accuracy on imbalanced demos, useless on the actual task)."""
    if weights_path is None:
        weights_path = str(_ensure_dir(_MODEL_DIR) / "flappy_qnet_dagger.pt")
    # Pipeline-specific QNet shape + default FC width derived from
    # pixel_format. Salient128 defaults to a 128-unit FC1 — the input is
    # already class-segmented so the network doesn't need 512 hidden units
    # to disambiguate raw pixel patterns (drops total params from ~9M to
    # ~2.3M without losing spatial precision).
    _shape_by_format = {
        PIXEL_FORMAT_GRAY84:    (FRAME_STACK,     RESIZE,             512),
        PIXEL_FORMAT_RGB128:    (INPUT_C_128,     RESIZE_RGB_HW,      512),
        PIXEL_FORMAT_SALIENT128:(INPUT_C_SALIENT, RESIZE_SALIENT_HW,  128),
        # perfect128/piggyback_vpn have the same tensor shape as
        # salient128 — only the source of the per-pixel class label
        # (and the side-effect of pushing training pairs) differs.
        PIXEL_FORMAT_PERFECT128:(INPUT_C_SALIENT, RESIZE_SALIENT_HW,  128),
        PIXEL_FORMAT_PIGGYBACK_VPN:(INPUT_C_SALIENT, RESIZE_SALIENT_HW, 128),
    }
    if pixel_format not in _shape_by_format:
        raise ValueError(f"unsupported pixel_format: {pixel_format}")
    in_ch, in_hw, default_hidden = _shape_by_format[pixel_format]
    hidden = hidden_dim if hidden_dim is not None else default_hidden
    env       = FlappyEnv(shaping=True, use_screencast=use_screencast,
                          use_state_wedge=True, pixel_format=pixel_format,
                          death_dump_dir=death_dump_dir)
    viz       = _AgentVizServer(port=viz_port) if viz_port else None
    device    = _pick_device()
    _warn_if_no_mps_watermark()
    print(f"train_dagger: device={device}  pixel_format={pixel_format}  "
          f"input=({in_ch}, {in_hw})  hidden_dim={hidden}  "
          f"class_weighted_bc={bc_class_weighted}")
    net_kwargs = dict(in_channels=in_ch, input_hw=in_hw,
                      aux_hidden=aux_hidden, hidden_dim=hidden)
    if model_factory is None:
        model_factory = lambda: QNetAux(**net_kwargs)
    online = model_factory().to(device)
    target = model_factory().to(device)
    if init_weights_path is not None:
        online.load_state_dict(
            torch.load(init_weights_path, map_location=device), strict=False)
        print(f"warm-started online net from {init_weights_path}")
    target.load_state_dict(online.state_dict())
    target.eval()
    n_params = sum(p.numel() for p in online.parameters())
    print(f"QNetAux({pixel_format}) params: {n_params:,}  (~{n_params/1e6:.2f}M)")
    rb = ReplayBuffer(capacity=replay_capacity, uint8_storage=True)
    if replay_path is not None and pathlib.Path(replay_path).exists():
        rb.load(replay_path)
        print(f"loaded {len(rb)} transitions from {replay_path}")
    # Supervision buffer: stores (s_uint8, expert_action, aux) only.
    # Optionally pre-load from disk (R25+) so a short warmup can suffice —
    # the expert is deterministic so warmup data carries cleanly across
    # rounds. Online DAgger relabels still accumulate fresh entries during
    # model-driven episodes.
    supervision = deque(maxlen=supervision_capacity)
    if supervision_path is not None:
        loaded = _load_supervision(supervision_path)
        supervision.extend(loaded)
        if loaded:
            print(f"loaded {len(loaded)} supervision entries from {supervision_path}")
    opt = optim.Adam([p for p in online.parameters() if p.requires_grad],
                     lr=lr, weight_decay=weight_decay)
    if optimizer_path is not None and pathlib.Path(optimizer_path).exists():
        opt.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
        print(f"loaded optimizer state from {optimizer_path}")
    lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=total_episodes, eta_min=lr_final)
    print(f"cosine LR decay: {lr:.1e} → {lr_final:.1e} over {total_episodes} episodes")

    BATCH = 32
    GAMMA = 0.99
    SYNC_EVERY = target_sync_every
    print(f"Q stabilization: target_sync_every={SYNC_EVERY}  grad_clip_norm={grad_clip_norm}  "
          f"learn_every={learn_every}")
    if beta_start > 0.0:
        print(f"β-scheduled DAgger: β = {beta_start:.2f} → {beta_end:.2f} linear over {total_episodes} eps")

    def alpha_now(ep):
        return _linear_decay(alpha_start, alpha_end, ep, total_episodes - 1)

    def beta_now(ep):
        # β-scheduled DAgger: probability of using the expert's action at
        # any given step. β=1.0 = pure expert play, β=0.0 = pure model.
        # beta_start=0.0 disables β-scheduling entirely (legacy behavior).
        if beta_start <= 0.0:
            return 0.0
        return _linear_decay(beta_start, beta_end, ep, total_episodes - 1)

    def sample_supervision(n):
        """Random batch from the supervision buffer. Returns (s_t, a_t, aux_t)
        as torch tensors on the training device, or None if buffer is empty."""
        if len(supervision) == 0 or n <= 0:
            return None
        items = random.sample(supervision, min(n, len(supervision)))
        s_b = np.stack([x[0] for x in items]).astype(np.float32) / 255.0
        a_b = np.array([x[1] for x in items], dtype=np.int64)
        aux_list = [x[2] for x in items]
        s_t = torch.from_numpy(s_b).to(device)
        a_t = torch.from_numpy(a_b).to(device)
        if all(x is not None for x in aux_list):
            aux_b = np.stack(aux_list).astype(np.float32)
            aux_t = torch.from_numpy(aux_b).to(device)
        else:
            aux_t = None
        return s_t, a_t, aux_t

    # Class weights for BC cross-entropy: balanced-style w_c = N / (2 · N_c).
    # Without this, the expert's ~10-30% jump rate lets the model achieve
    # low CE by always predicting no-jump — 90% accuracy, useless policy.
    # Tensor lives on `device`; refreshed periodically as the supervision
    # buffer drifts. Falls back to uniform weights when buffer is empty
    # or single-class (no jumps yet collected).
    class_weights = torch.ones(2, dtype=torch.float32, device=device)

    def refresh_class_weights():
        if not bc_class_weighted or len(supervision) == 0:
            return
        actions = np.fromiter((a for _, a, _ in supervision), dtype=np.int64,
                              count=len(supervision))
        n0 = max(int((actions == 0).sum()), 1)
        n1 = max(int((actions == 1).sum()), 1)
        n  = n0 + n1
        w = torch.tensor([n / (2.0 * n0), n / (2.0 * n1)],
                         dtype=torch.float32, device=device)
        class_weights.copy_(w)

    def bc_ce_loss(logits, targets):
        if bc_class_weighted:
            return _weighted_ce_loss(logits, targets, class_weights)
        return F.cross_entropy(logits, targets)

    # Locks serialize buffer access and model forward/backward when the
    # parallel-gradient worker is running. RLock to keep nesting safe if a
    # future caller re-enters the locked region.
    model_lock  = threading.RLock()
    buffer_lock = threading.RLock()
    stop_event  = threading.Event()
    current_ep        = 0       # current episode index, used by alpha_now via closure
    grad_step_counter = 0       # cumulative gradient steps performed
    recent_losses     = deque(maxlen=200)

    def do_gradient_step(alpha_override=None):
        """Run one DAgger+Q gradient update. Returns the loss scalar, or
        None when buffers aren't populated yet. Shared by the env-step
        inline path, the legacy warmup-end catch-up loop, and the parallel
        worker thread. `alpha_override` is used by catch-up to pin α=0.9."""
        nonlocal grad_step_counter
        with buffer_lock:
            if len(rb) < BATCH or len(supervision) < BATCH:
                return None
            s_b, a_b, r_b, s2_b, d_b, aux_b = rb.sample(BATCH, pinned_frac=0.0)
            sup = sample_supervision(BATCH)
        if sup is None:
            return None
        s_s, a_s, aux_s = sup
        s_q_t = torch.from_numpy(s_b).to(device)
        s2_t  = torch.from_numpy(s2_b).to(device)
        a_q_t = torch.from_numpy(a_b).to(device)
        r_t   = torch.from_numpy(r_b).to(device)
        d_t   = torch.from_numpy(d_b).to(device)
        alpha_val = alpha_override if alpha_override is not None else alpha_now(current_ep)
        with model_lock:
            combined = torch.cat([s_q_t, s_s], dim=0)
            logits_all, aux_all = online.forward_aux(combined)
            logits_q,  logits_s  = logits_all[:BATCH], logits_all[BATCH:]
            aux_pred_q, aux_pred_s = aux_all[:BATCH], aux_all[BATCH:]
            with torch.no_grad():
                if use_double_dqn:
                    # Double DQN (van Hasselt 2015): online net picks the
                    # action, target net evaluates it. Decouples the two
                    # noise sources so max() doesn't compound positively-
                    # biased estimates into runaway Q-magnitudes — the
                    # failure mode that capped R22/R23 at ~45 frames.
                    next_action = online(s2_t).argmax(dim=1, keepdim=True)
                    q_next = target(s2_t).gather(1, next_action).squeeze(1)
                else:
                    q_next = target(s2_t).max(dim=1).values
                q_target = r_t + GAMMA * q_next * (1.0 - d_t)
            q_pred  = logits_q.gather(1, a_q_t.unsqueeze(1)).squeeze(1)
            td_loss = F.smooth_l1_loss(q_pred, q_target)
            aux_q_mse = (F.mse_loss(aux_pred_q, torch.from_numpy(aux_b).to(device))
                         if aux_b is not None else torch.zeros((), device=device))
            q_loss_total = td_loss + aux_weight * aux_q_mse
            bc_ce = bc_ce_loss(logits_s, a_s)
            aux_s_mse = (F.mse_loss(aux_pred_s, aux_s)
                         if aux_s is not None else torch.zeros((), device=device))
            bc_loss_total = bc_ce + aux_weight * aux_s_mse
            loss = alpha_val * bc_loss_total + (1.0 - alpha_val) * q_loss_total
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), grad_clip_norm)
            opt.step()
            grad_step_counter += 1
            sync_now = grad_step_counter % SYNC_EVERY == 0
            if sync_now:
                target.load_state_dict(online.state_dict())
        # refresh_class_weights iterates the full supervision buffer (~20k
        # items, ~5-20 ms) and doesn't touch the model — keep it out of
        # model_lock so the main thread's forward pass isn't blocked.
        if sync_now:
            refresh_class_weights()
        loss_val = float(loss.item())
        recent_losses.append(loss_val)
        return loss_val

    def gradient_worker():
        """Background-thread loop: keep calling do_gradient_step until
        stop_event fires. Brief sleep when buffers aren't ready yet to
        avoid pegging a core spinning on an empty buffer."""
        while not stop_event.is_set():
            if do_gradient_step() is None:
                time.sleep(0.02)

    # Worker spawns at t=0. R24 v1 also did this and the model degraded —
    # but that was attributed (with hindsight) to CPU contention from
    # torch on the main thread, plus R24's lack of β-scheduling making
    # the data narrowly expert-only. R26 v2's design fixes both: the
    # worker runs on MPS (separate compute resource from CPU) and
    # β-scheduling diversifies the buffer over time. Letting the worker
    # train from t=0 gives the model continuous gradient on whatever
    # data is in the buffer right now, instead of bursty catch-up.
    worker_thread = None
    if parallel_gradient:
        worker_thread = threading.Thread(target=gradient_worker,
                                         name="dagger_grad_worker",
                                         daemon=True)
        worker_thread.start()
        print(f"parallel gradient worker started on {device}")

    # ─── VPN piggyback setup ───────────────────────────────────────
    # When `vpn` is passed, train it supervised on the same (RGB,
    # perfect_mask, wedge) triples R39 generates during play. R39's
    # input is the perfect-rendered mask (PERFECT128 pixel format), so
    # the policy and the encoder are independent: R39 keeps its Q-
    # learning recipe unchanged; VPN gets fresh deployment-distribution
    # data for its supervised loss.
    vpn_opt = None
    vpn_buffer = None
    vpn_lock = None
    vpn_stop = None
    vpn_thread = None
    vpn_class_weights = None
    vpn_ce_class_weights = None
    if vpn is not None:
        assert pixel_format == PIXEL_FORMAT_PIGGYBACK_VPN, \
            "VPN piggyback requires PIXEL_FORMAT_PIGGYBACK_VPN " \
            "(use perfect128 if you don't want training pairs collected)"
        vpn.train()
        for p in vpn.parameters():
            p.requires_grad_(True)
        vpn_opt = optim.Adam(vpn.parameters(), lr=vpn_lr,
                              weight_decay=vpn_weight_decay)
        vpn_buffer = deque(maxlen=vpn_buffer_capacity)
        vpn_lock = threading.RLock()
        vpn_stop = threading.Event()
        # Wire the piggyback encoder to push (RGB, state) pairs here.
        # Atomic with the mask render — eliminates temporal mismatch
        # between RGB and label that an env-loop-side push could cause.
        _set_piggyback_vpn_target(vpn_buffer, vpn_lock)
        vpn_class_weights    = torch.tensor([0.3, 1.0, 1.0, 5.0],
                                             dtype=torch.float32, device=device)
        vpn_ce_class_weights = torch.tensor([1.0, 1.0, 1.0, 1.0],
                                             dtype=torch.float32, device=device)
        vpn_grad_step_counter = [0]   # mutable cell for the thread

        def vpn_gradient_step():
            if len(vpn_buffer) < vpn_batch_size:
                return None
            # vpn_lock is the same lock the piggyback encoder uses for
            # appends — must sample under it too.
            with vpn_lock:
                batch = random.sample(vpn_buffer, vpn_batch_size)
            # Each entry: (rgb_uint8, mask_uint8 at 128×208, wedge). The
            # masks + wedges were rendered at push time on the env
            # thread; here we just stack and transfer. Everything after
            # this point is either numpy bulk ops or MPS — both release
            # the GIL during compute.
            rgbs_np  = np.stack([e[0] for e in batch]).astype(np.float32) / 255.0
            masks_np = np.stack([e[1] for e in batch]).astype(np.int64)
            wedges_np = np.stack([e[2] for e in batch])
            x = (torch.from_numpy(rgbs_np).permute(0, 3, 1, 2)
                  .contiguous().to(device))
            if x.shape[2:] != ENCODER_INPUT_HW:
                # Source-resolution RGBs come from the screencast; resize
                # to encoder input. VPN now outputs at 128×208 natively,
                # so the policy-resolution mask label matches its output
                # without further interpolation.
                x = F.interpolate(x, size=ENCODER_INPUT_HW,
                                   mode="bilinear", align_corners=False)
            y = torch.from_numpy(masks_np).to(device)
            w = torch.from_numpy(wedges_np).to(device)
            # vpn is mutated only by this worker thread; no lock needed
            # around forward/backward/step.
            logits, wedge_pred = vpn.forward_with_wedge(x)
            dice = _dice_loss(logits, y, class_weights=vpn_class_weights)
            ce   = _weighted_ce_loss_4d(logits, y, vpn_ce_class_weights)
            mask_loss = dice + 0.2 * ce
            wedge_mse = F.mse_loss(wedge_pred, w)
            loss = mask_loss + vpn_wedge_coef * wedge_mse
            vpn_opt.zero_grad(); loss.backward(); vpn_opt.step()
            vpn_grad_step_counter[0] += 1
            return float(loss.item())

        def vpn_worker():
            # Aggressive throttle to keep MPS mostly free for R39's
            # gradient worker + env-time action-selection forward. At
            # 200 ms between steps the worker runs ~5 grad/s → over a
            # 1 h training run, still ~18k VPN gradient updates, plenty
            # for a 2 M-param net to converge on 2k buffered samples.
            while not vpn_stop.is_set():
                if vpn_gradient_step() is None:
                    time.sleep(0.05)
                    continue
                time.sleep(0.20)

        vpn_thread = threading.Thread(target=vpn_worker,
                                       name="vpn_piggyback_worker",
                                       daemon=True)
        vpn_thread.start()
        n_vpn_params = sum(p.numel() for p in vpn.parameters())
        print(f"VPN piggyback worker started on {device}  "
              f"(params: {n_vpn_params:,}  lr={vpn_lr:.0e}  "
              f"batch={vpn_batch_size}  buf={vpn_buffer_capacity})")
    # ─── end VPN piggyback setup ──────────────────────────────────

    step = 0
    log_rows = []
    log_f = open(log_path, "w", newline="")
    recent_lengths = deque(maxlen=best_window)
    # Parallel deque of CPU-side weight snapshots, one per episode. When
    # a new rolling-best is reached, save the snapshot from the LONGEST
    # episode in the window — not the end-of-window weights. Rationale:
    # weights drift continuously (parallel grad worker + inline updates),
    # so the snapshot at the moment of the window's peak ep is the most
    # faithful capture of "what made these 20 episodes good."
    # CPU clones (~210k params × 4 B ≈ 840 KB per snapshot, 20 = ~17 MB).
    recent_snapshots = deque(maxlen=best_window)
    best_rolling_len = -1.0
    best_path        = (weights_path  + ".best.pt")  if best_checkpoint else None
    best_opt_path    = (optimizer_path + ".best.pt") if (best_checkpoint and optimizer_path) else None
    best_replay_path = (replay_path    + ".best.npz") if (best_checkpoint and replay_path)   else None
    # Global-longest-episode tracker: independent of the rolling-20 window.
    # When a single ep beats every previous ep, snapshot the current weights.
    # Complements .best.pt — single-ep peak vs window-peak — and we eval both.
    longest_path     = (weights_path  + ".longest.pt") if best_checkpoint else None
    best_single_len  = -1
    log = csv.writer(log_f)
    log.writerow(["episode", "return", "length", "epsilon", "alpha", "avg_loss"])

    try:
        for ep in range(total_episodes):
            # Toggle hard mode per-episode for mixed training distribution.
            if mixed_mode:
                use_hard = random.random() < hard_mode_frac
                js(f"window.__hardMode = {'true' if use_hard else 'false'};")
            in_warmup = ep < warmup_episodes

            # Warmup-end catch-up: at the transition, run a batch of
            # gradient updates over all warmup data. Skipping in-episode
            # gradient during warmup means we collected expert demos
            # without training; this catches up the model before it
            # starts driving.
            if (not parallel_gradient and ep == warmup_episodes
                    and len(rb) > BATCH and len(supervision) > BATCH):
                # Compute class weights from the full warmup supervision pool
                # before the catch-up uses them. (Refreshed periodically
                # during model-driven training below.)
                refresh_class_weights()
                print(f"  class weights (no-jump, jump) = "
                      f"({class_weights[0].item():.3f}, {class_weights[1].item():.3f})")
                # 10k updates with α=0.9 (heavy BC, imprint expert imitation).
                # Earlier rounds used 500 — too short; model stayed near-random
                # and died in ~10 frames post-warmup. 10k matches the earlier BC
                # fine-tune's ~4200 from a warm R3 start.
                n_catchup = 10_000
                print(f"warmup done — running {n_catchup} catch-up gradient steps "
                      f"(replay={len(rb)}, supervision={len(supervision)})")
                for _ in range(n_catchup):
                    do_gradient_step(alpha_override=0.9)
                target.load_state_dict(online.state_dict())
                print(f"  catch-up done; first model-driven episode starting")

            # Parallel mode warmup-end: worker has been running gradient
            # since the buffer first hit BATCH-size, so no explicit catch-up.
            if parallel_gradient and ep == warmup_episodes:
                refresh_class_weights()
                print(f"  class weights (no-jump, jump) = "
                      f"({class_weights[0].item():.3f}, {class_weights[1].item():.3f})")
                print(f"  warmup done — model-driven phase starting "
                      f"(worker grad_steps={grad_step_counter})")

            current_ep = ep
            alpha = alpha_now(ep)
            s = env.reset()
            done = False
            ep_return = 0.0
            ep_length = 0
            ep_losses = []
            while not done:
                eps = _epsilon(step, eps_start=eps_start, eps_end=eps_end,
                               decay_steps=decay_steps)
                ag = _agent_state()
                aux_now = _aux_target_from_state(ag) if ag is not None else None
                a_expert = _synthetic_expert_action(ag) if ag is not None else 0
                # Unified expert-action policy: applies during warmup
                # (always) and during β-scheduled DAgger (with probability
                # β(ep)). Skipping the CNN forward when the expert will
                # drive saves ~3 ms/step and avoids Anna drifting during
                # an unused forward pass. beta_now() returns 0.0 when
                # β-scheduling is disabled, so the random draw naturally
                # short-circuits to False.
                use_expert_now = in_warmup or random.random() < beta_now(ep)
                if use_expert_now:
                    a_model, qv = a_expert, None
                else:
                    # model_lock serializes against the worker's backward
                    # when parallel_gradient=True; uncontended otherwise.
                    with model_lock:
                        with torch.no_grad():
                            qv = online(torch.from_numpy(s).unsqueeze(0).to(device))
                    a_model = (random.choice([0, 1]) if random.random() < eps
                               else int(qv.argmax(dim=1).item()))
                a_applied = a_expert if use_expert_now else a_model
                s2, r, done = env.step(a_applied)
                # Pre-quantize once and share the uint8 buffer with both
                # consumers. rb.push is a no-op quantize (already uint8) and
                # supervision skips the redundant multiply.
                s_u8  = (s  * 255.0).astype(np.uint8)
                s2_u8 = (s2 * 255.0).astype(np.uint8)
                with buffer_lock:
                    rb.push(s_u8, a_applied, r, s2_u8, done, aux_now)
                    supervision.append((s_u8, a_expert, aux_now))

                # Viz every env step. The previous "every other step"
                # throttle silently dropped ~50% of viz updates — including
                # roughly half of all JUMP frames — producing the visible
                # artifact "Anna jumps in the frame but the action shows
                # NO-OP" (the JUMP step was simply skipped). 4 PNG encodes
                # per step at 128×208 = ~5-10 ms CPU, well within the
                # 50 ms tick budget. The historic CDP overload concern
                # was at a much higher load.
                if viz is not None:
                    pY = ag.get("playerY") if ag else None
                    next_gap = None
                    if ag and (ag.get("obstacles") or []):
                        ahead = [o for o in ag["obstacles"] if o["x"] >= ag["worldOffset"] - 0.1]
                        if ahead:
                            next_gap = min(ahead, key=lambda o: o["x"])["gapCenterY"]
                    # Viz uses s2 (post-action state) so the displayed
                    # frame matches the action that produced it — i.e.
                    # action=JUMP is shown alongside the frame where
                    # Anna's just-impulsed pose is visible. With s
                    # (pre-action state) it looked misaligned: the
                    # jump-pose appears one env step LATE, paired with
                    # the next decision (NO-OP) instead of the action
                    # that caused it. Outcome-context, not decision-
                    # context — better for watching gameplay.
                    viz.update(frame_stack=s2, action=a_applied,
                               raw_frame=_LAST_ENCODER_INPUT,
                               q_values=(qv[0] if qv is not None else None),
                               episode=ep, step=ep_length, epsilon=eps,
                               reward=r, ret=ep_return + r,
                               playerY=pY, gapY=next_gap,
                               bc_beta=beta_now(ep))

                s = s2
                step += 1
                ep_return += r
                ep_length += 1

                # Inline gradient runs every `learn_every` env steps in
                # serial mode, BUT only on steps where the model drove.
                # Gradient takes ~6-30 ms which delays Python's next
                # `_send_jump_and_read_state` call → Anna's state drifts
                # between the expert's read and env.step apply, breaking
                # the expert's 3-tick decision rhythm. By skipping
                # gradient when use_expert_now=True we tie gradient
                # frequency to the β schedule: rare early (mostly expert)
                # → frequent late (mostly model). The worker handles
                # gradient when parallel_gradient=True.
                if (not parallel_gradient and not in_warmup
                        and not use_expert_now and step % learn_every == 0):
                    loss_val = do_gradient_step()
                    if loss_val is not None:
                        ep_losses.append(loss_val)

                if not parallel_gradient and step % SYNC_EVERY == 0:
                    target.load_state_dict(online.state_dict())
                    refresh_class_weights()

            # Loss reporting: legacy mode accumulates loss inline into
            # ep_losses; parallel mode pulls from the worker's recent_losses
            # ring buffer (snapshot of the most recent ~200 grad steps).
            if parallel_gradient:
                # Snapshot len + list before reading so a concurrent worker
                # append doesn't mid-iterate the deque.
                snap = list(recent_losses)
                avg_loss = (sum(snap) / len(snap)) if snap else 0.0
            else:
                avg_loss = (sum(ep_losses) / len(ep_losses)) if ep_losses else 0.0
            row = (ep, round(ep_return, 2), ep_length, round(eps, 3),
                   round(alpha, 3), round(avg_loss, 4))
            log.writerow(row); log_f.flush()
            log_rows.append(row)
            lr_scheduler.step()
            best_note = ""
            if best_checkpoint and not in_warmup:
                # Skip warmup episodes from rolling-best — they're pure
                # expert play, not the model's actual performance.
                recent_lengths.append(ep_length)
                # Pair: snapshot of weights at THIS episode's end (CPU-side,
                # detached, aux-stripped to match the eventual save format).
                snap = {k: v.detach().cpu().clone()
                        for k, v in online.state_dict().items()
                        if not k.startswith("aux_")}
                recent_snapshots.append(snap)
                # Global-longest tracker (independent of rolling window).
                if ep_length > best_single_len:
                    best_single_len = ep_length
                    torch.save(snap, longest_path)
                    best_note = (f"  ✦ new longest ep={ep_length} → "
                                 f"{pathlib.Path(longest_path).name}")
                if len(recent_lengths) >= best_window:
                    rolling = sum(recent_lengths) / best_window
                    if rolling > best_rolling_len:
                        best_rolling_len = rolling
                        # Within the winning window, pick the longest single
                        # episode's snapshot. argmax over the deque.
                        lens = list(recent_lengths)
                        max_idx = max(range(len(lens)), key=lambda i: lens[i])
                        peak_ep_len = lens[max_idx]
                        torch.save(recent_snapshots[max_idx], best_path)
                        if best_opt_path is not None:
                            torch.save(opt.state_dict(), best_opt_path)
                        if best_replay_path is not None:
                            rb.save(best_replay_path)
                        best_note += (f"  ★ new best avg={rolling:.1f}  "
                                      f"(peak-in-window len={peak_ep_len}) → "
                                      f"{pathlib.Path(best_path).name}")
            d1_str = ""
            if env._d1_samples:
                d1_p50, d1_p95 = np.percentile(env._d1_samples, [50, 95])
                d1_str = f"  d1={d1_p50:4.1f}/{d1_p95:4.1f}ms"
            print(f"ep={ep:3d}  R={ep_return:6.2f}  len={ep_length:3d}  "
                  f"eps={eps:.3f}  α={alpha:.2f}  loss={avg_loss:.4f}{d1_str}"
                  f"{'  [warmup-expert]' if in_warmup else ''}{best_note}")
            _release_step_memory()
    except KeyboardInterrupt:
        print("\ninterrupted — saving checkpoint before exit")
    finally:
        # Stop the gradient worker (if any) BEFORE saving weights so the
        # checkpoint reflects a clean state. The worker holds model_lock
        # while doing backward+step; we wait for it to release before
        # serializing the state dict.
        if worker_thread is not None:
            stop_event.set()
            worker_thread.join(timeout=10.0)
            print(f"  gradient worker stopped (total grad_steps={grad_step_counter})")
        # Stop the VPN piggyback worker — same reason.
        if vpn_thread is not None:
            vpn_stop.set()
            vpn_thread.join(timeout=10.0)
            _set_piggyback_vpn_target(None, None)    # detach module globals
            print(f"  VPN piggyback worker stopped "
                  f"(total grad_steps={vpn_grad_step_counter[0]})")
            if vpn_save_path is not None:
                vpn.eval()
                torch.save({k: v.detach().cpu() for k, v in vpn.state_dict().items()},
                           vpn_save_path)
                print(f"  saved VPN weights to {vpn_save_path}")
        # Always restore normal mode regardless of crash/interrupt.
        js("window.__hardMode = false;")
        log_f.close()
        torch.save(_strip_aux_state_dict(online), weights_path)
        print(f"saved weights to {weights_path}")
        if replay_path is not None:
            rb.save(replay_path)
            print(f"saved {len(rb)} replay transitions to {replay_path}")
        if optimizer_path is not None:
            torch.save(opt.state_dict(), optimizer_path)
            print(f"saved optimizer state to {optimizer_path}")
        if supervision_path is not None and len(supervision) > 0:
            _save_supervision(supervision_path, supervision)
            print(f"saved {len(supervision)} supervision entries to {supervision_path}")
        # Release MPS allocator + Python heap before returning. See note in
        # train()'s finally block.
        _release_step_memory()
    return log_rows


def evaluate(weights_path=None, duration_s=60,
             trace_path="/tmp/flappy_eval_trace.txt", use_screencast=False,
             use_state_wedge=False, viz_port=None):
    if weights_path is None:
        weights_path = str(_MODEL_DIR / "flappy_qnet.pt")
    env = FlappyEnv(use_screencast=use_screencast,
                    use_state_wedge=use_state_wedge)
    viz = _AgentVizServer(port=viz_port) if viz_port else None
    device = _pick_device()
    net = QNet().to(device)
    net.load_state_dict(torch.load(weights_path, map_location=device))
    net.eval()

    deaths = 0
    total_steps = 0
    runs = []   # length of each life
    cur_run = 0
    trace = []  # (step, action, reward)

    s = env.reset()
    t0 = time.time()
    while time.time() - t0 < duration_s:
        with torch.no_grad():
            qv = net(torch.from_numpy(s).unsqueeze(0).to(device))
        a = int(qv.argmax(dim=1).item())
        s2, r, done = env.step(a)
        trace.append((total_steps, a, round(r, 2)))
        if viz is not None:
            ag = _agent_state() if use_state_wedge else None
            pY = ag.get("playerY") if ag else None
            next_gap = None
            if ag and (ag.get("obstacles") or []):
                ahead = [o for o in ag["obstacles"] if o["x"] >= ag["worldOffset"] - 0.1]
                if ahead:
                    next_gap = min(ahead, key=lambda o: o["x"])["gapCenterY"]
            # s2 (post-action state) so the displayed frame matches the
            # action that caused it — same rationale as the train_dagger
            # viz update.
            viz.update(frame_stack=s2, action=a,
                       raw_frame=_LAST_ENCODER_INPUT,
                       q_values=qv[0],
                       episode=deaths, step=cur_run, epsilon=0.0,
                       reward=r, ret=None, playerY=pY, gapY=next_gap)
        s = s2
        total_steps += 1
        cur_run += 1
        if done:
            deaths += 1
            runs.append(cur_run)
            cur_run = 0
            s = env.reset()
    if cur_run > 0:
        runs.append(cur_run)

    with open(trace_path, "w") as f:
        for row in trace:
            f.write(repr(row) + "\n")

    avg_life_steps = (sum(runs) / len(runs)) if runs else 0
    avg_life_s = avg_life_steps * 0.1   # ~10 Hz step rate
    print(f"=== EVAL ===")
    print(f"  duration:   {duration_s}s   total_steps: {total_steps}")
    print(f"  deaths:     {deaths}")
    if runs:
        print(f"  longest:    {max(runs)} steps  (~{0.1*max(runs):.1f}s)")
    else:
        print(f"  no runs")
    print(f"  avg life:   {avg_life_steps:.1f} steps  (~{avg_life_s:.2f}s)")
    print(f"  baseline (v9 scripted): ~4 s avg")
    return runs


def evaluate_endless(weights_path=None, duration_s=None,
                     report_every_s=20.0, use_screencast=False,
                     use_state_wedge=False, viz_port=None,
                     residual=False, residual_hidden=64,
                     model_class=None, pixel_format=None):
    """Greedy rollout that keeps restarting on death. Runs until `duration_s`
    elapses (or forever if None — Ctrl-C to stop). Prints rolling stats every
    `report_every_s`. Set `use_screencast=True` for flicker-free playback.

    For the rgb128 pipeline (R21+), pass `pixel_format='rgb128'` and a
    `model_class` callable that builds the matching QNet, e.g.
    `model_class=lambda: QNet(in_channels=INPUT_C_128, input_hw=128)`."""
    if weights_path is None:
        weights_path = str(_MODEL_DIR / "flappy_qnet.pt")
    if model_class is None:
        model_class = QNet
    if pixel_format is None:
        pixel_format = PIXEL_FORMAT_GRAY84
    env = FlappyEnv(use_screencast=use_screencast,
                    use_state_wedge=use_state_wedge,
                    pixel_format=pixel_format)
    viz = _AgentVizServer(port=viz_port) if viz_port else None
    device = _pick_device()
    if residual:
        net = ResidualQNet(model_class().to(device), hidden=residual_hidden).to(device)
    else:
        net = model_class().to(device)
    # strict=False so a saved (aux-stripped) checkpoint loads cleanly
    # into a QNetAux* model_class — the aux_* params init randomly and
    # are never executed via forward().
    net.load_state_dict(torch.load(weights_path, map_location=device),
                        strict=False)
    net.eval()

    runs = []
    cur_run = 0
    total_steps = 0
    deaths = 0
    last_report = time.time()
    t0 = time.time()

    s = env.reset()
    try:
        while True:
            if duration_s is not None and time.time() - t0 >= duration_s:
                break
            with torch.no_grad():
                qv = net(torch.from_numpy(s).unsqueeze(0).to(device))
            a = int(qv.argmax(dim=1).item())
            s_in = s
            s, r, done = env.step(a)
            if viz is not None:
                ag = _agent_state() if use_state_wedge else None
                pY = ag.get("playerY") if ag else None
                next_gap = None
                if ag and (ag.get("obstacles") or []):
                    ahead = [o for o in ag["obstacles"] if o["x"] >= ag["worldOffset"] - 0.1]
                    if ahead:
                        next_gap = min(ahead, key=lambda o: o["x"])["gapCenterY"]
                viz.update(frame_stack=s_in, action=a, q_values=qv[0],
                           episode=deaths, step=cur_run, epsilon=0.0,
                           reward=r, ret=None, playerY=pY, gapY=next_gap)
            total_steps += 1
            cur_run += 1
            if done:
                deaths += 1
                runs.append(cur_run)
                cur_run = 0
                s = env.reset()
            now = time.time()
            if now - last_report >= report_every_s and runs:
                recent = runs[-20:]
                d1_str = ""
                if env._d1_samples:
                    d1_p50, d1_p95 = np.percentile(env._d1_samples, [50, 95])
                    d1_str = f"  d1={d1_p50:4.1f}/{d1_p95:4.1f}ms"
                print(f"t={now-t0:6.1f}s  deaths={deaths:3d}  steps={total_steps:5d}  "
                      f"longest={max(runs):3d} ({0.1*max(runs):.1f}s)  "
                      f"avg_recent20={sum(recent)/len(recent):.1f} ({0.1*sum(recent)/len(recent):.2f}s)"
                      f"{d1_str}")
                last_report = now
    except KeyboardInterrupt:
        print("\\ninterrupted")
    if cur_run > 0:
        runs.append(cur_run)

    avg = sum(runs) / len(runs) if runs else 0
    print()
    print(f"=== ENDLESS EVAL FINAL ===")
    print(f"  elapsed:   {time.time()-t0:.0f}s   total_steps: {total_steps}")
    print(f"  deaths:    {deaths}")
    print(f"  longest:   {max(runs) if runs else 0} steps  (~{0.1*max(runs) if runs else 0:.1f}s)")
    print(f"  avg life:  {avg:.1f} steps  (~{0.1*avg:.2f}s)")
    if env._d1_samples:
        d1_p50, d1_p95 = np.percentile(env._d1_samples, [50, 95])
        print(f"  d1 p50/p95: {d1_p50:.1f} / {d1_p95:.1f} ms")
    print(f"  baseline (v9 scripted): ~4 s avg")
    return runs


# --- Behavior cloning -------------------------------------------------------
def _runs_from_dones(d_arr):
    """Walk a 1-D done flag array and yield (start, end_exclusive) index
    pairs for each run. A run terminates at (and includes) the death frame
    where d == True; an incomplete trailing run with no death is included."""
    runs = []
    start = 0
    for i, done in enumerate(d_arr):
        if done:
            runs.append((start, i + 1))
            start = i + 1
    if start < len(d_arr):
        runs.append((start, len(d_arr)))
    return runs


def _subsample_long_runs(d_arr, max_per_run):
    """Return a sorted np.int64 array of indices to keep from a dataset,
    capping each run at `max_per_run` evenly-spaced samples. Short runs
    pass through untouched. Always retains the run's last frame so death
    transitions survive subsampling.

    Use case: a single 281 s recording produces ~2800 highly-correlated
    'stable cruise' frames that drown out short, more-diverse runs in
    the same dataset. Subsampling keeps the variety, drops the redundancy."""
    keep = []
    for start, end in _runs_from_dones(d_arr):
        L = end - start
        if max_per_run is None or L <= max_per_run:
            keep.extend(range(start, end))
        else:
            stride = L / max_per_run
            picks = sorted({start + int(i * stride) for i in range(max_per_run)})
            picks = picks[:max_per_run - 1]
            picks.append(end - 1)   # always keep the death frame
            keep.extend(picks)
    return np.array(sorted(set(keep)), dtype=np.int64)


def _bc_health_status(train_loss, val_loss, val_acc):
    """Categorise the train-vs-val signal into a small set of statuses
    for live display. Read-the-gap-of-the-loss heuristic:

    - 'warming up'  — no val measurement yet (NaN)
    - 'underfit'    — both losses high (network can't fit even train)
    - 'overfit'     — train_loss << val_loss (gap > 0.15)
    - 'healthy'     — both losses low and close (val < 0.4, gap < 0.10)
    - 'converging'  — making progress but not yet at 'healthy' thresholds
    """
    if math.isnan(train_loss) or math.isnan(val_loss):
        return "warming up"
    gap = val_loss - train_loss
    if gap > 0.15:
        return "overfit"
    if train_loss > 0.55 and val_loss > 0.55:
        return "underfit"
    if val_loss < 0.4 and abs(gap) < 0.10:
        return "healthy"
    return "converging"


def _augment_batch(x, brightness_max=0.10, shift_w_max=3, shift_h_max=2,
                   pixel_dropout=0.0):
    """Cheap input augmentation for BC: per-sample brightness jitter +
    per-batch integer pixel shift (zero-padded) + optional pixel dropout.
    Expects (B, C, H, W) float32 tensor in [0, 1]; returns same shape.

    Why this set: brightness jitter teaches invariance to subtle screen
    lighting/contrast changes (cheap, near-free). Pixel shift artificially
    expands the spatial state distribution — Anna's pixel position is
    perfectly stable in stable-cruise frames, so shifting nudges the
    network toward "the gap is at any horizontal/vertical pixel" rather
    than memorizing a specific cruise altitude. Pixel dropout (default
    off) zeros a random fraction of pixels per batch as a stronger
    regularizer when the network is overfitting to specific texture
    patterns."""
    B = x.size(0)
    delta = (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * (2 * brightness_max)
    x = (x + delta).clamp(0.0, 1.0)
    sw = int(torch.randint(-shift_w_max, shift_w_max + 1, (1,)).item())
    sh = int(torch.randint(-shift_h_max, shift_h_max + 1, (1,)).item())
    if sw != 0 or sh != 0:
        x = torch.roll(x, shifts=(sh, sw), dims=(-2, -1))
        if sw > 0:   x[..., :, :sw] = 0.0
        elif sw < 0: x[..., :, sw:] = 0.0
        if sh > 0:   x[..., :sh, :] = 0.0
        elif sh < 0: x[..., sh:, :] = 0.0
    if pixel_dropout > 0.0:
        mask = (torch.rand_like(x) >= pixel_dropout).to(x.dtype)
        x = x * mask
    return x


# Stronger augmentation knobs for the regularized BC / DAgger pipeline.
# Used when augment_strong=True is passed to behavior_clone /
# record_demos_synth — wider shifts and 3% pixel dropout fight overfit
# at the bigger 1.69M-param Atari-DQN architecture.
_AUG_STRONG_KWARGS = {
    "brightness_max": 0.12,
    "shift_w_max":    5,
    "shift_h_max":    3,
    "pixel_dropout":  0.03,
}


def _sqil_relabel_in_place(transitions):
    """Drop terminal transitions and rewrite r=+1 on survivors. Mutates the
    container in place — a deque stays a deque (preserving maxlen), a list
    stays a list. Avoids the previous "build new + reassign" pattern which
    held the old + new buffers simultaneously and peaked ~33 GB on a 50 K
    corpus. Preserves any trailing tuple fields (currently `aux`). Returns
    the count of terminals dropped."""
    survivors = []
    for entry in transitions:
        s_, a_, _r, s2_, d_ = entry[:5]
        if d_:
            continue
        survivors.append((s_, a_, 1.0, s2_, d_) + entry[5:])
    n_dropped = len(transitions) - len(survivors)
    transitions.clear()
    transitions.extend(survivors)
    return n_dropped


def _weighted_ce_loss(logits, targets, class_weights):
    """Class-weighted cross-entropy, MPS-safe. PyTorch's
    F.cross_entropy(weight=...) hit a NaN-on-MPS bug with our setup
    (1.7M-param network, weights=[1.0, 8.09]); this manual form sidesteps
    it by computing log_softmax + per-sample weighting directly. Result
    matches F.cross_entropy(weight=, reduction='mean') exactly on CPU."""
    log_probs = F.log_softmax(logits, dim=1)
    nll = F.nll_loss(log_probs, targets, reduction="none")
    sample_w = class_weights[targets]
    return (nll * sample_w).sum() / sample_w.sum().clamp_min(1e-12)


def _dice_loss(logits, targets, n_classes=4, eps=1.0, class_weights=None):
    """Multi-class soft Dice loss for segmentation.

    Dice computes per-class overlap independently: 1 - 2|A∩B| / (|A|+|B|).
    Naturally class-balanced (a rare class still gets equal weight in the
    sum), so it sidesteps the focal-vs-CE imbalance dilemma that plagued
    encoder training (bg/pillar oscillation, anna stuck at <20%).

    `class_weights` is a (C,) tensor — pass it to push a rare class
    (e.g. anna at 0.44% of pixels) harder than the dice-mean default,
    since the model can otherwise average out a poor anna IoU using
    near-perfect bg/ground IoUs.

    Operates on 4D tensors to avoid an MPS-specific autograd error on
    non-contiguous reshapes — `logits` are (B, C, H, W) from a conv net,
    `targets` are (B, H, W) class indices."""
    probs = F.softmax(logits, dim=1)
    onehot = (F.one_hot(targets, num_classes=n_classes)
              .permute(0, 3, 1, 2).contiguous().to(probs.dtype))
    intersect = (probs * onehot).sum(dim=(0, 2, 3))
    denom     = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
    dice = (2.0 * intersect + eps) / (denom + eps)
    loss_per_class = 1.0 - dice
    if class_weights is not None:
        return (loss_per_class * class_weights).sum() / class_weights.sum()
    return loss_per_class.mean()


def _weighted_ce_loss_4d(logits, targets, class_weights):
    """Class-weighted CE on 4D tensors (B,C,H,W) without flattening.

    Same workaround as `_weighted_ce_loss` for the MPS NaN bug in
    F.cross_entropy(weight=...), but stays in 4D to avoid the non-
    contiguous reshape that breaks MPS autograd. Used alongside dice
    loss in encoder training (dice for shape, CE for pixel precision)."""
    log_probs = F.log_softmax(logits, dim=1)
    nll = -log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    sample_w = class_weights[targets]
    return (nll * sample_w).sum() / sample_w.sum().clamp_min(1e-12)


def _focal_ce_loss(logits, targets, gamma=2.0, class_weights=None):
    """Focal loss (Lin et al. 2017) for extreme class imbalance. Down-
    weights confident-and-correct pixels (1-p)^γ → 0 and concentrates
    gradient on hard examples — naturally the rare-class pixels the model
    keeps mis-segmenting. Use over class-weighted CE when:
      • one class is <1% of pixels (anna in our state-render targets), AND
      • aggressive inverse-freq weights cause gradient explosion.
    γ=2.0 is the Lin-paper default. Pair with mild class_weights for an
    extra rare-class boost without the runaway gradients."""
    log_probs = F.log_softmax(logits, dim=1)
    nll = F.nll_loss(log_probs, targets, reduction="none")
    p = (-nll).exp()
    focal_w = (1.0 - p) ** gamma
    if class_weights is not None:
        focal_w = focal_w * class_weights[targets]
    return (focal_w * nll).sum() / focal_w.sum().clamp_min(1e-12)


def behavior_clone(demos_path=None,
                   weights_path=None,
                   init_weights_path=None,
                   epochs=30, batch_size=64, lr=1e-3, val_frac=0.1,
                   patience=0,
                   max_per_run=500, augment=True,
                   augment_strong=False, weight_decay=0.0,
                   aux_weight=0.0, aux_hidden=64):
    """Supervised cross-entropy training of QNet on (state, action) pairs from
    human demos. The QNet's two output logits are interpreted as
    P(no_jump) / P(jump). Class weighting handles the strong jump-imbalance
    (~5% of frames are jumps in our demos).

    `demos_path` accepts either a single path (str / pathlib.Path) or a
    list/tuple of paths — multiple files are concatenated into one buffer
    so back-to-back recording sessions can all train a single BC model.

    `max_per_run` (default 500) caps the contribution of any single
    play-through. If a recording session contains a 2 819-step "mega-run"
    it would otherwise dominate the gradient and bias BC toward stable
    cruise — subsampling preserves diversity. Set to None to disable.

    `augment` (default True) enables per-batch brightness + pixel-shift
    augmentation on the training set only (val stays clean for honest
    metrics). Combats overfitting to the exact pixel layout of cruise
    states; cheap to compute."""
    import sys as _s
    _s.stdout.reconfigure(line_buffering=True)

    if demos_path is None:
        demos_path = list_demo_paths()
        if not demos_path:
            raise RuntimeError(
                f"no demo recordings found in {_DEMO_DIR}. "
                "Record some with run_record_demos.py first."
            )
    if isinstance(demos_path, (list, tuple)):
        demos_paths = [str(p) for p in demos_path]
    else:
        demos_paths = [str(demos_path)]
    if not demos_paths:
        raise RuntimeError("behavior_clone: empty demos_path list")
    if weights_path is None:
        weights_path = str(_ensure_dir(_MODEL_DIR) / "flappy_qnet_bc.pt")

    rb = ReplayBuffer(capacity=1_000_000)
    aux_chunks = []           # parallel to rb._buf — None entries if any file has no aux
    aux_present_count = 0     # how many files actually carried aux targets
    for p in demos_paths:
        before = len(rb)
        rb.load(p)
        n_loaded = len(rb) - before
        print(f"  loaded {n_loaded} transitions from {p}")
        # Sniff for an 'aux' key in this file. If aux_weight==0 we still
        # collect it (so loaders can switch on later), but if any file is
        # missing it and aux_weight>0 we'll error later.
        with np.load(p) as data:
            if "aux" in data.files:
                aux_chunks.append(np.asarray(data["aux"], dtype=np.float32))
                aux_present_count += 1
            else:
                aux_chunks.append(None)
    n_total_raw = len(rb)
    if n_total_raw == 0:
        raise RuntimeError(f"no demos found in any of {demos_paths}")

    aux_full = None
    if aux_weight > 0:
        if aux_present_count != len(demos_paths):
            raise RuntimeError(
                f"aux_weight={aux_weight} but {len(demos_paths) - aux_present_count}/"
                f"{len(demos_paths)} demo files have no 'aux' key. Re-record with "
                f"the updated record_demos_synth (saves aux targets) or set "
                f"aux_weight=0 to disable aux supervision."
            )
        aux_full = np.concatenate(aux_chunks, axis=0)
        if len(aux_full) != n_total_raw:
            raise RuntimeError(
                f"aux/transitions length mismatch: aux={len(aux_full)} vs "
                f"transitions={n_total_raw}"
            )

    s_all = np.stack([t[0] for t in rb._buf]).astype(np.float32)
    a_all = np.array([t[1] for t in rb._buf], dtype=np.int64)
    d_all = np.array([t[4] for t in rb._buf], dtype=bool)

    # Subsample within long runs before the train/val split so both sets
    # see a balanced distribution.
    if max_per_run is not None:
        keep = _subsample_long_runs(d_all, max_per_run)
        s_all = s_all[keep]
        a_all = a_all[keep]
        if aux_full is not None:
            aux_full = aux_full[keep]
        runs  = _runs_from_dones(d_all)
        long_runs = sum(1 for s, e in runs if (e - s) > max_per_run)
        print(f"  subsampled long runs (cap {max_per_run}/run, "
              f"{long_runs}/{len(runs)} runs trimmed): "
              f"{n_total_raw} → {len(s_all)} transitions")
    n_total = len(s_all)

    rng = np.random.default_rng(0)
    perm = rng.permutation(n_total)
    n_val = int(n_total * val_frac)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    s_train = torch.from_numpy(s_all[train_idx])
    a_train = torch.from_numpy(a_all[train_idx])
    s_val   = torch.from_numpy(s_all[val_idx])
    a_val   = torch.from_numpy(a_all[val_idx])
    if aux_full is not None:
        aux_train = torch.from_numpy(aux_full[train_idx])
        aux_val   = torch.from_numpy(aux_full[val_idx])
    else:
        aux_train = aux_val = None

    n_jumps_train = int(a_train.sum().item())
    n_train = len(a_train)
    device = _pick_device()
    print(f"BC dataset: total={n_total}  train={n_train}  val={n_val}  "
          f"augment={'on' if augment else 'off'}  device={device}")
    print(f"  train jumps: {n_jumps_train} ({100*n_jumps_train/max(n_train,1):.1f}%)")

    # Class-weighted cross-entropy. Without this the network collapses to
    # "always predict no-jump" (95%-ish accuracy, useless policy).
    pos_weight = (n_train - n_jumps_train) / max(n_jumps_train, 1)
    weights = torch.tensor([1.0, float(pos_weight)], dtype=torch.float32, device=device)
    print(f"  class weight for 'jump': {pos_weight:.2f}")

    use_aux = aux_weight > 0 and aux_train is not None
    if use_aux:
        net = QNetAux(aux_hidden=aux_hidden).to(device)
        n_aux_params = sum(p.numel() for p in [
            net.aux_fc1.weight, net.aux_fc1.bias,
            net.aux_fc2.weight, net.aux_fc2.bias,
        ])
        print(f"  aux head ON: dim={_AUX_DIM} ({_AUX_NAMES}) "
              f"weight={aux_weight} hidden={aux_hidden} extra_params={n_aux_params}")
    else:
        net = QNet().to(device)
    if init_weights_path is not None:
        # strict=False so a QNet checkpoint loads cleanly into QNetAux
        # (aux_* keys init random) and vice-versa.
        net.load_state_dict(
            torch.load(init_weights_path, map_location=device),
            strict=not use_aux,
        )
        print(f"  warm-started from {init_weights_path}")
    opt = optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    aug_kwargs = _AUG_STRONG_KWARGS if augment_strong else {}
    print(f"  weight_decay={weight_decay}  augment_strong={augment_strong}")

    def _full_pred(s_cpu, chunk=1024, with_aux=False):
        """Forward `s_cpu` through the net in chunks. Returns argmax(action)
        on CPU; if `with_aux=True`, also returns concatenated aux predictions
        from the same forward pass — folds the aux-MSE val pass into the
        existing inference loop so we only sweep val data once. Avoids
        materializing the full ~5 GB activation set on the device."""
        out_chunks = []
        aux_chunks = []
        for s_idx in range(0, len(s_cpu), chunk):
            batch = s_cpu[s_idx:s_idx + chunk].to(device)
            if with_aux:
                logits, aux_pred = net.forward_aux(batch)
                aux_chunks.append(aux_pred.cpu())
            else:
                logits = net(batch)
            out_chunks.append(logits.argmax(1).cpu())
        if with_aux:
            return torch.cat(out_chunks), torch.cat(aux_chunks)
        return torch.cat(out_chunks)

    best_val_score = -1.0
    best_epoch = 0
    best_state = None
    epochs_since_best = 0
    for epoch in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_train)
        running_loss, n_batches = 0.0, 0
        running_aux_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            batch = s_train[idx].to(device)
            a_b = a_train[idx].to(device)
            if augment:
                batch = _augment_batch(batch, **aug_kwargs)
            if use_aux:
                logits, aux_pred = net.forward_aux(batch)
                aux_b = aux_train[idx].to(device)
                ce_loss  = _weighted_ce_loss(logits, a_b, weights)
                aux_loss = F.mse_loss(aux_pred, aux_b)
                loss = ce_loss + aux_weight * aux_loss
                running_aux_loss += aux_loss.item()
            else:
                logits = net(batch)
                loss = _weighted_ce_loss(logits, a_b, weights)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            running_loss += loss.item()
            n_batches += 1
        train_loss = running_loss / max(n_batches, 1)
        train_aux_loss = running_aux_loss / max(n_batches, 1) if use_aux else float("nan")

        net.eval()
        with torch.no_grad():
            # Train-set accuracy/recall/precision: subsample to 8K for speed.
            # The full 44K pass added ~3 min/epoch on CPU and we only need a
            # rough train-side metric for the train-vs-val gap diagnostic;
            # early stopping uses val_score, which is computed on the FULL
            # val set unchanged.
            if n_train > 8192:
                t_sub_idx = torch.randperm(n_train)[:8192]
                s_train_sub = s_train[t_sub_idx]
                a_train_sub = a_train[t_sub_idx]
            else:
                s_train_sub, a_train_sub = s_train, a_train
            t_pred = _full_pred(s_train_sub)
            t_acc = (t_pred == a_train_sub).float().mean().item()
            t_jump_R = float(((t_pred == 1) & (a_train_sub == 1)).sum()) / max(int(a_train_sub.sum().item()), 1)
            t_jump_P = float(((t_pred == 1) & (a_train_sub == 1)).sum()) / max(int((t_pred == 1).sum().item()), 1)
            if n_val > 0:
                if use_aux:
                    v_pred, v_aux_pred = _full_pred(s_val, with_aux=True)
                    val_aux_loss = F.mse_loss(v_aux_pred, aux_val).item()
                else:
                    v_pred = _full_pred(s_val)
                    val_aux_loss = float("nan")
                v_acc  = (v_pred == a_val).float().mean().item()
                v_jump_R = float(((v_pred == 1) & (a_val == 1)).sum()) / max(int(a_val.sum().item()), 1)
                v_jump_P = float(((v_pred == 1) & (a_val == 1)).sum()) / max(int((v_pred == 1).sum().item()), 1)
                v_no_jump_R = float(((v_pred == 0) & (a_val == 0)).sum()) / max(int((a_val == 0).sum().item()), 1)
                # val_acc rewards "always no-jump" collapse (~93% acc); use
                # balanced accuracy across jump / no-jump, with F1 tie-break.
                v_balanced = 0.5 * (v_jump_R + v_no_jump_R)
                v_f1 = (2 * v_jump_P * v_jump_R / max(v_jump_P + v_jump_R, 1e-9))
                v_score = v_balanced + 0.01 * v_f1
            else:
                v_acc = v_jump_R = v_jump_P = v_no_jump_R = v_balanced = v_score = float("nan")
                val_aux_loss = float("nan")

        aux_str = f"  aux_t={train_aux_loss:.3f} aux_v={val_aux_loss:.3f}" if use_aux else ""
        print(f"epoch {epoch:3d}/{epochs}  loss={train_loss:.4f}{aux_str}  "
              f"train_acc={100*t_acc:.1f}% jR={100*t_jump_R:.0f}% jP={100*t_jump_P:.0f}%  "
              f"val_bal={100*v_balanced:.1f}% (acc={100*v_acc:.1f}% jR={100*v_jump_R:.0f}% jP={100*v_jump_P:.0f}%)")

        if v_score > best_val_score:
            best_val_score = v_score
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if patience > 0 and epochs_since_best >= patience:
                print(f"\nearly stop: no val_score improvement for {patience} epochs "
                      f"(best @ epoch {best_epoch}, val_balanced={100*best_val_score:.1f}%)")
                break

    if best_state is not None:
        net.load_state_dict(best_state)
        print(f"\nrestored best-val weights from epoch {best_epoch} "
              f"(val_balanced={100*best_val_score:.1f}%)")
    # Save as plain-QNet (aux head stripped via helper).
    torch.save(_strip_aux_state_dict(net), weights_path)
    print(f"saved BC weights to {weights_path}")
    return net


# --- Repo-tracked artifact locations ----------------------------------------
# data/training/  — human + synth demo recordings (.npz). Auto-suffixed
#                   per session. Files are gitignored (large) but the dir is
#                   tracked via .gitkeep.
# data/models/    — trained model weights (.pt). Files gitignored.
# Both survive macOS /tmp cleanup and travel with the codebase as paths.
_DEMO_DIR  = pathlib.Path(__file__).resolve().parents[2] / "data" / "training"
_MODEL_DIR = pathlib.Path(__file__).resolve().parents[2] / "data" / "models"


def _ensure_dir(p):
    pathlib.Path(p).mkdir(parents=True, exist_ok=True)
    return p


# --- Human demo recording ---------------------------------------------------


def list_demo_paths():
    """Return sorted absolute paths of all human-recorded demo .npz files
    under data/training/. Synth-corpus files (which start with
    flappy_demos_synth_) are excluded. Empty list if none have been
    recorded yet. Sorted lexicographically (= chronological because
    filenames embed YYYYMMDD_HHMMSS)."""
    if not _DEMO_DIR.exists():
        return []
    return sorted(str(p) for p in _DEMO_DIR.glob("flappy_demos_*.npz")
                  if "synth" not in p.stem)


def record_demos(duration_s=300, output=None, every_nth_frame=6):
    """Capture human gameplay as (s, a, r, s2, done) transitions for use as
    DQfD-style demonstrations. The user plays the game in their browser; we
    sit in a 10Hz loop, label each frame with 'did the user press in the
    previous 100ms?', and detect deaths via the existing console.warn hook.
    Saves to `output` in the same .npz format as ReplayBuffer.save.

    If `output` is None (the default), saves to
    <repo>/data/training/flappy_demos_<YYYYMMDD>_<HHMMSS>.npz so each
    session lives in its own committed file."""
    import sys as _s
    _s.stdout.reconfigure(line_buffering=True)

    if output is None:
        _DEMO_DIR.mkdir(parents=True, exist_ok=True)
        output = str(_DEMO_DIR / f"flappy_demos_{time.strftime('%Y%m%d_%H%M%S')}.npz")

    _install_warn_hook()

    # Hook every input the game accepts as a "flap". `record_press` writes a
    # JS-time-stamp into a window-scope array we can query from Python.
    js("""
      window.__userActions = [];
      const recordPress = () => window.__userActions.push(performance.now());
      // Use {capture:true} so we see events even if a child element stops
      // propagation. Listening on both document and window catches every
      // realistic dispatch path.
      for (const target of [document, window]) {
        target.addEventListener('keydown', (e) => {
          if ((e.code === 'Space' || e.code === 'Enter') && !e.repeat) recordPress();
        }, true);
        target.addEventListener('mousedown', recordPress, true);
        target.addEventListener('touchstart', recordPress, true);
      }
      console.log("demo recorder: input hook installed");
      return 1;
    """)

    _start_screencast(every_nth_frame=every_nth_frame)

    # Drain any pre-existing death warns so the recorder starts with a clean
    # death-event ledger.
    _latest_new_death()

    print(f"\n=== DEMO RECORDING — play the game! ({duration_s}s) ===")
    print(f"  output: {output}")
    print("Use Space, click, or tap to flap. After dying, click/tap to restart.")
    print(f"Frames will be sampled at ~{60//every_nth_frame} Hz.")
    print("\n!! SWITCH TO YOUR CHROME WINDOW NOW. !!")
    print("   The duration timer starts only after the game is in PLAY state.")
    print("   You drive every state transition: click GAMEOVER -> TITLE, "
          "click TITLE -> GAME, then play.\n")

    js("window.__userActions = [];")
    # Wait (forever, until interrupted) for the user to actually be playing —
    # i.e. state == GAME and they've sent at least one input. Polling the
    # state directly is more reliable than just waiting for input, because the
    # first 1-2 inputs may just advance the state machine.
    seen_input = False
    while True:
        arr = _grab_rgb_screencast()
        st = _state_label(arr)
        n_inputs = js("return (window.__userActions||[]).length;") or 0
        if n_inputs > 0 and not seen_input:
            seen_input = True
            print(f"  input received ({n_inputs}). waiting for GAME state...")
        if st == "GAME" and seen_input:
            print(f"  GAME state reached — recording for {duration_s}s now.\n")
            break
        time.sleep(0.10)

    rb = ReplayBuffer(capacity=100_000)
    frames = deque(maxlen=FRAME_STACK)
    prev_state = None
    last_press_query_t = 0.0     # JS performance.now() of last query (ms)
    cur_run_steps = 0
    n_episodes = 0
    n_frames_skipped = 0
    last_diag = time.time()

    t_start = time.time()
    try:
        while time.time() - t_start < duration_s:
            # Every 10 seconds, print a one-line status so the user can see
            # whether the recorder is seeing input + frames.
            if time.time() - last_diag > 10.0:
                n_acts = js("return (window.__userActions||[]).length;") or 0
                print(f"  [{time.time()-t_start:5.1f}s] tuples={len(rb)}  "
                      f"episodes={n_episodes}  total_input_events={n_acts}  "
                      f"current_run={cur_run_steps}")
                last_diag = time.time()
            arr = _grab_rgb_screencast()
            st = _state_label(arr)
            if st != "GAME":
                # Skip non-play frames; reset the frame stack so we don't
                # produce transitions that span a death/respawn boundary.
                if prev_state is not None or cur_run_steps > 0:
                    pass  # episode already ended
                frames.clear()
                prev_state = None
                cur_run_steps = 0
                n_frames_skipped += 1
                continue

            f = _to_84(arr)
            frames.append(f)
            if len(frames) < FRAME_STACK:
                continue
            cur_state = np.stack(frames)

            if prev_state is not None:
                # Action label: how many presses since the last query?
                presses = js(f"""
                  const arr = window.__userActions || [];
                  const cutoff = {last_press_query_t};
                  const recent = arr.filter(t => t >= cutoff);
                  return recent.length;
                """)
                action = 1 if (presses or 0) > 0 else 0

                # Death check. No terminal penalty — Anna's episode always
                # ends in death; survival is incentivised by per-step +0.10.
                d = _latest_new_death()
                done = d is not None
                reward = 0.0 if done else 0.10

                rb.push(prev_state, action, reward, cur_state, done)
                cur_run_steps += 1

                if done:
                    n_episodes += 1
                    elapsed = time.time() - t_start
                    print(f"  [{elapsed:5.1f}s] episode {n_episodes}: "
                          f"{cur_run_steps} steps (~{0.1*cur_run_steps:.1f}s)")
                    cur_run_steps = 0
                    frames.clear()
                    prev_state = None
                    # update query cutoff so we don't carry stale presses
                    last_press_query_t = js("return performance.now();")
                    continue

            # Update query cutoff = the JS-side timestamp at this very moment,
            # so the NEXT iteration's "did user press since" query covers
            # exactly this 100ms slice and nothing older.
            last_press_query_t = js("return performance.now();")
            prev_state = cur_state
    except KeyboardInterrupt:
        print("\n  interrupted")

    rb.save(output)
    print(f"\n=== RECORDING DONE ===")
    print(f"  saved {len(rb)} transitions to {output}")
    print(f"  episodes:        {n_episodes}")
    print(f"  non-play frames: {n_frames_skipped}")
    if cur_run_steps:
        print(f"  (last run was incomplete: {cur_run_steps} steps)")
    return rb


# --- Synthetic-expert demos -------------------------------------------------
# Drives the game from window.__agentState (training-time wedge) using a
# forward-simulation policy that mirrors the game's physics (constants
# read from /Users/guiguan/Documents/Projects/flappy-anna-3d/src/
# constants.ts). At each agent decision point we run a depth-limited tree
# search over the next D actions (jump / no-jump each), scoring leaves by
# distance to the upcoming gap and margin from world bounds. The action
# whose subtree contains the best leaf is picked. The recorded *state* is
# still pixels — the network is trained the same way as on human demos,
# so the deployed policy stays pixels-only.

# --- Game physics constants (per-second; convert to per-frame with dt=1/60) -
_GRAVITY        = -8.0
_JUMP_VELOCITY  =  5.0
_MAX_FALL_SPEED =  5.0
_SCROLL_SPEED   =  3.0
_CEILING_Y      = 15.0
_GROUND_Y       =  0.5
_DT_FRAME       = 1.0 / 60.0
# An agent decision spans ~6 game frames at the recorder's ~10 Hz cadence.
# The space-press is a rising edge — only the first frame of the step
# registers as a jump (matches InputManager.jumpStarted semantics).
_FRAMES_PER_AGENT_STEP = 6

# --- Collision geometry (from ObstacleSpawner.ts + main.ts + CollisionSystem.ts) -
# Pillar body cylinder: top radius 0.5, BOTTOM radius 0.62, height 5. AABB
# half-width = 0.62. Gap spans gapCenterY ± GAP/2 = gapCenterY ± 2.5.
# Top pillar bottom edge at gapCenterY + 2.5; bottom pillar top edge at
# gapCenterY - 2.5. Both AABBs shrunk by 0.1 in CollisionSystem.ts.
#
# Player AABB (from main.ts playerGroup meshes):
#   body capsule: ±0.35 wide, [-0.65, +0.65] tall
#   head sphere:  +0.7 offset, radius 0.28 → top edge +0.98
#   wings:        offset ±0.4 with half-width 0.275 → tips at ±0.675
#   cap dome:     scaled sphere at capGroup y=0.95 → top edge +1.158
# Upright AABB: top=+1.16, bot=-0.65, half_w=±0.675. After -0.1 shrink:
# top=1.06, bot=0.55, half_w=0.575.
#
# Upright safe range for playerY (Anna body edges clear pillar AABBs):
#   pY < gap_y + (2.4 − 1.06) = gap_y + 1.34
#   pY > gap_y - (2.4 − 0.55) = gap_y − 1.85
#
# Game rotates playerGroup.rotation.z = (vY/MAX_FALL) × π/6, ±30° at max
# velocity. AABB y-extent grows: TOP +0.15 (1.06 → 1.21), BOT +0.21
# (0.55 → 0.76) by max rotation. We model both with a single
# _ROTATION_GROWTH that subtracts from the BASE bounds — the buffer
# absorbs the small asymmetry.
_X_OVERLAP_DIST   = 1.05   # |worldOffset - pillar.x| below this → overlapping
_Y_GAP_TOP_BASE   = 1.34   # upright max playerY - gapCenterY (=2.4 - anna_top 1.06)
_Y_GAP_BOT_BASE   = 1.85   # upright max gapCenterY - playerY (=2.4 - anna_bot 0.55)
_ROTATION_GROWTH  = 0.18   # extra Y half-extent at terminal vY (avg of top/bot)


# ============================================================================
# Centralized posture / safety model.
#
# Every clearance check in this module — expert tree-search sim, vectorized
# beam-search sim, reward likelihood-estimation, curve-follow expert — reads
# Anna's body extent and safe bands through these three helpers. Do NOT
# inline `_Y_GAP_*_BASE - _ROTATION_GROWTH * |vY|/_MAX_FALL_SPEED - buffer`
# at call sites; route through _body_extents / _safe_gap_band /
# _safe_world_band so a change to posture or buffer is single-source.
# ============================================================================

def _body_extents(vY):
    """Anna's (top, bot) AABB Y half-extents at velocity vY. Reflects
    the game's setFromObject AABB growing under rotation."""
    rot = _ROTATION_GROWTH * abs(vY) / _MAX_FALL_SPEED
    return _Y_GAP_TOP_BASE - rot, _Y_GAP_BOT_BASE - rot


def _safe_gap_band(gap_y, vY):
    """(lo, hi) safe pY band inside this gap at this vY, with the
    unified _SAFETY_BUFFER subtracted. pY outside this band → collision."""
    top, bot = _body_extents(vY)
    return gap_y - bot + _SAFETY_BUFFER, gap_y + top - _SAFETY_BUFFER


def _safe_world_band():
    """(lo, hi) safe pY for world bounds (ground/ceiling), with buffer."""
    return _GROUND_Y + _SAFETY_BUFFER, _CEILING_Y - _SAFETY_BUFFER

# Default expert tree-search depth. 8 agent steps ≈ 0.8 s lookahead at 10 Hz.
# Each call evaluates 2^D leaves; D=8 → ~1 ms per decision in pure Python.
_EXPERT_TREE_DEPTH = 8


# Game ticks the env advances per FlappyEnv.step call. Set lower than
# _FRAMES_PER_AGENT_STEP (=6) on purpose: the expert PLANS in 6-tick
# chunks for a 0.8s lookahead, but EXECUTES only the first 3 ticks of
# the plan before re-deciding from fresh state — receding-horizon MPC.
# Empirically 3 ticks (~50ms real-time at 60Hz) matches the OLD
# slow_press cadence (HOLD_MS=50) which delivered 87s avg episodes;
# raising this to 6 dropped avg to 18s in benchmark.
_ENV_TICKS_PER_STEP = 3


def _sim_frame(s, jump):
    """Apply one 60 Hz game-frame to a sim state. Returns the new state, or
    None if Anna died this frame (out of bounds or pillar AABB collision).
    `s` is a 4-tuple (playerY, vY, worldOffset, obstacles_tuple).

    Death thresholds are pulled in by _SAFETY_BUFFER so the same notion
    of "safe" applies to both the expert sim and the RL reward.

    Collision is tested against the WORST excursion during the 1/60 s
    sub-step — an upward ballistic that apexes inside the step would
    clip even when both endpoints look safe, so we add the analytic
    parabolic vertex when it falls inside the step."""
    pY, vY, pX, obs = s
    if jump:
        vY = _JUMP_VELOCITY
    vY_before = vY
    pY_before = pY
    vY += _GRAVITY * _DT_FRAME
    if vY > _MAX_FALL_SPEED:    vY = _MAX_FALL_SPEED
    elif vY < -_MAX_FALL_SPEED: vY = -_MAX_FALL_SPEED
    pY += vY * _DT_FRAME
    pX += _SCROLL_SPEED * _DT_FRAME
    # Sub-frame extrema: upward apex if vY crosses zero inside the step.
    pY_apex = pY_before
    if vY_before > 0 and vY < vY_before:
        t_apex = vY_before / (-_GRAVITY)
        if 0.0 < t_apex < _DT_FRAME:
            pY_apex = pY_before + vY_before * t_apex + 0.5 * _GRAVITY * t_apex * t_apex
    pY_max = max(pY_before, pY, pY_apex)
    pY_min = min(pY_before, pY)
    # Worst |vY| across the step → worst rotation → tightest AABB margins.
    vY_worst = max(abs(vY_before), abs(vY))
    if pY_max > _CEIL_SAFE or pY_min < _FLOOR_SAFE:
        return None
    if obs:
        for ox, gY in obs:
            if -_X_OVERLAP_DIST < (pX - ox) < _X_OVERLAP_DIST:
                lo, hi = _safe_gap_band(gY, vY_worst)
                if pY_max > hi or pY_min < lo:
                    return None
    return (pY, vY, pX, obs)


def _sim_agent_step(s, action, frames=_FRAMES_PER_AGENT_STEP):
    """Simulate one agent decision. The agent's choice (0/1) translates to
    a single rising-edge jump on the first game frame; the remaining frames
    proceed with no-input. Returns the post-step sim state, or None on death."""
    for f in range(frames):
        s = _sim_frame(s, jump=(bool(action) and f == 0))
        if s is None:
            return None
    return s


def _project_freefall(pY, vY, tau):
    """Project playerY tau seconds in the future under FREE FALL only
    (no jumps). Models the same gravity + terminal-velocity clamp the
    game uses, so the projection matches what the recorder will see if
    no further jumps are issued."""
    if vY <= -_MAX_FALL_SPEED:
        return pY - _MAX_FALL_SPEED * tau
    # Time at which passive fall hits terminal velocity (vY + g*t = -V_max)
    t_term = (vY + _MAX_FALL_SPEED) / (-_GRAVITY)   # _GRAVITY=-8 → -_GRAVITY=8
    if tau <= t_term:
        return pY + vY * tau + 0.5 * _GRAVITY * tau * tau
    pY_at_term = pY + vY * t_term + 0.5 * _GRAVITY * t_term * t_term
    return pY_at_term - _MAX_FALL_SPEED * (tau - t_term)


# Toggle: when True, the tree search uses _thread_probability_2pillar as
# the leaf score (looks 2 pillars ahead from each leaf state, ~µs/leaf).
# When False, uses the historical simple heuristic (gap_proximity + small
# bound-margin bonus, ns/leaf). True so the expert leaf scoring shares
# the same threading-probability model as the RL reward, including the
# arc-max + doomed-saturation fixes.
_USE_GEOMETRIC_LEAF = True


def _leaf_score(s):
    """Heuristic value of a terminal sim state. Higher = safer.
    -inf for dead leaves; otherwise rewards Anna being close to the
    next gap's altitude *at the leaf state itself*, plus a small bonus
    for staying away from world bounds.

    Set _USE_GEOMETRIC_LEAF = True to switch to the threading-probability
    leaf score for hard-mode recording. Historical NOTE (preserved for
    posterity): projecting Anna's free-fall trajectory forward in the
    leaf-score regressed normal play (9.8s → 5s); 0.4-weighted second-
    obstacle terms also regressed in normal mode. Whether the
    threading-probability variant helps in hard mode is an open
    experiment — toggle via the module flag."""
    if s is None:
        return -1e9
    if _USE_GEOMETRIC_LEAF:
        return _leaf_score_geometric(s)
    pY, _vY, pX, obs = s
    bound_margin = min(_CEILING_Y - pY, pY - _GROUND_Y)
    next_gap = None
    for ox, gY in obs:
        if ox > pX and (next_gap is None or ox < next_gap[0]):
            next_gap = (ox, gY)
    if next_gap is None:
        return bound_margin * 0.1
    return bound_margin * 0.1 - abs(pY - next_gap[1])


def _tree_score(s, depth):
    """Best leaf score reachable from `s` in `depth` more agent decisions."""
    if s is None:
        return -1e9
    if depth == 0:
        return _leaf_score(s)
    sj = _sim_agent_step(s, 1)
    sn = _sim_agent_step(s, 0)
    return max(_tree_score(sj, depth - 1), _tree_score(sn, depth - 1))


_EXPERT_LAG_COMPENSATION_S = 0.0   # disabled — see hypothesis below
# Hypothesis log:
# - 2026-05-11: enabling lag-comp = 2/60s (2 ticks) with tick-sync env.step
#   REGRESSED expert avg from 73s to ~16s in hard mode. Theory: tick-sync
#   shortens the actual state-read → action-apply lag to ~1 tick (not 2),
#   so projecting 2 ticks of free-fall OVERSHOOTS Anna's real position.
#   Try lag_s = 1/60 if re-investigating; for now 0.0 is the safe baseline.


# ============================================================================
# GPU-vectorized expert (Phase 1: same depth-8 brute-force search as the CPU
# version, just batched onto the device). Phase 2 (extend to depth=30 with
# beam search) is built on top of this.
# ============================================================================

def _sim_frame_v(states, jumps, obstacles):
    """Vectorized single-frame physics step.

    states:    (B, 3) tensor — columns: pY, vY, pX
    jumps:     (B,)   bool tensor — apply +5 vY this frame
    obstacles: (M, 2) tensor — columns: ox, gap_y; shared across all B states

    Returns:
        new_states: (B, 3) with updated pY, vY, pX
        alive:      (B,)   bool — False if this frame killed the state
                                (out of bounds or pillar AABB collision)
    """
    pY_before = states[:, 0]
    vY_in     = states[:, 1]
    pX_before = states[:, 2]
    # Jump (sets vY = +5) precedes the gravity tick, matching the game's
    # gameState.ts:  jumpStarted -> vY := JUMP_VELOCITY; vY += g*dt; clamp; pY += vY*dt.
    vY_before = torch.where(jumps, torch.full_like(vY_in, _JUMP_VELOCITY), vY_in)
    vY = vY_before + _GRAVITY * _DT_FRAME
    vY = torch.clamp(vY, -_MAX_FALL_SPEED, _MAX_FALL_SPEED)
    pY = pY_before + vY * _DT_FRAME
    pX = pX_before + _SCROLL_SPEED * _DT_FRAME
    # Sub-frame upward apex (when vY_before > 0 and the step crosses zero).
    t_apex = vY_before / (-_GRAVITY)
    apex_inside = (vY_before > 0) & (vY < vY_before) & (t_apex > 0.0) & (t_apex < _DT_FRAME)
    pY_apex = pY_before + vY_before * t_apex + 0.5 * _GRAVITY * t_apex * t_apex
    pY_apex = torch.where(apex_inside, pY_apex, pY_before)
    pY_max = torch.maximum(torch.maximum(pY_before, pY), pY_apex)
    pY_min = torch.minimum(pY_before, pY)
    vY_worst = torch.maximum(vY_before.abs(), vY.abs())
    # Mirrors _safe_world_band() and _safe_gap_band(gY, vY_worst); tensor
    # broadcast version is inlined here — if you edit the scalar helpers,
    # update this block to match (see _self_check for the cross-validation).
    floor = _GROUND_Y + _SAFETY_BUFFER
    ceil  = _CEILING_Y - _SAFETY_BUFFER
    alive = (pY_max < ceil) & (pY_min > floor)
    if obstacles.shape[0] > 0:
        ox = obstacles[:, 0]   # (M,)
        gY = obstacles[:, 1]   # (M,)
        dx = pX.unsqueeze(1) - ox.unsqueeze(0)                              # (B, M)
        in_overlap = (dx > -_X_OVERLAP_DIST) & (dx < _X_OVERLAP_DIST)       # (B, M)
        rot = _ROTATION_GROWTH * vY_worst / _MAX_FALL_SPEED                 # (B,)
        top_margin = _Y_GAP_TOP_BASE - rot - _SAFETY_BUFFER                 # (B,)
        bot_margin = _Y_GAP_BOT_BASE - rot - _SAFETY_BUFFER                 # (B,)
        pY_max_b = pY_max.unsqueeze(1)                                      # (B, 1)
        pY_min_b = pY_min.unsqueeze(1)                                      # (B, 1)
        gY_m   = gY.unsqueeze(0)                                            # (1, M)
        top_bm = top_margin.unsqueeze(1)                                    # (B, 1)
        bot_bm = bot_margin.unsqueeze(1)                                    # (B, 1)
        unsafe = ((pY_max_b > gY_m + top_bm) | (pY_min_b < gY_m - bot_bm)) & in_overlap
        alive = alive & ~unsafe.any(dim=1)
    return torch.stack([pY, vY, pX], dim=1), alive


def _sim_agent_step_v(states, actions, obstacles, frames=_FRAMES_PER_AGENT_STEP):
    """Vectorized agent decision: action -> jump on frame 0 only,
    then `frames-1` no-input frames. Aliveness aggregates across frames."""
    B = states.shape[0]
    alive = torch.ones(B, dtype=torch.bool, device=states.device)
    actions_b = actions.bool()
    no_jump = torch.zeros(B, dtype=torch.bool, device=states.device)
    for f in range(frames):
        jumps = actions_b if f == 0 else no_jump
        states, frame_alive = _sim_frame_v(states, jumps, obstacles)
        alive = alive & frame_alive
    return states, alive


def _leaf_score_v(states, obstacles):
    """Vectorized leaf score — bound margin + negative gap distance."""
    pY = states[:, 0]
    pX = states[:, 2]
    bound_margin = torch.minimum(_CEILING_Y - pY, pY - _GROUND_Y)
    if obstacles.shape[0] == 0:
        return bound_margin * 0.1
    ox = obstacles[:, 0]
    gY = obstacles[:, 1]
    is_ahead = ox.unsqueeze(0) > pX.unsqueeze(1)                            # (B, M)
    masked_ox = torch.where(is_ahead, ox.unsqueeze(0).expand_as(is_ahead),
                            torch.full_like(is_ahead, float("inf"), dtype=ox.dtype))
    argmin_idx = masked_ox.argmin(dim=1)                                    # (B,)
    has_ahead = is_ahead.any(dim=1)                                         # (B,)
    next_gap_y = gY[argmin_idx]                                             # (B,)
    err = torch.where(has_ahead, (pY - next_gap_y).abs(), torch.zeros_like(pY))
    return bound_margin * 0.1 - err


def _synthetic_expert_action_beam(state, depth=30, beam_width=512,
                                  device=None):
    """Vectorized beam-search MPC. Same physics + leaf score as the
    brute-force expert, but at each depth keeps only the top
    `beam_width` survivors (ranked by leaf-score-so-far) instead of
    enumerating all 2^depth paths.

    Brute-force scaling 2^depth breaks down past depth ~20 (1M leaves).
    Beam search scales linearly with depth, so 3-4 s horizons (depth
    30-40 at 10 Hz agent rate) are tractable. Loses the optimality
    guarantee — if the truly best plan ranks low at intermediate
    depths it gets pruned — but on Flappy the leaf score (gap-distance
    + bound-margin) tracks survivability well enough that the pruning
    rarely throws away the true winner.

    Tracks each survivor's *first* action (0 or 1) through the beam so
    the final decision is `argmax_{a0} max_leaf score | first_action=a0`."""
    if state is None or state.get("mode") != 1:
        return 0
    if device is None:
        device = _pick_device()
    pY = float(state["playerY"])
    vY = float(state.get("playerVelocityY") or 0.0)
    pX = float(state.get("worldOffset") or 0.0)
    obs_list = state.get("obstacles") or []
    obs_tensor = torch.tensor(
        [[float(o["x"]), float(o["gapCenterY"])] for o in obs_list],
        dtype=torch.float32, device=device,
    ).reshape(-1, 2)
    states = torch.tensor([[pY, vY, pX]], dtype=torch.float32, device=device)
    alive = torch.ones(1, dtype=torch.bool, device=device)
    first_actions = torch.zeros(1, dtype=torch.int64, device=device)
    for d in range(depth):
        B = states.shape[0]
        states  = states.repeat_interleave(2, dim=0)
        alive   = alive.repeat_interleave(2)
        actions = torch.tensor([0, 1] * B, dtype=torch.int64, device=device)
        first_actions = (actions.clone() if d == 0
                         else first_actions.repeat_interleave(2))
        states, step_alive = _sim_agent_step_v(states, actions, obs_tensor)
        alive = alive & step_alive
        # Prune to beam_width when we exceed it; keep at least one alive
        # per first-action so the final argmax doesn't see -inf both sides.
        if states.shape[0] > beam_width:
            scores = _leaf_score_v(states, obs_tensor)
            scores = torch.where(alive, scores,
                                 torch.full_like(scores, -1e9))
            top_idx = torch.topk(scores, beam_width).indices
            states = states[top_idx]
            alive = alive[top_idx]
            first_actions = first_actions[top_idx]
    final_scores = _leaf_score_v(states, obs_tensor)
    final_scores = torch.where(alive, final_scores,
                               torch.full_like(final_scores, -1e9))
    score_a0 = final_scores.masked_fill(first_actions == 1, -1e10).max()
    score_a1 = final_scores.masked_fill(first_actions == 0, -1e10).max()
    return 1 if score_a1.item() > score_a0.item() else 0


def _synthetic_expert_action_gpu(state, depth=_EXPERT_TREE_DEPTH,
                                 device=None):
    """GPU-vectorized depth-D brute-force tree search. Same algorithm and
    leaf score as `_synthetic_expert_action` but expands all 2^D leaves
    in parallel as a (2^D, 3) tensor — physics + collision + leaf score
    are tensor ops with no Python recursion."""
    if state is None or state.get("mode") != 1:
        return 0
    if device is None:
        device = _pick_device()
    pY = float(state["playerY"])
    vY = float(state.get("playerVelocityY") or 0.0)
    pX = float(state.get("worldOffset") or 0.0)
    obs_list = state.get("obstacles") or []
    obs_tensor = torch.tensor(
        [[float(o["x"]), float(o["gapCenterY"])] for o in obs_list],
        dtype=torch.float32, device=device,
    ).reshape(-1, 2)
    states = torch.tensor([[pY, vY, pX]], dtype=torch.float32, device=device)
    alive = torch.ones(1, dtype=torch.bool, device=device)
    for _d in range(depth):
        B = states.shape[0]
        # Branch: each survivor spawns two children; row 2k = action 0, 2k+1 = action 1.
        # repeat_interleave(2) gives [s0,s0,s1,s1,...]; alternating actions match.
        states  = states.repeat_interleave(2, dim=0)
        alive   = alive.repeat_interleave(2)
        actions = torch.tensor([0, 1] * B, dtype=torch.int64, device=device)
        states, step_alive = _sim_agent_step_v(states, actions, obs_tensor)
        alive = alive & step_alive
    scores = _leaf_score_v(states, obs_tensor)
    # Dead leaves get -inf so the argmax skips them.
    scores = torch.where(alive, scores, torch.full_like(scores, -1e9))
    # First-action assignment (see comment above): leaves [0, 2^(D-1)) had
    # first action 0; leaves [2^(D-1), 2^D) had first action 1.
    half = scores.shape[0] // 2
    return 1 if scores[half:].max().item() > scores[:half].max().item() else 0


def _expert_action_curve_follow(state, max_plan_horizon_s=1.5):
    """Physics-direct expert (no tree search). Walk through upcoming
    obstacles in time order; for each that's within
    `max_plan_horizon_s` seconds away, project Anna's free-fall
    trajectory to it and jump if she'd undershoot the gap's bottom
    safety margin. Skips far-future obstacles whose 'reachability'
    can't be improved by jumping now (the +5 jump impulse dissipates
    in ~1 s at terminal velocity, so jumping 3 s in advance wastes it).

    The single-obstacle horizon naturally degrades to 'pass the
    immediate gap' which is fine — by the time obstacle 1 is passed,
    obstacle 2 is the new immediate one and the controller plans for it.
    Closer obstacles get checked first; the first one needing a jump
    short-circuits the search.
    """
    if state is None or state.get("mode") != 1:
        return 0
    pY = float(state["playerY"])
    vY = float(state.get("playerVelocityY") or 0.0)
    pX = float(state.get("worldOffset") or 0.0)
    obstacles = state.get("obstacles") or []
    ahead = sorted(
        [(float(o["x"]), float(o["gapCenterY"]))
         for o in obstacles if float(o["x"]) >= pX],
        key=lambda o: o[0],
    )
    if not ahead:
        if pY < 4.0 and vY < 0.0:
            return 1
        return 0
    for nx, ng in ahead:
        tau = max(0.0, (nx - pX) / _SCROLL_SPEED)
        if tau > max_plan_horizon_s:
            break  # too far ahead — jump impulse wouldn't reach
        py_at_nx = _project_freefall(pY, vY, tau)
        # Use vY at the obstacle (after free-fall projection) for the
        # rotation-aware margin — Anna's tilt at the gap is what matters
        # for collision, not her tilt right now.
        if vY <= -_MAX_FALL_SPEED:
            vY_at_nx = -_MAX_FALL_SPEED
        else:
            vY_at_nx = max(vY + _GRAVITY * tau, -_MAX_FALL_SPEED)
        safe_bot, _ = _safe_gap_band(ng, vY_at_nx)
        if py_at_nx < safe_bot:
            return 1   # would undershoot this gap — jump now
    return 0


def _expert_tree_scores(state, depth=_EXPERT_TREE_DEPTH,
                        lag_s=_EXPERT_LAG_COMPENSATION_S):
    """Run the depth-limited tree search and return (score_jump,
    score_nojump) — best leaf score reachable from each child subtree.
    Returns (None, None) when state isn't in GAME mode. The leaf heuristic
    captures gap-proximity + bound-margin; used by `_synthetic_expert_action`
    to pick the better child. `lag_s` projects under free-fall before the
    search to compensate for observation→action latency in live play."""
    if state is None or state.get("mode") != 1:
        return None, None
    pY = float(state["playerY"])
    vY = float(state.get("playerVelocityY") or 0.0)
    pX = float(state.get("worldOffset") or 0.0)
    if lag_s > 0.0:
        vY_lag = vY + _GRAVITY * lag_s
        if vY_lag < -_MAX_FALL_SPEED: vY_lag = -_MAX_FALL_SPEED
        pY = pY + 0.5 * (vY + vY_lag) * lag_s
        vY = vY_lag
        pX = pX + _SCROLL_SPEED * lag_s
    s = (
        pY, vY, pX,
        tuple((float(o["x"]), float(o["gapCenterY"]))
              for o in (state.get("obstacles") or [])),
    )
    sj = _sim_agent_step(s, 1)
    sn = _sim_agent_step(s, 0)
    return _tree_score(sj, depth - 1), _tree_score(sn, depth - 1)


_DOOMED_SENTINEL = -1e8   # threshold for "all paths in this subtree die"


def _synthetic_expert_action(state, depth=_EXPERT_TREE_DEPTH,
                             lag_s=_EXPERT_LAG_COMPENSATION_S):
    """Forward-simulation expert action (0=no-op, 1=jump).

    Normal case: pick the action whose subtree max-leaf score is higher.
    Doomed case (BOTH subtrees report -1e9 dead-leaf sentinels at this
    depth): fall back to shallower depths to find an action that survives
    LONGER. If even depth=2 sees both options dying, jump as last resort —
    a falling-Anna only buys time by climbing, and the game might throw a
    forgiving gap before death. The previous code returned 0 on a -1e9 ==
    -1e9 tie, which made Anna give up and crash silently into the floor in
    stall states — see post-mortem r1-r5."""
    score_j, score_n = _expert_tree_scores(state, depth, lag_s)
    if score_j is None:
        return 0
    if score_j > _DOOMED_SENTINEL or score_n > _DOOMED_SENTINEL:
        return 1 if score_j > score_n else 0
    # Both subtrees doomed at full depth. Search shallower depths for any
    # action sequence that survives longer.
    for d in (6, 4, 2):
        sj, sn = _expert_tree_scores(state, d, lag_s)
        if sj is None:
            continue
        if sj > _DOOMED_SENTINEL or sn > _DOOMED_SENTINEL:
            return 1 if sj > sn else 0
    # Truly unrecoverable at any horizon — climb (jump) buys the most time.
    return 1


# ============================================================================
# Pure-physics threading-probability reward (replaces tree search).
#
# Given (playerY, playerVelocityY, time-to-pillar), 1-D reachability tells
# us the (min, max) playerY the agent could be at when the pillar arrives.
# Comparing that range to the gap bounds gives a continuous estimate of
# P(thread this pillar). The 2-pillar version chains: use the optimal-exit
# state from gap 1 as the starting state for gap 2's reachability.
#
# Cost: ~10 arithmetic ops per pillar, ~µs total. ~1000× cheaper than the
# depth-8 tree search, and the horizon is naturally set by time-to-pillar
# rather than an arbitrary 0.8 s.
# ============================================================================

# Worst-case (fully-rotated) body extents — derived from the centralized
# _body_extents helper so any future change to posture/rotation is single
# source. The reward uses these instead of vY-dependent extents because
# reachability projects worst-case strategies forward; pinning to
# worst-rotation keeps the reward honestly conservative.
_TOP_CLEARANCE, _BOT_CLEARANCE = _body_extents(_MAX_FALL_SPEED)   # 1.16, 1.67
# Pre-baked safe bounds — same band that _safe_gap_band / _safe_world_band
# return at worst rotation. Inlined as constants because the reachability
# hot-path calls _gap_threading_prob_instant ~thousands of times per
# training step; the helpers are still authoritative (see _self_check).
_GAP_TOP_SAFE = _TOP_CLEARANCE - _SAFETY_BUFFER
_GAP_BOT_SAFE = _BOT_CLEARANCE - _SAFETY_BUFFER
_FLOOR_SAFE, _CEIL_SAFE = _safe_world_band()
# Empirical sustained climb rate under "jump every agent step" (~0.1 s):
# each step starts at vY=+5 after the jump, ends at +5 - 8*0.1 = +4.2;
# integrating gives ~0.46 world units per step = 4.6 m/s.
_MAX_SUSTAINED_CLIMB = 4.6
# Doomed-state miss-distance normaliser — the negative side of the
# threading-prob curve. miss < _MISS_NORM_DOOM scales linearly from 0 to
# -1; miss >= _MISS_NORM_DOOM saturates at -1. Smaller value = sharper
# fall-off (less recovery gradient); larger value = softer fall-off
# (more recovery gradient but less doom penalty). 1.5 chosen so a 0.15u
# overshoot of the safe edge gives ~-0.1 (mild) while a 1.5u overshoot
# gives -1 (truly doomed) — preserves the recovery direction signal
# inside the doom region that the flat -1 saturation destroyed.
_MISS_NORM_DOOM = 1.5


def _reachable_y_range(pY, vY, t):
    """(min_pY, max_pY) reachable in t seconds from (pY, vY) under Flappy
    physics. Upper bound: jump every agent step (sustained climb ~4.6 m/s).
    Lower bound: never jump — freefall until terminal velocity, then -5 m/s.
    World bounds are the SAFE bounds (real bounds - _SAFETY_BUFFER)."""
    pY_max = min(_CEIL_SAFE, pY + _MAX_SUSTAINED_CLIMB * t)
    g = -_GRAVITY                                  # +8
    t_sat = max(0.0, (vY + _MAX_FALL_SPEED) / g)   # time to reach -5
    if t <= t_sat:
        pY_min = pY + vY * t - 0.5 * g * t * t
    else:
        pY_at_sat = pY + vY * t_sat - 0.5 * g * t_sat * t_sat
        pY_min = pY_at_sat - _MAX_FALL_SPEED * (t - t_sat)
    pY_min = max(_FLOOR_SAFE, pY_min)
    # If Anna starts outside the safe envelope (e.g. above _CEIL_SAFE),
    # the independent clamps can give pY_max < pY_min. Collapse to a
    # single-point degenerate range at pY_min so downstream overlap math
    # doesn't read a negative range as a "miss."
    if pY_max < pY_min:
        pY_max = pY_min
    return pY_min, pY_max


def _gap_threading_prob_instant(pY, vY, t, gap_y):
    """P(can be in the gap at instant t after starting from (pY, vY)). Uses
    Anna's worst-case asymmetric body clearance (1.35 above gap_y, 1.85
    below) — NOT the pillar's half-gap radius (2.5). Continuous in [-1, +1]:
      • > 0: gap is within reachable y-range; value is the fraction of the
        reachable range that overlaps with the gap (1.0 = always reachable).
      • ≤ 0: NO strategy from (pY, vY) reaches the gap at instant t —
        saturated at -1.0. The flat saturation is intentional: R17/R18
        showed that smoothing the doom signal into a proportional miss
        function REGRESSED learning (R18 dropped to 2.77s vs R12's 21s
        with flat -1). The strong concentrated avoidance signal helps
        the policy LEAVE the doomed region; the smoothed version made
        doom 'mildly bad' and the policy wandered through it more often."""
    pY_min, pY_max = _reachable_y_range(pY, vY, t)
    gap_top = gap_y + _GAP_TOP_SAFE
    gap_bot = gap_y - _GAP_BOT_SAFE
    span = pY_max - pY_min
    if span < 1e-6:
        # Degenerate reachable range (typically t≈0): single-point check.
        # Inside the gap → +1.0; outside → -1.0. Skips the 0/0 in the
        # overlap-fraction formula.
        return 1.0 if (gap_bot <= pY_min <= gap_top) else -1.0
    overlap = min(pY_max, gap_top) - max(pY_min, gap_bot)
    if overlap > 0:
        # Sqrt-boost the overlap fraction: small positives get amplified
        # (e.g. 0.16 → 0.40, 0.25 → 0.50). Counteracts the asymmetry where
        # per-step success rewards (~0.2) were dwarfed by per-step failure
        # penalties — policy was biased toward conservative "avoid
        # penalty" rather than "seek reward".
        return (overlap / span) ** 0.5
    return -1.0


# Pillar collision is checked over a horizontal window of 2·_X_OVERLAP_DIST
# = 2.1 world units, which at scroll speed 3 is 0.7 s. Anna must thread the
# gap for the entire window, not just at the centre moment. We evaluate at
# pillar entry (t-0.35), centre (t), and exit (t+0.35) and take the min as
# the binding constraint.
_PILLAR_HALF_WINDOW_S = _X_OVERLAP_DIST / _SCROLL_SPEED   # = 0.35 s


_PILLAR_WINDOW_SEGMENTS = 7   # → 8 sample instants across the overlap window


def _gap_threading_prob(pY, vY, t, gap_y):
    """P(thread the gap over the entire ~0.7s horizontal overlap window).
    Returns the min over 8 evenly spaced instants across [max(0, t-hw),
    t+hw] — Anna has to be in the safe zone at every moment to actually
    pass through. Denser than the old 3-point sample so upward apex skims
    that landed between centre and exit no longer escape detection."""
    hw = _PILLAR_HALF_WINDOW_S
    t0 = max(0.0, t - hw)
    t1 = t + hw
    step = (t1 - t0) / _PILLAR_WINDOW_SEGMENTS
    worst = 1.0
    for i in range(_PILLAR_WINDOW_SEGMENTS + 1):
        p = _gap_threading_prob_instant(pY, vY, t0 + i * step, gap_y)
        if p < worst:
            worst = p
            if worst <= -1.0:
                return -1.0      # already saturated, denser sampling won't help
    return worst


def _thread_probability_2pillar(state):
    """P(thread next 2 pillar gaps) — pure geometry + physics, no tree
    search. Pairs with the +25 score bonus that fires on actual passage.

    Returns the weighted average `0.7·p1 + 0.3·p2` whenever 2+ pillars
    are ahead, regardless of p1's sign. p1 is weighted higher because
    Anna must survive the imminent pillar first, but p2 is always blended
    in so the reward landscape stays smooth (no hard -1 cliff when p1 is
    doomed) and the policy still gets directional gradient about pillar
    sequences even from doomed states.

    Only one pillar visible → return p1 alone (no p2 to mix).
    Returns 0.0 when no pillar is ahead (neutral midpoint of [-1, +1]).
    O(1) cost, ~µs."""
    if state is None or state.get("mode") != 1:
        return 0.0
    pY = float(state.get("playerY") or 0.0)
    vY = float(state.get("playerVelocityY") or 0.0)
    pX = float(state.get("worldOffset") or 0.0)
    ahead = sorted((o for o in (state.get("obstacles") or []) if o["x"] > pX),
                   key=lambda o: o["x"])
    if not ahead:
        return 0.0
    p1 = ahead[0]
    t1 = (p1["x"] - pX) / _SCROLL_SPEED
    p1_prob = _gap_threading_prob(pY, vY, t1, p1["gapCenterY"])
    if len(ahead) < 2:
        return p1_prob       # only one pillar visible — nothing to mix

    p2 = ahead[1]
    dy = p2["gapCenterY"] - p1["gapCenterY"]
    if dy > 0:               # need to climb between pillars: exit gap 1 high + jumping
        exit_pY = p1["gapCenterY"] + _TOP_CLEARANCE
        exit_vY = +_JUMP_VELOCITY
    elif dy < 0:             # need to descend: exit low + falling
        exit_pY = p1["gapCenterY"] - _BOT_CLEARANCE
        exit_vY = -_MAX_FALL_SPEED
    else:
        exit_pY, exit_vY = p1["gapCenterY"], 0.0
    # Clamp exit position to the SAFE world bounds. When gap1 is near the
    # ground/ceiling the body-clearance edge can fall outside the safe
    # envelope; starting p2 reachability there inflates Anna's freedom.
    exit_pY = max(_FLOOR_SAFE, min(_CEIL_SAFE, exit_pY))
    dt = (p2["x"] - p1["x"]) / _SCROLL_SPEED
    p2_prob = _gap_threading_prob(exit_pY, exit_vY, dt, p2["gapCenterY"])
    return 0.7 * p1_prob + 0.3 * p2_prob


# R22 shaping terms — continuous gradient within thread-prob's [+0.45] safe-band plateau.

def _nearest_pillar_ahead(state, back_margin=_X_OVERLAP_DIST):
    """Closest pillar with `x >= pX - back_margin`. Default back_margin
    includes the X-overlap window so centering / risk signals stay live
    while Anna is *between* a pillar's walls — that's exactly where
    one-tick mistakes kill her."""
    if state is None or state.get("mode") != 1:
        return None
    pX = float(state.get("worldOffset") or 0.0)
    ahead = [o for o in (state.get("obstacles") or [])
             if o["x"] >= pX - back_margin]
    if not ahead:
        return None
    return min(ahead, key=lambda o: o["x"])


def _center_score(pY, gap_y, vY):
    """[0, 1] proximity-to-gap-center score using the SAME safe band the
    rest of the module uses (`_safe_gap_band` — vY-aware rotation extents
    minus `_SAFETY_BUFFER`). 1.0 at exact center, 0 at safe-band edge or
    outside. Shared by `_center_bonus` (current pY) and `_trajectory_bonus`
    (projected pY at gap arrival)."""
    lo, hi = _safe_gap_band(gap_y, vY)
    if not (lo <= pY <= hi):
        return 0.0
    half = (hi - lo) * 0.5
    if half <= 0.0:
        return 0.0
    return 1.0 - abs(pY - gap_y) / half


def _center_bonus(state):
    """[A] Proximity to the nearest pillar's gap center, in [0, 1]."""
    pillar = _nearest_pillar_ahead(state)
    if pillar is None:
        return 0.0
    return _center_score(float(state["playerY"]), pillar["gapCenterY"],
                         float(state.get("playerVelocityY") or 0.0))


def _trajectory_bonus(state):
    """[B] Reward when Anna's no-input ballistic lands centered in the
    next gap's safe band. Teaches the policy that velocity matters,
    not just position."""
    pillar = _nearest_pillar_ahead(state, back_margin=0.0)   # strictly ahead
    if pillar is None:
        return 0.0
    pY = float(state.get("playerY") or 0.0)
    vY = float(state.get("playerVelocityY") or 0.0)
    pX = float(state.get("worldOffset") or 0.0)
    t = (pillar["x"] - pX) / _SCROLL_SPEED
    projected_pY = _project_freefall(pY, vY, t)
    vY_at_landing = max(vY + _GRAVITY * t, -_MAX_FALL_SPEED)
    return _center_score(projected_pY, pillar["gapCenterY"], vY_at_landing)


def _edge_risk_penalty(state):
    """[C] Penalty magnitude in [0, 1] (caller flips sign). High when
    Anna is near the safe-band edge AND has high |vY| — the combo that
    causes 'edge skim' deaths on the next physics tick. Uses the same
    `_safe_gap_band` definition as _center_score for semantic consistency."""
    pillar = _nearest_pillar_ahead(state)
    if pillar is None:
        return 0.0
    pY = float(state["playerY"])
    vY = float(state.get("playerVelocityY") or 0.0)
    lo, hi = _safe_gap_band(pillar["gapCenterY"], vY)
    edge_dist = min(pY - lo, hi - pY)
    if edge_dist <= 0.0:
        return 1.0   # already outside the safe band (saturated risk)
    proximity   = max(0.0, 1.0 - edge_dist / _EDGE_RISK_REACH)
    speed_factor = min(1.0, abs(vY) / _MAX_FALL_SPEED)
    return proximity * speed_factor


def _leaf_score_geometric(s):
    """Alternative leaf score for the synth-expert tree search: evaluates
    threading probability for the next 2 pillars from the leaf state.

    Trade-off vs the simple heuristic:
      - simple heuristic (gap_proximity + bound_margin): ~ns/leaf, but only
        sees the IMMEDIATELY visible gap at the leaf moment
      - geometric (this fn): ~µs/leaf (6× _gap_threading_prob_instant calls),
        but accounts for the NEXT-NEXT pillar's setup from the leaf state
    The geometric version is meant for hard-mode recording where consecutive
    gap altitudes differ by up to 9 units and the simple heuristic's
    1-pillar horizon is insufficient. Returns -1e9 for dead leaves to keep
    sentinel compatibility with _tree_score's max-over-leaves logic."""
    if s is None:
        return -1e9
    pY, vY, pX, obs = s
    state = {
        "mode": 1,
        "playerY": pY,
        "playerVelocityY": vY,
        "worldOffset": pX,
        "obstacles": [{"x": ox, "gapCenterY": gy} for ox, gy in obs],
    }
    return _thread_probability_2pillar(state)


def _self_check():
    """Cross-check sim and reward agree on canonical "safe vs doomed"
    cases. Run at import to catch future drift between the two physical
    models. Sim uses _sim_frame against a pillar already in the X-window
    (so the safe-band predicate fires this frame). Reward uses
    _gap_threading_prob_instant at t=0 (same pillar instant).

    Cases construct states where the *current frame's* clearance test
    has an unambiguous verdict — that's the only thing both paths can
    agree on, since they compute different futures."""
    # Worst-case (any vY): pY > _GAP_TOP_SAFE above gap_y → in top pillar.
    # pY < -_GAP_BOT_SAFE below gap_y → in bottom pillar. Pick cases well
    # inside / well outside those bands.
    cases = [
        # label,                            pY,                          vY,   gap_y, want_safe
        ("centered (safe)",                 7.5,                          0.0, 7.5,  True),
        ("near top, mild fall (safe)",      7.5 + _GAP_TOP_SAFE - 0.2,   -2.0, 7.5,  True),
        ("near bottom, climbing (safe)",    7.5 - _GAP_BOT_SAFE + 0.2,    3.0, 7.5,  True),
        ("above gap_top (doomed)",          7.5 + _TOP_CLEARANCE + 0.3,   0.0, 7.5,  False),
        ("below gap_bot (doomed)",          7.5 - _BOT_CLEARANCE - 0.3,   0.0, 7.5,  False),
    ]
    failures = []
    states_t  = torch.empty(len(cases), 3, dtype=torch.float32)
    jumps_t   = torch.zeros(len(cases), dtype=torch.bool)
    for i, (label, pY, vY, gap_y, want_safe) in enumerate(cases):
        # Scalar sim: pillar at the same pX so X-overlap is active.
        s = (pY, vY, 0.0, ((0.0, gap_y),))
        sim_safe = _sim_frame(s, jump=False) is not None
        rp = _gap_threading_prob_instant(pY, vY, 0.0, gap_y)
        rew_safe = rp > 0.0
        states_t[i] = torch.tensor([pY, vY, 0.0])
        if sim_safe != want_safe or rew_safe != want_safe:
            failures.append(
                f"  {label}: pY={pY:.2f} vY={vY:+.1f} gap_y={gap_y} → "
                f"sim_safe={sim_safe}, reward_safe={rew_safe} (prob={rp:+.3f}), "
                f"want={want_safe}")
    # Vectorized sim must agree with scalar sim batch-wise (each case uses
    # its own gap_y, so we run them one at a time against per-case obstacles).
    for i, (label, _, _, gap_y, want_safe) in enumerate(cases):
        obs_t = torch.tensor([[0.0, gap_y]], dtype=torch.float32)
        _, alive = _sim_frame_v(states_t[i:i+1], jumps_t[i:i+1], obs_t)
        if bool(alive.item()) != want_safe:
            failures.append(f"  {label} (vectorized): alive={alive.item()}, want={want_safe}")
    if failures:
        raise AssertionError(
            "flappy_dqn safety-model self-check FAILED — sim and reward "
            "disagree on canonical clearance cases:\n" + "\n".join(failures))


_self_check()


def record_demos_synth(target_transitions=50_000,
                       max_duration_s=None,
                       output=None,
                       expert_depth=_EXPERT_TREE_DEPTH,
                       use_screencast=True,
                       report_every_s=15.0,
                       viz_port=None,
                       online_bc_weights=None,
                       online_bc_init_weights=None,
                       online_bc_lr=1e-3,
                       online_bc_batch=64,
                       online_bc_buffer=2000,
                       online_bc_step_every=1,
                       online_bc_val_every_nth=10,
                       online_bc_val_eval_every=200,
                       online_bc_weight_decay=0.0,
                       online_bc_augment_strong=False,
                       online_bc_dagger=False,
                       online_bc_dagger_warmup_steps=2000,
                       online_bc_dagger_mix_decay=10000):
    """Generate synthetic-expert demos by driving FlappyEnv with
    `_synthetic_expert_action`. Records pixel transitions in the same .npz
    format as `record_demos`, so `behavior_clone(demos_path=...)` consumes
    them unchanged.

    Stops at `target_transitions` (default 50k — toward the lower end of the
    50k–500k range in README's Path forward), or at `max_duration_s` if set.
    Requires the dev build with the agent wedge so window.__agentState is
    populated; FlappyEnv(use_state_wedge=True) raises if it isn't.

    `expert_depth` controls the forward-simulation tree-search depth (each
    step branches on jump/no-jump, so 2^depth leaves per call). Default 8
    is ~0.8 s lookahead and ~1 ms/decision.

    Online BC (if `online_bc_weights` is set): a QNet trains on the
    expert's actions in parallel with recording. We keep two ring buffers
    (jump / no-jump) of recent (s, a) pairs, so each gradient mini-batch
    is class-balanced (avoids the "always predict no-jump" collapse from
    the natural ~5% jump rate). One gradient step per agent decision by
    default. Weights are saved at the end and snapshotted every 10k
    transitions to {weights}.10k.pt, {weights}.20k.pt, etc.

    `online_bc_init_weights` warm-starts the QNet from an existing
    .pt checkpoint (useful for DAgger continuation from offline BC).

    Online overfit/underfit monitoring: every `online_bc_val_every_nth`
    incoming (state, label) pair is held out for a val pool (never used
    for training). Every `online_bc_val_eval_every` gradient steps the
    full val pool is forward-passed and val_loss / val_acc / val_jR /
    val_jP are logged alongside the running train loss. Underfit if both
    losses stay high, overfit if train << val, healthy if they converge.

    DAgger mode (if `online_bc_dagger=True`): after
    `online_bc_dagger_warmup_steps` training steps, the agent starts
    using the BC network's action to drive the game, with a linearly
    decaying mix probability β (1.0 → 0.0 over `online_bc_dagger_mix_decay`
    additional steps) of falling back to the expert action. The expert
    is ALWAYS queried for the *label* — DAgger trains on (BC's visited
    states, expert's actions), which is what closes the BC distribution-
    shift gap. The replay buffer (.npz) records the action that was
    actually applied to the game.
    """
    import sys as _s
    _s.stdout.reconfigure(line_buffering=True)

    if output is None:
        _ensure_dir(_DEMO_DIR)
        output = str(_DEMO_DIR / f"flappy_demos_synth_{time.strftime('%Y%m%d_%H%M%S')}.npz")

    # shaping=True so the recorded `r` carries gap_alignment + per-pillar
    # SCORE_REWARD. BC ignores reward, but DQfD / SQIL / etc. read these
    # values from the replay buffer when they treat the corpus as RL demos.
    env = FlappyEnv(shaping=True,
                    use_screencast=use_screencast,
                    use_state_wedge=True)
    rb  = ReplayBuffer(capacity=max(target_transitions, 100_000))
    viz = _AgentVizServer(port=viz_port) if viz_port else None

    online_bc = online_bc_weights is not None
    if online_bc:
        _ensure_dir(_MODEL_DIR)
        bc_device = _pick_device()
        bc_net = QNet().to(bc_device)
        if online_bc_init_weights is not None:
            bc_net.load_state_dict(
                torch.load(online_bc_init_weights, map_location=bc_device)
            )
            print(f"  online BC: warm-started from {online_bc_init_weights}")
        bc_opt = optim.Adam(bc_net.parameters(), lr=online_bc_lr,
                            weight_decay=online_bc_weight_decay)
        online_bc_aug_kwargs = _AUG_STRONG_KWARGS if online_bc_augment_strong else {}
        # Class-balanced sampling — each batch has equal jump / no-jump
        # samples so the loss isn't dominated by the 95% no-jump frames.
        jump_buf   = deque(maxlen=online_bc_buffer)
        nojump_buf = deque(maxlen=online_bc_buffer)
        # Held-out val pool for overfit/underfit detection. Never trained
        # on; periodically forward-passed for val_loss / val_acc.
        val_states  = deque(maxlen=online_bc_buffer)
        val_actions = deque(maxlen=online_bc_buffer)
        bc_step_count = 0
        sample_count = 0       # counts EVERY incoming (s, a), train+val
        last_loss = float("nan")
        # EMA-smoothed train loss for the health-status check; the raw
        # single-mini-batch loss bounces 0.2 step-to-step from sample
        # variance and would flicker the status pill on every poll.
        train_loss_ema = float("nan")
        TRAIN_EMA_ALPHA = 0.05
        last_val_loss = float("nan")
        last_val_acc = float("nan")
        last_val_jR = float("nan")
        last_val_jP = float("nan")
        next_snapshot = 10_000

    print(f"\n=== SYNTHETIC-EXPERT DEMO RECORDING ===")
    print(f"  target transitions: {target_transitions}")
    print(f"  expert_depth:       {expert_depth}")
    print(f"  output:             {output}")
    if online_bc:
        print(f"  online BC weights:  {online_bc_weights}")
        print(f"    lr={online_bc_lr}  batch={online_bc_batch}  "
              f"buffer={online_bc_buffer}/class  step_every={online_bc_step_every}")
        if online_bc_dagger:
            print(f"    DAgger: warmup={online_bc_dagger_warmup_steps}  "
                  f"mix_decay={online_bc_dagger_mix_decay}")
        if online_bc_init_weights:
            print(f"    warm-start: {online_bc_init_weights}")

    s = env.reset()
    cur_run = 0
    n_episodes = 0
    last_report = time.time()
    t_start = time.time()
    aux_targets = []   # parallel list to rb._buf — saved as 'aux' npz key
    try:
        while len(rb) < target_transitions:
            if max_duration_s is not None and time.time() - t_start >= max_duration_s:
                print(f"  hit max_duration_s={max_duration_s}, stopping early")
                break
            # Read wedge once: used for both expert action AND aux target.
            ag_state = _agent_state()
            aux = _aux_target_from_state(ag_state)
            # Always compute the expert action — it's the LABEL in DAgger
            # (and the action when not in DAgger mode).
            a_expert = _synthetic_expert_action(ag_state, depth=expert_depth)

            # Decide which action to APPLY to the game.
            a_apply = a_expert
            if online_bc and online_bc_dagger \
               and bc_step_count > online_bc_dagger_warmup_steps:
                with torch.no_grad():
                    bc_net.eval()
                    qv = bc_net(torch.from_numpy(s).unsqueeze(0).to(bc_device))
                    a_bc = int(qv.argmax(dim=1).item())
                steps_past_warmup = bc_step_count - online_bc_dagger_warmup_steps
                beta = max(0.0, 1.0 - steps_past_warmup / online_bc_dagger_mix_decay)
                a_apply = a_expert if random.random() < beta else a_bc

            s2, r, done = env.step(a_apply)
            rb.push(s, a_apply, r, s2, done)   # replay reflects what was DONE
            aux_targets.append(aux)            # parallel — same index as rb._buf entry
            cur_run += 1

            if viz is not None:
                # Use the EMA-smoothed train loss for status (raw last_loss
                # is per-batch noise) while still surfacing last_loss to the
                # display so the user can see the actual recent gradient.
                bc_status = (_bc_health_status(train_loss_ema, last_val_loss,
                                               last_val_acc)
                             if online_bc else None)
                bc_beta = None
                if online_bc and online_bc_dagger:
                    if bc_step_count > online_bc_dagger_warmup_steps:
                        bc_beta = max(
                            0.0,
                            1.0 - (bc_step_count - online_bc_dagger_warmup_steps)
                                  / online_bc_dagger_mix_decay,
                        )
                    else:
                        bc_beta = 1.0
                viz.update(
                    frame_stack=s, action=a_apply,
                    episode=n_episodes, step=cur_run,
                    epsilon=0.0, reward=r,
                    bc_step=(bc_step_count if online_bc else None),
                    bc_train_loss=(last_loss if online_bc else None),
                    bc_val_loss=(last_val_loss if online_bc else None),
                    bc_val_acc=(last_val_acc if online_bc else None),
                    bc_val_jR=(last_val_jR if online_bc else None),
                    bc_val_jP=(last_val_jP if online_bc else None),
                    bc_status=bc_status,
                    bc_beta=bc_beta,
                )

            if online_bc:
                s_tensor = torch.from_numpy(s)
                # Reserve every Nth incoming (s, expert_label) for the
                # held-out val pool — never used for training, only for
                # periodic over/underfit detection.
                if sample_count % online_bc_val_every_nth == 0:
                    val_states.append(s_tensor)
                    val_actions.append(a_expert)
                else:
                    # Train pool: class-balanced ring buffers, label = expert.
                    if a_expert == 1:
                        jump_buf.append(s_tensor)
                    else:
                        nojump_buf.append(s_tensor)
                sample_count += 1

                # Class-balanced gradient step when both buffers have
                # enough samples for a half-batch.
                half = online_bc_batch // 2
                if (len(jump_buf) >= half and len(nojump_buf) >= half
                    and len(rb) % online_bc_step_every == 0):
                    j_idx = random.sample(range(len(jump_buf)), half)
                    n_idx = random.sample(range(len(nojump_buf)), half)
                    s_batch = torch.stack(
                        [jump_buf[i] for i in j_idx]
                        + [nojump_buf[i] for i in n_idx]
                    ).to(bc_device)
                    a_batch = torch.tensor(
                        [1] * half + [0] * half, dtype=torch.int64,
                        device=bc_device,
                    )
                    s_batch = _augment_batch(s_batch, **online_bc_aug_kwargs)
                    bc_net.train()
                    logits = bc_net(s_batch)
                    loss = F.cross_entropy(logits, a_batch)
                    bc_opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(bc_net.parameters(), 10.0)
                    bc_opt.step()
                    last_loss = loss.item()
                    if math.isnan(train_loss_ema):
                        train_loss_ema = last_loss
                    else:
                        train_loss_ema = (1.0 - TRAIN_EMA_ALPHA) * train_loss_ema \
                                         + TRAIN_EMA_ALPHA * last_loss
                    bc_step_count += 1

                    # Periodic val-set forward pass for overfit detection.
                    if (bc_step_count % online_bc_val_eval_every == 0
                        and len(val_states) >= half):
                        with torch.no_grad():
                            bc_net.eval()
                            v_s = torch.stack(list(val_states)).to(bc_device)
                            v_a = torch.tensor(list(val_actions),
                                               dtype=torch.int64, device=bc_device)
                            v_logits = bc_net(v_s)
                            last_val_loss = float(
                                F.cross_entropy(v_logits, v_a).item()
                            )
                            v_pred = v_logits.argmax(dim=1)
                            last_val_acc = float((v_pred == v_a).float().mean().item())
                            n_jump = int(v_a.sum().item())
                            n_pred_jump = int((v_pred == 1).sum().item())
                            tp_jump = int(((v_pred == 1) & (v_a == 1)).sum().item())
                            last_val_jR = float(tp_jump / max(n_jump, 1))
                            last_val_jP = float(tp_jump / max(n_pred_jump, 1))
                # Periodic snapshot.
                if len(rb) >= next_snapshot:
                    snap_path = f"{online_bc_weights}.{next_snapshot // 1000}k.pt"
                    torch.save({k: v.cpu() for k, v in bc_net.state_dict().items()},
                               snap_path)
                    print(f"    [{time.time()-t_start:6.1f}s] BC snapshot @ "
                          f"{len(rb)} → {snap_path}  loss={last_loss:.3f}  "
                          f"steps={bc_step_count}")
                    next_snapshot += 10_000

            if done:
                n_episodes += 1
                elapsed = time.time() - t_start
                bc_str = ""
                if online_bc:
                    bc_str = (f"  bc_loss={last_loss:.3f} "
                              f"val={last_val_loss:.3f} "
                              f"val_acc={100*last_val_acc:.0f}% "
                              f"jR={100*last_val_jR:.0f}% jP={100*last_val_jP:.0f}%")
                print(f"  [{elapsed:6.1f}s] episode {n_episodes}: "
                      f"{cur_run} steps (~{0.1*cur_run:.1f}s)  "
                      f"total={len(rb)}/{target_transitions}{bc_str}")
                cur_run = 0
                s = env.reset()
            else:
                s = s2
            now = time.time()
            if now - last_report >= report_every_s:
                bc_str = ""
                if online_bc:
                    # train-vs-val gap is the over/underfit signal:
                    #   train << val  → overfit
                    #   both high     → underfit
                    #   converging    → healthy
                    bc_str = (f"  bc_steps={bc_step_count} "
                              f"train={last_loss:.3f} val={last_val_loss:.3f} "
                              f"val_acc={100*last_val_acc:.0f}% "
                              f"jR={100*last_val_jR:.0f}% jP={100*last_val_jP:.0f}%")
                    if online_bc_dagger and bc_step_count > online_bc_dagger_warmup_steps:
                        beta = max(0.0,
                                   1.0 - (bc_step_count - online_bc_dagger_warmup_steps)
                                         / online_bc_dagger_mix_decay)
                        bc_str += f" β={beta:.2f}"
                print(f"  [{now-t_start:6.1f}s] tuples={len(rb)}  "
                      f"episodes={n_episodes}  current_run={cur_run}{bc_str}")
                last_report = now
    except KeyboardInterrupt:
        print("\n  interrupted")

    # rb may have evicted older entries via deque; trim aux to match.
    aux_arr = np.asarray(aux_targets[-len(rb._buf):], dtype=np.float32)
    rb.save(output, aux=aux_arr)
    print(f"\n=== RECORDING DONE ===")
    print(f"  saved {len(rb)} transitions to {output}  (with aux targets)")
    print(f"  episodes:  {n_episodes}")
    print(f"  elapsed:   {time.time()-t_start:.1f}s")
    if online_bc:
        torch.save({k: v.cpu() for k, v in bc_net.state_dict().items()},
                   online_bc_weights)
        print(f"  online BC weights → {online_bc_weights}  "
              f"(loss={last_loss:.3f}, steps={bc_step_count})")
    return rb
