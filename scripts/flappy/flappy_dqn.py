"""Flappy Anna 3D DQN agent — single-file implementation."""
import csv
import json
import math
import os
import pathlib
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


def _start_screencast(every_nth_frame=3, max_width=1134, max_height=793, quality=55):
    """Begin a Page.startScreencast stream. Idempotent."""
    global _SCREENCAST_STARTED
    if _SCREENCAST_STARTED:
        return
    cdp("Page.startScreencast", format="jpeg", quality=quality,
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


def _to_84(arr):
    """RGB array (H, W, 3) → grayscale 84×84 float32 in [0,1]."""
    img = Image.fromarray(arr).convert("L").resize(RESIZE, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


# --- Source-driven state read (training time only) -------------------------
# When the game is served from a dev build with the agent-wedge applied
# (see /Users/guiguan/Documents/Projects/flappy-anna-3d/src/main.ts —
# `window.__agentState` is set every frame), we can read playerY,
# worldOffset, mode, and the active obstacles' gapCenterY directly.
# This is TRAINING-TIME ONLY — the deployed policy still acts on pixels.
def _agent_state():
    """Return dict from window.__agentState, or None if not exposed."""
    return js("return window.__agentState ? window.__agentState : null;")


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


# --- Reward shaping: gap-alignment bonus -----------------------------------
# The pillars in Flappy Anna come in pairs (top + bottom) with a 5-world-unit
# gap centered at a randomized `gapCenterY`. The camera follows Anna, so when
# Anna's altitude matches the gap's altitude the gap appears at the SCREEN
# CENTER. We compute that alignment from the raw screenshot and turn it into
# a per-step bonus that the agent's actions can change (jumping shifts Anna's
# altitude → shifts the gap's screen-y).

GAP_TARGET_Y_NORM = 0.50      # ideal screen-y for gap center (camera-centered)
GAP_BONUS_MAX     = 0.10      # max bonus per step when perfectly aligned
PILLAR_R_LO, PILLAR_R_HI = 150, 220
PILLAR_G_LO, PILLAR_G_HI = 120, 195
PILLAR_B_LO, PILLAR_B_HI =  85, 160


def _gap_alignment_bonus(arr):
    """Return alignment bonus in [0, GAP_BONUS_MAX]. Detect tan pillar pixels
    in a strip just right of Anna's x-position, find the largest vertical run
    of non-pillar rows (the gap), and reward proximity to screen center."""
    H, W = arr.shape[:2]
    r = arr[:, :, 0].astype(int)
    g = arr[:, :, 1].astype(int)
    b = arr[:, :, 2].astype(int)
    pillar = ((r > PILLAR_R_LO) & (r < PILLAR_R_HI) &
              (g > PILLAR_G_LO) & (g < PILLAR_G_HI) &
              (b > PILLAR_B_LO) & (b < PILLAR_B_HI) &
              (r > b + 30) & (r >= g + 5))
    strip = pillar[:, int(W * 0.55): int(W * 0.95)]
    per_row = strip.sum(axis=1)
    if per_row.max() < 10:
        return 0.0                           # no pillar visible
    threshold = max(8, int(per_row.max() // 3))
    is_pillar_row = per_row > threshold
    # largest contiguous run of non-pillar rows = gap
    best_n = best_start = 0
    cur_start = -1
    cur_n = 0
    for i in range(H):
        if not is_pillar_row[i]:
            if cur_start < 0:
                cur_start = i
            cur_n += 1
            if cur_n > best_n:
                best_n = cur_n
                best_start = cur_start
        else:
            cur_start = -1
            cur_n = 0
    if best_n < int(H * 0.10):               # gap too small to be the real gap
        return 0.0
    gap_y_norm = (best_start + best_n / 2) / H
    diff = abs(gap_y_norm - GAP_TARGET_Y_NORM)
    return float(max(0.0, 1.0 - 2.0 * diff) * GAP_BONUS_MAX)


# Game-source constants (from src/constants.ts and ObstacleSpawner.ts).
# Used to compute the exact alignment bonus from window.__agentState.
GAP_HALF_WORLD       = 2.5    # half of GAP=5; pillar is "safe" within ±2.5
WORLD_GROUND_Y       = 0.5
WORLD_CEILING_Y      = 15.0

# Per-pillar reward when the game's `score` field advances. Big enough
# to dominate the +0.1/step alive bonus so the agent is pulled toward
# pillar-passage rather than getting stuck in a "fly away from obstacles
# and hover" local optimum. Activates only when shaping=True AND
# use_state_wedge=True (score is read from window.__agentState).
SCORE_REWARD         = 5.0


def _gap_alignment_bonus_from_state(state):
    """Source-truth version of the gap-alignment bonus. Reads the next
    obstacle's gapCenterY from window.__agentState and computes how far
    Anna's playerY is from it. Returns 0..GAP_BONUS_MAX."""
    if state is None or state.get("mode") != 1:
        return 0.0
    pY = state["playerY"]
    pX = state["worldOffset"]      # Anna's x in world coords
    obstacles = state.get("obstacles") or []
    # Find the next obstacle ahead (smallest x > pX).
    ahead = [o for o in obstacles if o["x"] >= pX - 0.1]
    if not ahead:
        return 0.0
    nxt = min(ahead, key=lambda o: o["x"])
    diff = abs(pY - nxt["gapCenterY"])
    # Linear: max bonus when perfectly aligned, zero at distance 5 (= 2x gap radius).
    bonus = max(0.0, 1.0 - diff / 5.0) * GAP_BONUS_MAX
    return float(bonus)


def _lock_viewport():
    """Force the page to 1134x793 with deviceScaleFactor=2. Idempotent —
    safe to call repeatedly. Required because CLIP, _state_label thresholds,
    and gap detection are calibrated for that resolution."""
    cdp("Emulation.setDeviceMetricsOverride",
        width=1134, height=793, deviceScaleFactor=2, mobile=False)


class FlappyEnv:
    """Gym-like wrapper. Observation: (4, 84, 84) float32. Action: {0,1}."""

    def __init__(self, shaping=False, use_screencast=False, use_state_wedge=False):
        _lock_viewport()
        _install_warn_hook()
        self._frames = deque(maxlen=FRAME_STACK)
        self._shaping = shaping
        self._use_screencast = use_screencast
        self._use_state_wedge = use_state_wedge
        if use_screencast:
            _start_screencast()
        self._grab = _grab_rgb_screencast if use_screencast else _grab_rgb
        # Sanity check: if asked for the state wedge, confirm it's available.
        if use_state_wedge:
            s = _agent_state()
            if s is None:
                raise RuntimeError(
                    "use_state_wedge=True but window.__agentState is undefined. "
                    "Make sure the dev build with the wedge in main.ts is loaded."
                )

    def _stack(self):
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
        t0 = time.time()
        while time.time() - t0 < deadline_s:
            arr = self._grab()
            st = self._state(arr)
            if st == "GAME":
                return True, arr
            if st == "GAMEOVER":
                time.sleep(0.55)        # GAME OVER 30-frame input cooldown
                click_at_xy(*CENTER)
                _slow_press()
                time.sleep(0.30)
            else:  # TITLE
                click_at_xy(*CENTER)
                _slow_press()
                time.sleep(0.30)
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
        else:
            self._prev_score = 0
        f = _to_84(arr)
        self._frames.clear()
        for _ in range(FRAME_STACK):
            self._frames.append(f)
        return self._stack()

    def step(self, action):
        if action == 1:
            _slow_press()
        else:
            time.sleep(HOLD_MS / 1000)   # match the slow_press cadence so step rate is stable
        arr = self._grab()
        d = _latest_new_death()
        done = d is not None
        reward = -1.0 if done else 0.10
        if self._shaping and not done:
            if self._use_state_wedge:
                # Source-truth: read playerY + active obstacles from the
                # game's own state. Cleaner than pixel detection.
                ag_state = _agent_state()
                reward += _gap_alignment_bonus_from_state(ag_state)
                # Per-pillar bonus: each time the game's score increments,
                # award SCORE_REWARD. This is the milestone signal that
                # distinguishes "thread the gap" from "hover safely" — the
                # +0.1/step alive bonus alone gives identical reward to
                # both strategies and traps the agent in local optima.
                if ag_state is not None:
                    cur_score = int(ag_state.get("score") or 0)
                    if cur_score > self._prev_score:
                        reward += SCORE_REWARD * (cur_score - self._prev_score)
                        self._prev_score = cur_score
            else:
                reward += _gap_alignment_bonus(arr)
        f = _to_84(arr)
        self._frames.append(f)
        return self._stack(), float(reward), bool(done)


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


class QNet(nn.Module):
    """Standard Atari-DQN architecture (Mnih et al. 2015): 32→64→64 conv
    channels, 512-unit fc layer, ~1.68M params. Original repo used a
    half-width version (16→32→32, fc 128, ~222K params) which trained
    faster but plateaued at val_jP=24% — i.e. it found the right *jump
    timing* (recall 87 %) but couldn't learn *when not to jump*
    (precision 24 %). The bigger network gives the convnet enough
    capacity to disambiguate jump-needed from no-jump-needed pixel
    states, which is the failure mode that capped BC at ~10 s avg life."""

    HIDDEN_DIM = 512

    def __init__(self, n_actions=2, in_channels=FRAME_STACK):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1   = nn.Linear(64 * 7 * 7, self.HIDDEN_DIM)
        self.fc2   = nn.Linear(self.HIDDEN_DIM, n_actions)

    def features(self, x):
        """Conv→fc1 stack producing the HIDDEN_DIM hidden vector. Used by
        QNetAux and ResidualQNet to avoid re-implementing the backbone."""
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.flatten(1)
        return F.relu(self.fc1(x))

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

    def __init__(self, n_actions=2, in_channels=FRAME_STACK,
                 n_aux=_AUX_DIM, aux_hidden=64):
        super().__init__(n_actions=n_actions, in_channels=in_channels)
        self.n_aux = n_aux
        self.aux_fc1 = nn.Linear(self.HIDDEN_DIM, aux_hidden)
        self.aux_fc2 = nn.Linear(aux_hidden, n_aux)

    def forward_aux(self, x):
        """Return (action_logits, aux_pred). Use during training only —
        deployment should call forward() (inherited) which skips the aux
        path entirely."""
        h = self.features(x)
        action = self.fc2(h)
        aux = self.aux_fc2(F.relu(self.aux_fc1(h)))
        return action, aux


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
    def __init__(self, capacity=10_000):
        # Each entry stores two (4, 84, 84) float32 arrays — ~225 KB/entry.
        # 10k capacity ≈ 2.25 GB peak RSS; budget accordingly on small machines.
        self._buf    = deque(maxlen=capacity)   # FIFO self-play
        self._pinned = []                        # never-evicted (e.g. demos)

    def push(self, s, a, r, s2, d):
        self._buf.append((s, a, r, s2, d))

    def push_pinned(self, s, a, r, s2, d):
        self._pinned.append((s, a, r, s2, d))

    def sample(self, batch_size, pinned_frac=0.25):
        """Sample a batch. If pinned transitions exist, allocate up to
        `pinned_frac` of the batch to them — guarantees demo experience is
        in every gradient update regardless of self-play eviction."""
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
        s_b  = np.stack([x[0] for x in items]).astype(np.float32, copy=False)
        a_b  = np.array([x[1] for x in items], dtype=np.int64)
        r_b  = np.array([x[2] for x in items], dtype=np.float32)
        s2_b = np.stack([x[3] for x in items]).astype(np.float32, copy=False)
        d_b  = np.array([x[4] for x in items], dtype=np.float32)
        return s_b, a_b, r_b, s2_b, d_b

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
        s_arr  = np.empty((n, FRAME_STACK, 84, 84), dtype=np.uint8)
        s2_arr = np.empty((n, FRAME_STACK, 84, 84), dtype=np.uint8)
        a_arr  = np.empty(n, dtype=np.int64)
        r_arr  = np.empty(n, dtype=np.float32)
        d_arr  = np.empty(n, dtype=np.float32)
        for i, (s, a, r, s2, d) in enumerate(self._buf):
            s_arr[i]  = (s  * 255.0).astype(np.uint8)
            s2_arr[i] = (s2 * 255.0).astype(np.uint8)
            a_arr[i]  = a
            r_arr[i]  = r
            d_arr[i]  = d
        kwargs = dict(s=s_arr, a=a_arr, r=r_arr, s2=s2_arr, d=d_arr)
        if aux is not None:
            aux_arr = np.asarray(aux, dtype=np.float32)
            if len(aux_arr) != n:
                raise ValueError(f"aux length {len(aux_arr)} != buffer length {n}")
            kwargs["aux"] = aux_arr
        np.savez(path, **kwargs)

    def load(self, path):
        """Inverse of save(). Pushes loaded transitions onto the FIFO self-play
        buffer; if the file holds more than `capacity`, only the most recent
        entries survive (deque eviction)."""
        data = np.load(path)
        s_arr  = data["s"];  a_arr = data["a"];  r_arr = data["r"]
        s2_arr = data["s2"]; d_arr = data["d"]
        for i in range(len(a_arr)):
            self._buf.append((
                s_arr[i].astype(np.float32) / 255.0,
                int(a_arr[i]),
                float(r_arr[i]),
                s2_arr[i].astype(np.float32) / 255.0,
                bool(d_arr[i]),
            ))

    def load_pinned(self, path):
        """Load transitions into the pinned section (never evicted). Use for
        DQfD-style demonstrations that should appear in every gradient batch."""
        data = np.load(path)
        s_arr  = data["s"];  a_arr = data["a"];  r_arr = data["r"]
        s2_arr = data["s2"]; d_arr = data["d"]
        for i in range(len(a_arr)):
            self._pinned.append((
                s_arr[i].astype(np.float32) / 255.0,
                int(a_arr[i]),
                float(r_arr[i]),
                s2_arr[i].astype(np.float32) / 255.0,
                bool(d_arr[i]),
            ))


def _epsilon(step, eps_start=1.0, eps_end=0.05, decay_steps=5_000):
    frac = min(step / decay_steps, 1.0)
    return eps_start + (eps_end - eps_start) * frac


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
        self._latest = {"frames": None, "action": None, "q0": None, "q1": None,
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
        print(f"[viz] open http://127.0.0.1:{port}/ in a new tab to watch the agent")

    def update(self, frame_stack=None, action=None, q_values=None,
               episode=None, step=None, epsilon=None, reward=None, ret=None,
               playerY=None, gapY=None,
               bc_step=None, bc_train_loss=None, bc_val_loss=None,
               bc_val_acc=None, bc_val_jR=None, bc_val_jP=None,
               bc_status=None, bc_beta=None):
        """Push latest data. frame_stack: (4, 84, 84) float32 in [0,1].
        q_values: tensor or array of shape (2,)."""
        upd = {}
        if frame_stack is not None:
            # Encode each of the 4 frames as a small PNG, base64 them.
            frames_b64 = []
            for i in range(frame_stack.shape[0]):
                img = (frame_stack[i] * 255).astype(np.uint8)
                buf = io.BytesIO()
                Image.fromarray(img, mode="L").save(buf, format="PNG")
                frames_b64.append(base64.b64encode(buf.getvalue()).decode())
            upd["frames"] = frames_b64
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
          demos_path=None, pinned_demos_path=None,
          use_state_wedge=False, viz_port=None,
          sqil=False, sqil_pinned_frac=0.5,
          residual=False, residual_hidden=64):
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
                          use_state_wedge=use_state_wedge)
    viz       = _AgentVizServer(port=viz_port) if viz_port else None
    device    = _pick_device()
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
        online = QNet().to(device)
        target = QNet().to(device)
        if init_weights_path is not None:
            online.load_state_dict(torch.load(init_weights_path, map_location=device))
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
    if pinned_demos_path is not None and pathlib.Path(pinned_demos_path).exists():
        rb.load_pinned(pinned_demos_path)
        if sqil:
            n_dropped = _sqil_relabel_in_place(rb._pinned)
            if n_dropped:
                print(f"  SQIL: dropped {n_dropped} terminal pinned-demo transitions")
        print(f"loaded {rb.n_pinned()} PINNED demo transitions from {pinned_demos_path}")
    opt       = optim.Adam([p for p in online.parameters() if p.requires_grad], lr=lr)
    if optimizer_path is not None and pathlib.Path(optimizer_path).exists():
        opt.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
        print(f"loaded optimizer state from {optimizer_path}")

    BATCH = 32
    GAMMA = 0.99
    LEARN_EVERY = 4
    SYNC_EVERY = 500

    def eps_now(s):
        return _epsilon(s, eps_start=eps_start, eps_end=eps_end, decay_steps=decay_steps)

    step = 0
    log_rows = []
    log_f = open(log_path, "w", newline="")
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
                # construction, no shaping or BC loss needed. Death transitions
                # keep their original -1 reward so the agent still has a
                # negative signal to avoid (vanilla SQIL uses 0 here too, but
                # for Flappy the death penalty is essential).
                r_buffer = (-1.0 if (sqil and done) else 0.0 if sqil else r)
                rb.push(s, a, r_buffer, s2, done)

                if viz is not None:
                    # Pull current world state for the viz only — never
                    # leaks into the policy.
                    ag = _agent_state() if use_state_wedge else None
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
                    s_b, a_b, r_b, s2_b, d_b = rb.sample(BATCH, pinned_frac=pinned_frac)
                    s_t   = torch.from_numpy(s_b).to(device)
                    s2_t  = torch.from_numpy(s2_b).to(device)
                    a_t   = torch.from_numpy(a_b).to(device)
                    r_t   = torch.from_numpy(r_b).to(device)
                    d_t   = torch.from_numpy(d_b).to(device)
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
            print(f"ep={ep:3d}  R={ep_return:6.2f}  len={ep_length:3d}  eps={eps:.3f}  loss={avg_loss:.4f}")
    finally:
        log_f.close()

    torch.save({k: v.cpu() for k, v in online.state_dict().items()}, weights_path)
    print(f"saved weights to {weights_path}")
    if replay_path is not None:
        rb.save(replay_path)
        print(f"saved {len(rb)} transitions to {replay_path}")
    if optimizer_path is not None:
        torch.save(opt.state_dict(), optimizer_path)
        print(f"saved optimizer state to {optimizer_path}")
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
            viz.update(frame_stack=s, action=a, q_values=qv[0],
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
                     residual=False, residual_hidden=64):
    """Greedy rollout that keeps restarting on death. Runs until `duration_s`
    elapses (or forever if None — Ctrl-C to stop). Prints rolling stats every
    `report_every_s`. Set `use_screencast=True` for flicker-free playback."""
    if weights_path is None:
        weights_path = str(_MODEL_DIR / "flappy_qnet.pt")
    env = FlappyEnv(use_screencast=use_screencast,
                    use_state_wedge=use_state_wedge)
    viz = _AgentVizServer(port=viz_port) if viz_port else None
    device = _pick_device()
    if residual:
        net = ResidualQNet(QNet().to(device), hidden=residual_hidden).to(device)
    else:
        net = QNet().to(device)
    net.load_state_dict(torch.load(weights_path, map_location=device))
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
                print(f"t={now-t0:6.1f}s  deaths={deaths:3d}  steps={total_steps:5d}  "
                      f"longest={max(runs):3d} ({0.1*max(runs):.1f}s)  "
                      f"avg_recent20={sum(recent)/len(recent):.1f} ({0.1*sum(recent)/len(recent):.2f}s)")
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
    corpus. Returns the count of terminals dropped."""
    survivors = [(s_, a_, 1.0, s2_, d_)
                 for (s_, a_, _r, s2_, d_) in transitions if not d_]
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
    # Strip aux head before saving: the deployed policy uses only the
    # action head, and keeping the aux keys forces every eval / fine-tune
    # caller to know they need QNetAux (or strict=False). Aux-supervised
    # training already happened; the deploy file becomes a plain QNet.
    state = {k: v.cpu() for k, v in net.state_dict().items()
             if not k.startswith("aux_")}
    torch.save(state, weights_path)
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

                # Death check
                d = _latest_new_death()
                done = d is not None
                reward = -1.0 if done else 0.10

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

# --- Collision geometry (from ObstacleSpawner.ts + main.ts player meshes) ---
# Pillar bodies span gapCenterY ± [PILLAR_HALF_HEIGHT, PILLAR_HALF_HEIGHT + GAP/2]
# i.e. top pillar's bottom edge sits at gapCenterY + GAP/2 = gapCenterY + 2.5,
# bottom pillar's top edge at gapCenterY - 2.5. Both AABBs are shrunk by 0.1.
# Player AABB (capsule + head + cap + wings, conservative): ~0.95 above center,
# ~0.65 below, ~0.65 each side. Also shrunk by 0.1.
# Effective safe zone (when worldOffset is within X-overlap of a pillar):
#   gapCenterY - _y_gap_bot(vY)  <  playerY  <  gapCenterY + _y_gap_top(vY)
# Player AABB derived from main.ts geometry: capsule body (-0.65 to +0.65),
# head sphere (top at +0.98), cap-dome scaled sphere (top at +1.16). Width
# dominated by wings at ±0.675. Pillar body cylinder ±0.5/0.62. Both AABBs
# shrunk by 0.1 in the game's collision check.
#
# Upright safe zone: pY < gapY + 1.54, pY > gapY - 2.05.
#
# At |vY|=MAX_FALL_SPEED the game rotates Anna by ±30°, growing her AABB
# vertically by ~0.20 (rotated 1.81×1.35 box) — the safe zone shrinks
# linearly with |vY|. Margins are intentionally a hair tighter than the
# pure derivation to absorb residual sim-vs-real mismatch (frame-count
# jitter, Three.js's exact AABB vs my analytic one).
_X_OVERLAP_DIST   = 1.05   # |worldOffset - pillar.x| below this → overlapping
_Y_GAP_TOP_BASE   = 1.50   # upright max playerY - gapCenterY before clipping top
_Y_GAP_BOT_BASE   = 2.00   # upright max gapCenterY - playerY before clipping bottom
_ROTATION_GROWTH  = 0.15   # extra Y half-extent at terminal vY


def _y_gap_top(vY):
    return _Y_GAP_TOP_BASE - _ROTATION_GROWTH * abs(vY) / _MAX_FALL_SPEED


def _y_gap_bot(vY):
    return _Y_GAP_BOT_BASE - _ROTATION_GROWTH * abs(vY) / _MAX_FALL_SPEED

# Default expert tree-search depth. 8 agent steps ≈ 0.8 s lookahead at 10 Hz.
# Each call evaluates 2^D leaves; D=8 → ~1 ms per decision in pure Python.
_EXPERT_TREE_DEPTH = 8


def _sim_frame(s, jump):
    """Apply one 60 Hz game-frame to a sim state. Returns the new state, or
    None if Anna died this frame (out of bounds or pillar AABB collision).
    `s` is a 4-tuple (playerY, vY, worldOffset, obstacles_tuple)."""
    pY, vY, pX, obs = s
    if jump:
        vY = _JUMP_VELOCITY
    vY += _GRAVITY * _DT_FRAME
    if vY > _MAX_FALL_SPEED:    vY = _MAX_FALL_SPEED
    elif vY < -_MAX_FALL_SPEED: vY = -_MAX_FALL_SPEED
    pY += vY * _DT_FRAME
    pX += _SCROLL_SPEED * _DT_FRAME
    if pY > _CEILING_Y or pY < _GROUND_Y:
        return None
    if obs:
        top_margin = _y_gap_top(vY)
        bot_margin = _y_gap_bot(vY)
        for ox, gY in obs:
            if -_X_OVERLAP_DIST < (pX - ox) < _X_OVERLAP_DIST:
                if pY > gY + top_margin or pY < gY - bot_margin:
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


def _leaf_score(s):
    """Heuristic value of a terminal sim state. Higher = safer.
    -inf for dead leaves; otherwise rewards Anna being close to the
    next gap's altitude *at the leaf state itself*, plus a small bonus
    for staying away from world bounds.

    NOTE: trying to project Anna's free-fall trajectory forward to the
    obstacle (so the leaf score evaluates "where she'll arrive" rather
    than "where she is now") regressed live play (avg life 9.8 s →
    ~5 s). Tried adding a 0.4-weighted second-obstacle term in
    addition: also regressed live (deeper depths catastrophic, depth=8
    no improvement). The simple "be near gap altitude now" heuristic
    naturally encourages oscillation around the gap and is the most
    robust option found so far. Further improvements likely need a
    different *algorithm* (e.g. closed-form trajectory optimization)
    rather than a smarter leaf score."""
    if s is None:
        return -1e9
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


_EXPERT_LAG_COMPENSATION_S = 0.0   # disabled by default — empirically regresses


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
    pY = states[:, 0]
    vY = states[:, 1]
    pX = states[:, 2]
    # Jump (sets vY = +5) precedes the gravity tick, matching the game's
    # gameState.ts:  jumpStarted -> vY := JUMP_VELOCITY; vY += g*dt; clamp; pY += vY*dt.
    vY = torch.where(jumps, torch.full_like(vY, _JUMP_VELOCITY), vY)
    vY = vY + _GRAVITY * _DT_FRAME
    vY = torch.clamp(vY, -_MAX_FALL_SPEED, _MAX_FALL_SPEED)
    pY = pY + vY * _DT_FRAME
    pX = pX + _SCROLL_SPEED * _DT_FRAME
    alive = (pY > _GROUND_Y) & (pY < _CEILING_Y)
    if obstacles.shape[0] > 0:
        ox = obstacles[:, 0]   # (M,)
        gY = obstacles[:, 1]   # (M,)
        dx = pX.unsqueeze(1) - ox.unsqueeze(0)                              # (B, M)
        in_overlap = (dx > -_X_OVERLAP_DIST) & (dx < _X_OVERLAP_DIST)       # (B, M)
        abs_vY = vY.abs()                                                   # (B,)
        top_margin = (_Y_GAP_TOP_BASE
                      - _ROTATION_GROWTH * abs_vY / _MAX_FALL_SPEED)        # (B,)
        bot_margin = (_Y_GAP_BOT_BASE
                      - _ROTATION_GROWTH * abs_vY / _MAX_FALL_SPEED)        # (B,)
        py_b   = pY.unsqueeze(1)                                            # (B, 1)
        gY_m   = gY.unsqueeze(0)                                            # (1, M)
        top_bm = top_margin.unsqueeze(1)                                    # (B, 1)
        bot_bm = bot_margin.unsqueeze(1)                                    # (B, 1)
        unsafe = ((py_b > gY_m + top_bm) | (py_b < gY_m - bot_bm)) & in_overlap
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
        safe_bot = ng - _y_gap_bot(vY_at_nx) + 0.3
        if py_at_nx < safe_bot:
            return 1   # would undershoot this gap — jump now
    return 0


def _synthetic_expert_action(state, depth=_EXPERT_TREE_DEPTH,
                             lag_s=_EXPERT_LAG_COMPENSATION_S):
    """Forward-simulation expert action (0=no-op, 1=jump). Reads
    window.__agentState fields (playerY, playerVelocityY, worldOffset,
    obstacles) and runs depth-limited tree search over future jump/no-jump
    sequences. Picks the action whose subtree maximizes the leaf
    heuristic (gap-proximity + bound-margin); deterministic, ties go to
    no-jump (Anna only jumps when it's strictly better).

    `depth` defaults to 8 (~0.8 s lookahead, 256 leaves, ~1 ms/call).

    `lag_s` (default 0.05 s) projects the input state forward by lag_s
    under free-fall before running the search. Compensates for the
    observation→action latency: by the time the chosen action takes
    effect in the live game, ~50-100ms have passed (slow_press hold +
    screencast frame wait + tree-search compute), so Anna's actual
    state has drifted from what the agent observed. Planning against
    the lag-projected state aligns the search horizon with the true
    action-effective time. Set to 0.0 for no compensation (matches the
    pre-lag-fix behaviour used by all unit tests / closed-loop sims)."""
    if state is None or state.get("mode") != 1:
        return 0
    pY = float(state["playerY"])
    vY = float(state.get("playerVelocityY") or 0.0)
    pX = float(state.get("worldOffset") or 0.0)
    if lag_s > 0.0:
        # Project pY, vY forward under free fall (no jump assumed during
        # lag — even if the agent decides to jump, the keydown→jumpStarted
        # flow takes a frame on the game side anyway).
        vY_lag = vY + _GRAVITY * lag_s
        if vY_lag < -_MAX_FALL_SPEED: vY_lag = -_MAX_FALL_SPEED
        # Trapezoidal integration for pY (linear if no terminal-vel kick-in).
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
    score_j = _tree_score(sj, depth - 1)
    score_n = _tree_score(sn, depth - 1)
    return 1 if score_j > score_n else 0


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
