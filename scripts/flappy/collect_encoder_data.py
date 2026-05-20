"""Collect (raw_RGB, agent_state) pairs for SalientEncoder training.

Runs the synth expert in mixed-mode for `duration_s` seconds, captures
the 3D-rendered screencast frame at each agent step, and pairs it with
the wedge state. State is what `_render_target_2d` will turn into the
supervised target during training.

Output: a single .npz with two arrays:
  frames: (N, 128, 208, 3) uint8  — resized to encoder input size
  states: (N,) object (np.array of dicts) — agent state at each step

~12 k pairs per 10 minutes of play; ~300-500 MB on disk after compression.
"""
import sys, os, pathlib

# Force CPU for env loop (encoder isn't running yet, no MPS needed).
os.environ["BU_DEVICE"] = "cpu"

sys.path.insert(0, "/Users/guiguan/Documents/Projects/flappy-anna-3d-fsd/scripts/flappy")

import time, random
from collections import deque
import numpy as np
from PIL import Image
from flappy_dqn import (FlappyEnv, _agent_state, _synthetic_expert_action,
                       _grab_rgb_screencast, _AgentVizServer,
                       push_state_render_to_viz,
                       RESIZE_SALIENT_WH, RESIZE_SALIENT_HW,
                       ENCODER_INPUT_WH, ENCODER_INPUT_HW,
                       FRAME_STACK, PIXEL_FORMAT_GRAY84, _DEMO_DIR)

DURATION_S    = 1800                                # 30 minutes of data
HARD_MODE_FRAC = 0.4
OUTPUT_PATH = str(_DEMO_DIR / "encoder_data.npz")
VIZ_PORT    = 8200                                  # show 2D state render live

print(f"=== collect_encoder_data started ===")
print(f"  duration   : {DURATION_S} s (~{DURATION_S * 12} pairs at ~12 Hz step rate)")
print(f"  hard_mode  : {HARD_MODE_FRAC * 100:.0f}% of episodes")
print(f"  output     : {OUTPUT_PATH}")

# Use the cheapest env config — we only need raw frames + state, not the
# salient preprocessing pipeline (which would add ~10 ms/step).
env = FlappyEnv(shaping=False, use_screencast=True, use_state_wedge=True,
                pixel_format=PIXEL_FORMAT_GRAY84)
viz = _AgentVizServer(port=VIZ_PORT)
print(f"  viz        : http://127.0.0.1:{VIZ_PORT}/ (2D state-rendered preview)")

# Rolling frame stack for the viz (4-frame display).
VH, VW = RESIZE_SALIENT_HW
viz_frames = deque(maxlen=FRAME_STACK)
for _ in range(FRAME_STACK):
    viz_frames.append(np.zeros((VH, VW), dtype=np.float32))

# Chunked save strategy: each chunk of CHUNK_SIZE frames is flushed to
# its own .npz file. Prior in-memory-only approaches reached 8000 pairs
# then macOS killed the process for memory pressure (4.8 GB pre-alloc +
# browser + Python overhead exceeded limits) — losing everything since
# the save block never ran. With chunked saves, even a SIGKILL leaves
# completed chunks intact; the loader concatenates them at training time.
CHUNK_SIZE = 1000
H_buf, W_buf = ENCODER_INPUT_HW
chunk_frames = np.zeros((CHUNK_SIZE, H_buf, W_buf, 3), dtype=np.uint8)
chunk_states = []
chunk_idx = 0   # position within current chunk
total = 0      # total pairs across all chunks
chunk_num = 0
chunk_paths = []
t0 = time.time()
ep_idx = 0


def flush_chunk():
    """Save the current chunk to disk and reset the in-memory buffer."""
    global chunk_idx, chunk_num, chunk_states
    if chunk_idx == 0:
        return
    path = OUTPUT_PATH.replace(".npz", f".chunk{chunk_num:03d}.npz")
    frames_arr = chunk_frames[:chunk_idx]
    states_arr = np.array(chunk_states, dtype=object)
    np.savez_compressed(path, frames=frames_arr, states=states_arr)
    chunk_paths.append(path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    elapsed = time.time() - t0
    print(f"  [chunk {chunk_num}] saved {chunk_idx} pairs → {size_mb:.0f} MB "
          f"at {OUTPUT_PATH}.chunk{chunk_num:03d}.npz (t={elapsed:.0f}s)")
    chunk_num += 1
    chunk_idx = 0
    chunk_states = []


# Clean up any chunk files from a previous run so we don't accidentally
# concat them into the new collection. The combined output is overwritten
# fresh at the end.
import glob
for p in glob.glob(OUTPUT_PATH.replace(".npz", ".chunk*.npz")):
    os.remove(p)

js(f"window.__hardMode = {'true' if random.random() < HARD_MODE_FRAC else 'false'};")

try:
    env.reset()
    last_play_t = time.time()
    while time.time() - t0 < DURATION_S:
        ag = _agent_state()
        if ag is None or ag.get("mode") != 1:
            if time.time() - last_play_t > 2.0:
                print(f"  [recover] mode={ag.get('mode') if ag else None} "
                      f"for >2s, forcing env.reset()")
                try:
                    env.reset()
                except Exception as e:
                    print(f"  [recover] env.reset() raised {type(e).__name__}: {e} — sleeping 3s")
                    time.sleep(3.0)
                last_play_t = time.time()
            else:
                time.sleep(0.05)
            continue
        last_play_t = time.time()
        raw = _grab_rgb_screencast()
        small = np.asarray(Image.fromarray(raw).resize(ENCODER_INPUT_WH,
                                                        Image.BILINEAR))
        chunk_frames[chunk_idx] = small
        chunk_states.append({
            "playerY":     ag.get("playerY"),
            "worldOffset": ag.get("worldOffset"),
            "mode":        ag.get("mode"),
            "obstacles":   [{"x": o["x"], "gapCenterY": o["gapCenterY"]}
                            for o in (ag.get("obstacles") or [])],
        })
        chunk_idx += 1
        total += 1
        push_state_render_to_viz(viz, viz_frames, ag,
                                  episode=ep_idx, step=total)
        a = _synthetic_expert_action(ag)
        s2, r, done = env.step(a)
        if done:
            ep_idx += 1
            js(f"window.__hardMode = "
               f"{'true' if random.random() < HARD_MODE_FRAC else 'false'};")
            env.reset()
        if chunk_idx == CHUNK_SIZE:
            flush_chunk()
        if total % 200 == 0:
            elapsed = time.time() - t0
            print(f"  collected {total:>6d} pairs in {elapsed:.0f}s "
                  f"(ep={ep_idx})")
finally:
    js("window.__hardMode = false;")
    # Always flush whatever's in the current chunk before exiting.
    flush_chunk()

# Combine all chunks into the final encoder_data.npz file.
print(f"\nconcatenating {len(chunk_paths)} chunks into {OUTPUT_PATH}...")
all_frames = []
all_states = []
for p in chunk_paths:
    d = np.load(p, allow_pickle=True)
    all_frames.append(d["frames"])
    all_states.append(d["states"])
frames_arr = np.concatenate(all_frames, axis=0)
states_arr = np.concatenate(all_states, axis=0)
np.savez_compressed(OUTPUT_PATH, frames=frames_arr, states=states_arr)
size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
print(f"saved {size_mb:.0f} MB. "
      f"frames shape={frames_arr.shape}, states len={len(states_arr)}")
# Optional cleanup: remove the per-chunk files now that combined exists.
for p in chunk_paths:
    os.remove(p)
print(f"cleaned up {len(chunk_paths)} chunk files")
