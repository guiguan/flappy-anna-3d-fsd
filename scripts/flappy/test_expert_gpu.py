"""Verify the GPU-vectorized expert produces the same actions as the
CPU recursive tree search at depth=8 across a sweep of synthetic states.
Pure-Python (uses torch); no browser required.
"""
import sys, pathlib, random
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "test_expert_gpu" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd()]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import torch
from flappy_dqn import (
    _synthetic_expert_action, _synthetic_expert_action_gpu,
    _sim_frame, _sim_frame_v,
    _GRAVITY, _JUMP_VELOCITY, _MAX_FALL_SPEED, _SCROLL_SPEED,
    _CEILING_Y, _GROUND_Y, _DT_FRAME,
)


def _make_state(seed, n_obstacles=4):
    """Random plausible game state."""
    r = random.Random(seed)
    pY = r.uniform(_GROUND_Y + 1.0, _CEILING_Y - 1.0)
    vY = r.uniform(-_MAX_FALL_SPEED, _MAX_FALL_SPEED)
    pX = r.uniform(0.0, 50.0)
    base_x = pX + r.uniform(2.0, 6.0)
    obstacles = [
        {"x": base_x + 8.0 * i, "gapCenterY": r.uniform(2.0, 8.0)}
        for i in range(n_obstacles)
    ]
    return {
        "mode": 1,
        "playerY": pY,
        "playerVelocityY": vY,
        "worldOffset": pX,
        "obstacles": obstacles,
    }


# --- _sim_frame_v vs _sim_frame: same physics? ----------------------------
def _check_frame_equivalence():
    cases = [
        (5.0, 0.0, 10.0, False),
        (5.0, 5.0, 10.0, True),
        (5.0, -5.0, 10.0, False),
        (12.0, 3.0, 10.0, True),
        (1.0, -4.0, 10.0, False),
    ]
    obs_py = ((20.0, 5.0), (28.0, 3.0))
    obs_t  = torch.tensor([list(o) for o in obs_py], dtype=torch.float32)
    for pY, vY, pX, jump in cases:
        cpu_state = (pY, vY, pX, obs_py)
        cpu_after = _sim_frame(cpu_state, jump=jump)
        st_t = torch.tensor([[pY, vY, pX]], dtype=torch.float32)
        gpu_after, alive = _sim_frame_v(st_t, torch.tensor([jump]), obs_t)
        if cpu_after is None:
            assert not bool(alive[0]), f"{pY=} {vY=} {pX=} {jump=}: CPU dead, GPU alive"
        else:
            assert bool(alive[0]), f"{pY=} {vY=} {pX=} {jump=}: CPU alive, GPU dead"
            for i, name in enumerate(("pY", "vY", "pX")):
                cpu_v = cpu_after[i]
                gpu_v = float(gpu_after[0, i].item())
                assert abs(cpu_v - gpu_v) < 1e-5, f"{name}: cpu={cpu_v} gpu={gpu_v}"
    print("frame equivalence OK")


_check_frame_equivalence()

# --- Whole-action equivalence across many states --------------------------
n_match = 0
n_total = 0
for seed in range(50):
    state = _make_state(seed)
    a_cpu = _synthetic_expert_action(state, depth=8, lag_s=0.0)
    a_gpu = _synthetic_expert_action_gpu(state, depth=8, device=torch.device("cpu"))
    if a_cpu == a_gpu:
        n_match += 1
    n_total += 1

print(f"agreement (CPU search vs CPU-tensor search) = {n_match}/{n_total}")
assert n_match >= n_total - 1, "GPU search disagrees on more than 1 of 50 cases"

# Also verify on MPS if available — same answer, different device.
if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    n_match_mps = 0
    for seed in range(50):
        state = _make_state(seed)
        a_cpu = _synthetic_expert_action(state, depth=8, lag_s=0.0)
        a_mps = _synthetic_expert_action_gpu(state, depth=8, device=torch.device("mps"))
        if a_cpu == a_mps:
            n_match_mps += 1
    print(f"agreement (CPU search vs MPS-tensor search) = {n_match_mps}/50")
    assert n_match_mps >= 48, "MPS search disagrees on more than 2 of 50 cases"

print("EXPERT GPU OK")
