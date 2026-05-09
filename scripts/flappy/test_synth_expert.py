"""Unit tests for the forward-simulation synthetic expert and its physics
helpers. Pure-Python; no browser required.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "test_synth_expert" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd()]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import (
    _synthetic_expert_action,
    _sim_frame, _sim_agent_step, _leaf_score, _tree_score,
    _GRAVITY, _JUMP_VELOCITY, _MAX_FALL_SPEED, _SCROLL_SPEED,
    _CEILING_Y, _GROUND_Y, _DT_FRAME,
    _Y_GAP_TOP_BASE, _Y_GAP_BOT_BASE,
)
_Y_GAP_TOP = _Y_GAP_TOP_BASE   # tests use upright-Anna margins (vY=0)
_Y_GAP_BOT = _Y_GAP_BOT_BASE

# --- _sim_frame: physics correctness ----------------------------------------
# Free-fall: vY decreases by GRAVITY*dt; pY shifts by vY*dt.
s = (5.0, 0.0, 0.0, ())
s2 = _sim_frame(s, jump=False)
assert s2 is not None
expected_vY = 0.0 + _GRAVITY * _DT_FRAME
expected_pY = 5.0 + expected_vY * _DT_FRAME
assert abs(s2[1] - expected_vY) < 1e-9
assert abs(s2[0] - expected_pY) < 1e-9

# Jump sets vY to JUMP_VELOCITY, then gravity is applied this same frame.
s3 = _sim_frame((5.0, -3.0, 0.0, ()), jump=True)
assert s3 is not None
assert abs(s3[1] - (_JUMP_VELOCITY + _GRAVITY * _DT_FRAME)) < 1e-9

# Terminal velocity clamps the fall.
s4 = _sim_frame((5.0, -_MAX_FALL_SPEED, 0.0, ()), jump=False)
assert s4 is not None
assert s4[1] == -_MAX_FALL_SPEED

# Bounds death — above ceiling.
s5 = _sim_frame((_CEILING_Y - 0.001, _MAX_FALL_SPEED, 0.0, ()), jump=False)
assert s5 is None, "should die when crossing ceiling"

# Bounds death — below ground (passive fall through ground).
s6 = _sim_frame((_GROUND_Y + 0.001, -_MAX_FALL_SPEED, 0.0, ()), jump=False)
assert s6 is None, "should die when crossing ground"

# Pillar collision: Anna in X-overlap with a pillar but well outside the gap.
gap_y = 5.0
obs = ((10.0, gap_y),)
# Anna right at pillar X, at gap center → safe.
assert _sim_frame((gap_y, 0.0, 10.0, obs), jump=False) is not None
# Anna at pillar X, well above the gap → death (top pillar).
assert _sim_frame((gap_y + _Y_GAP_TOP + 0.5, 0.0, 10.0, obs), jump=False) is None
# Anna at pillar X, well below the gap → death (bottom pillar).
assert _sim_frame((gap_y - _Y_GAP_BOT - 0.5, 0.0, 10.0, obs), jump=False) is None

# Pillar far in X has no effect (Anna mid-air, pillar 30 units ahead).
assert _sim_frame((5.0, 0.0, 10.0, ((40.0, 1.0),)), jump=False) is not None

# --- _sim_agent_step: jump fires only on first frame ------------------------
# Free fall over 6 frames, no jump.
s = (5.0, 0.0, 0.0, ())
s_after = _sim_agent_step(s, action=0)
assert s_after is not None
assert s_after[1] < 0.0, "should be falling after 6 frames of no jump"

# Jump action: first frame jumps; subsequent 5 frames do not. Net effect is
# vY ~= JUMP_VELOCITY + 6*GRAVITY*dt (the jump set then 6 gravity ticks).
s_jump = _sim_agent_step((5.0, 0.0, 0.0, ()), action=1)
assert s_jump is not None
expected_vY = _JUMP_VELOCITY + 6 * _GRAVITY * _DT_FRAME
assert abs(s_jump[1] - expected_vY) < 1e-9, f"got vY={s_jump[1]}, expected {expected_vY}"
# A second jump command shouldn't compound: each agent step is one rising edge.

# Death mid-step terminates early (None propagates).
s_dead = _sim_agent_step((_GROUND_Y + 0.01, -_MAX_FALL_SPEED, 0.0, ()), action=0)
assert s_dead is None

# --- _leaf_score: prefers gap proximity, penalizes bound proximity -----------
# Closer to gap center → higher score.
s_near = (5.0, 0.0, 5.0, ((10.0, 5.0),))
s_far  = (1.0, 0.0, 5.0, ((10.0, 5.0),))
assert _leaf_score(s_near) > _leaf_score(s_far)

# Dead state → very negative.
assert _leaf_score(None) < -1e8

# --- _synthetic_expert_action: smoke checks ---------------------------------
# Mode gating: non-GAME modes return 0.
assert _synthetic_expert_action(None) == 0
assert _synthetic_expert_action({"mode": 0, "playerY": 1.0,
                                 "playerVelocityY": 0,
                                 "worldOffset": 0,
                                 "obstacles": []}) == 0
assert _synthetic_expert_action({"mode": 2, "playerY": 1.0,
                                 "playerVelocityY": 0,
                                 "worldOffset": 0,
                                 "obstacles": []}) == 0

# Anna near the ground with downward velocity should jump (any other choice
# leads to bounds death within the search horizon).
state = {"mode": 1, "playerY": _GROUND_Y + 0.3, "playerVelocityY": -3.0,
         "worldOffset": 0.0, "obstacles": []}
assert _synthetic_expert_action(state) == 1

# Anna near the ceiling moving up should NOT jump (jumping forces vY=+5,
# crossing ceiling within the next agent step).
state = {"mode": 1, "playerY": _CEILING_Y - 0.5, "playerVelocityY": 4.0,
         "worldOffset": 0.0, "obstacles": []}
assert _synthetic_expert_action(state) == 0

# --- Integration: expert keeps Anna alive in a closed-loop sim -------------
# Hand-rolled tracking simulation: spawn obstacles like the real game
# (interval 8.0, first at x=12, deterministic gap centers), step physics,
# query the expert each agent step, assert Anna survives N agent steps.
def _gap_seq(seed=0):
    """Deterministic gap centers in [2, 8] (matching the game's 2 + rand*6)."""
    import random
    r = random.Random(seed)
    return [2.0 + r.random() * 6.0 for _ in range(40)]


def _expert_loop_alive_steps(seed=0, n_steps=100, depth=8):
    obstacles = []
    gap_seq = _gap_seq(seed)
    pY, vY, pX = 5.0, _JUMP_VELOCITY, 0.0
    spawn_counter = 0
    for step in range(n_steps):
        # Spawn obstacles that have come within 80 units (matching game's
        # spawn-deep-in-fog logic). Then prune those past worldOffset+1.5
        # so we don't ask the expert about pillars Anna already cleared.
        while True:
            spawn_x = 12.0 + spawn_counter * 8.0
            if spawn_x - pX > 80:
                break
            obstacles.append((spawn_x, gap_seq[spawn_counter]))
            spawn_counter += 1
        active = [(ox, gY) for ox, gY in obstacles if ox > pX - 1.5]
        state = {
            "mode": 1, "playerY": pY, "playerVelocityY": vY,
            "worldOffset": pX, "obstacles": [{"x": ox, "gapCenterY": gY}
                                              for ox, gY in active],
        }
        action = _synthetic_expert_action(state, depth=depth)
        s = _sim_agent_step((pY, vY, pX, tuple(active)), action)
        if s is None:
            return step
        pY, vY, pX, _ = s
    return n_steps


# Run several seeds. The closed-loop sim doesn't perfectly match the
# real game's physics (slight agent-step frame-count and rotation-AABB
# differences), so this is just a regression sanity check, not a fitness
# test — we only assert the median survives at least 50 steps (5 s),
# enough to clear the first obstacle. The real fitness signal lives in
# the live-game smokes (run_record_demos_synth.py).
alive_per_seed = [
    _expert_loop_alive_steps(seed=seed, n_steps=120, depth=8)
    for seed in (0, 1, 2, 7, 42, 100, 200)
]
alive_per_seed.sort()
median_alive = alive_per_seed[len(alive_per_seed) // 2]
assert median_alive >= 50, (
    f"median alive across seeds = {median_alive}/120; per-seed = {alive_per_seed}"
)

print("SYNTH EXPERT POLICY OK")
