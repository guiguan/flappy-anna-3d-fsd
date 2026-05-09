"""Unit test for _synthetic_expert_action — pure-Python policy logic, no
browser required. Run with plain `python` (or `uv run python`); does NOT
need browser-harness.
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

from flappy_dqn import _synthetic_expert_action, _MID_AIR_Y

# 1. None / non-GAME modes → no jump.
assert _synthetic_expert_action(None) == 0
assert _synthetic_expert_action({"mode": 0, "playerY": 1.0, "playerVelocityY": 0,
                                 "worldOffset": 0, "obstacles": []}) == 0
assert _synthetic_expert_action({"mode": 2, "playerY": 1.0, "playerVelocityY": 0,
                                 "worldOffset": 0, "obstacles": []}) == 0

# 2. No obstacles ahead → target is mid-altitude (~7.75).
#    Anna far below mid-air with zero velocity → jump.
assert _synthetic_expert_action({"mode": 1, "playerY": 1.0, "playerVelocityY": 0,
                                 "worldOffset": 0, "obstacles": []}) == 1
#    Anna near ceiling with zero velocity → no jump.
assert _synthetic_expert_action({"mode": 1, "playerY": _MID_AIR_Y + 1.0,
                                 "playerVelocityY": 0,
                                 "worldOffset": 0, "obstacles": []}) == 0

# 3. Obstacle ahead → target is its gapCenterY.
state = {"mode": 1, "playerY": 5.0, "playerVelocityY": 0.0,
         "worldOffset": 10.0,
         "obstacles": [{"x": 15.0, "gapCenterY": 8.0},
                       {"x": 25.0, "gapCenterY": 3.0}]}
#    Anna at 5 < gap at 8 → jump.
assert _synthetic_expert_action(state) == 1

state["playerY"] = 9.0
#    Anna at 9 > gap at 8 → no jump.
assert _synthetic_expert_action(state) == 0

# 4. Lookahead behavior: same playerY, but downward velocity tips into "jump".
state["playerY"] = 8.05
state["playerVelocityY"] = 0.0
#    8.05 > 8.0 → no jump.
assert _synthetic_expert_action(state, lookahead_s=0.08) == 0
state["playerVelocityY"] = -2.0
#    predicted = 8.05 + (-2.0)*0.08 = 7.89 < 8.0 → jump.
assert _synthetic_expert_action(state, lookahead_s=0.08) == 1

# 5. Obstacle just behind Anna (within 0.1 grace) is still considered "ahead".
state = {"mode": 1, "playerY": 1.0, "playerVelocityY": 0.0,
         "worldOffset": 10.0,
         "obstacles": [{"x": 9.95, "gapCenterY": 12.0},   # within grace
                       {"x": 25.0, "gapCenterY": 1.0}]}
#    Closest "ahead" is x=9.95 with gap at 12; Anna at 1 → jump.
assert _synthetic_expert_action(state) == 1

# 6. Picks NEAREST obstacle ahead, not the first in the list.
state = {"mode": 1, "playerY": 5.0, "playerVelocityY": 0.0,
         "worldOffset": 10.0,
         "obstacles": [{"x": 30.0, "gapCenterY": 3.0},    # far, low
                       {"x": 12.0, "gapCenterY": 9.0}]}   # near, high
#    Nearest is x=12 with gap at 9; Anna at 5 → jump (uses the nearer one).
assert _synthetic_expert_action(state) == 1

# 7. Missing optional fields tolerated.
assert _synthetic_expert_action({"mode": 1, "playerY": 1.0}) == 1   # no vel/obs/pX
assert _synthetic_expert_action({"mode": 1, "playerY": 14.0}) == 0

print("SYNTH EXPERT POLICY OK")
