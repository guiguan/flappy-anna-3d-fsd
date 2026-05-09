"""Smoke test for ReplayBuffer."""
# Use the same portable sys.path bootstrap as test_env.py / test_qnet.py
# (NOT a literal `sys.path.insert(0, "/tmp")`).
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "test_replay" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]   # last resort; can hold stale copies
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import numpy as np
from flappy_dqn import ReplayBuffer

rb = ReplayBuffer(capacity=1000)
assert len(rb) == 0
for i in range(1500):
    s  = np.random.rand(4, 84, 84).astype(np.float32)
    s2 = np.random.rand(4, 84, 84).astype(np.float32)
    rb.push(s, i % 2, float(i % 5) * 0.1, s2, bool(i % 7 == 0))
assert len(rb) == 1000, f"len={len(rb)}"

s_b, a_b, r_b, s2_b, d_b = rb.sample(32)
assert s_b.shape == (32, 4, 84, 84)
assert a_b.shape == (32,)
assert r_b.shape == (32,)
assert s2_b.shape == (32, 4, 84, 84)
assert d_b.shape == (32,)
assert s_b.dtype == np.float32
assert s_b.sum() > 0   # not all zeros
print("REPLAY SMOKE OK")
