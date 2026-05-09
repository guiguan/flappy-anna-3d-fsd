"""Smoke test for FlappyEnv. Run via `browser-harness -c "$(cat /tmp/test_env.py)"`."""
import sys, pathlib
# When exec'd via `browser-harness -c "$(cat ...)"`, `__file__` in globals
# points at run.py rather than this test, so a plain `Path(__file__).parent`
# would be wrong. Walk a list of plausible locations and import from the
# first one that contains flappy_dqn.py.
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "test_env" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]   # last resort; can hold stale copies
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break
from flappy_dqn import FlappyEnv

env = FlappyEnv()
s = env.reset()
print(f"initial state shape={s.shape}  dtype={s.dtype}  range=[{s.min():.2f},{s.max():.2f}]")
assert s.shape == (4, 84, 84), f"bad shape {s.shape}"
assert s.dtype.name == "float32"
assert 0.0 <= float(s.min()) and float(s.max()) <= 1.0

import random
done = False
steps = 0
while not done and steps < 200:
    s, r, done = env.step(random.choice([0, 1]))
    assert s.shape == (4, 84, 84)
    assert isinstance(r, float)
    assert isinstance(done, bool)
    steps += 1
print(f"random-policy episode lasted {steps} steps, terminal_reward={r}")
assert done, "episode should terminate within 200 random steps"
assert r < 0, "terminal reward should be negative on death"
print("ENV SMOKE OK")
