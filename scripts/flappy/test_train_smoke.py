"""Smoke test: 5-episode training run that should produce a loss curve."""
# Portable sys.path bootstrap (same as other tests)
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "test_train_smoke" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]   # last resort; can hold stale copies
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import os, time
from flappy_dqn import train

t0 = time.time()
# warmup=50 so the loss path is exercised within 5 short episodes (~100 steps)
rows = train(total_episodes=5,
             log_path="/tmp/flappy_smoke_log.csv",
             weights_path="/tmp/flappy_smoke.pt",
             warmup=50)
print(f"elapsed={time.time()-t0:.1f}s  rows={len(rows)}")
assert len(rows) == 5
assert os.path.exists("/tmp/flappy_smoke.pt")
returns = [r[1] for r in rows]
print(f"returns: {returns}")
print("TRAIN SMOKE OK")
