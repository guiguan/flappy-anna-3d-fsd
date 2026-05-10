"""Full 100-episode training run."""
# Portable sys.path bootstrap (same as test files)
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_train" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import time
from flappy_dqn import train, _MODEL_DIR

t0 = time.time()
train(total_episodes=100,
      log_path="/tmp/flappy_train_log.csv",
      weights_path=str(_MODEL_DIR / "flappy_qnet.pt"))
print(f"total elapsed: {time.time()-t0:.0f}s")
