"""Continue training from data/models/flappy_qnet.pt for another N episodes
with a steeper epsilon decay so the agent reaches near-greedy by the end.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_train_continue" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import time
from flappy_dqn import train, _MODEL_DIR

WEIGHTS = str(_MODEL_DIR / "flappy_qnet.pt")
t0 = time.time()
# 300 more episodes. With ~22 steps/ep that's ~6600 fresh steps. Decay over 4000
# steps so eps falls from 0.55 → 0.05 by ~episode 180, leaving the back half of
# training in near-greedy mode where the network's policy is exercised.
train(total_episodes=300,
      log_path="/tmp/flappy_train_log_continue.csv",
      weights_path=WEIGHTS,
      init_weights_path=WEIGHTS,
      eps_start=0.55,        # match where the previous run left off
      eps_end=0.05,
      decay_steps=4000,
      warmup=200)            # buffer started empty after restart; small warmup OK
print(f"total elapsed: {time.time()-t0:.0f}s")
