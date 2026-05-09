"""End-to-end random-policy rollout to fill replay and run one batch through QNet."""
# Portable sys.path bootstrap (same as other tests)
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "test_integration" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]   # last resort; can hold stale copies
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import random, time
import numpy as np
import torch
from flappy_dqn import FlappyEnv, QNet, ReplayBuffer

env = FlappyEnv()
rb  = ReplayBuffer(capacity=2000)
net = QNet()

t0 = time.time()
total_steps = 0
n_episodes = 0
while total_steps < 80:
    s = env.reset()
    done = False
    while not done:
        a = random.choice([0, 1])
        s2, r, done = env.step(a)
        rb.push(s, a, r, s2, done)
        s = s2
        total_steps += 1
        if total_steps >= 80:
            break
    n_episodes += 1
print(f"steps={total_steps}  episodes={n_episodes}  buffer={len(rb)}  elapsed={time.time()-t0:.1f}s")
assert len(rb) == total_steps

# Run one batch through the network
s_b, a_b, r_b, s2_b, d_b = rb.sample(32)
q = net(torch.from_numpy(s_b))
assert q.shape == (32, 2)
print("INTEGRATION SMOKE OK")
