"""Smoke test for QNet. Run via `browser-harness -c "$(cat .../test_qnet.py)"`."""
import sys, pathlib
# When exec'd via `browser-harness -c "$(cat ...)"`, `__file__` in globals
# points at run.py rather than this test, so a plain `Path(__file__).parent`
# would be wrong. Walk a list of plausible locations and import from the
# first one that contains flappy_dqn.py.
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "test_qnet" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]   # last resort; can hold stale copies
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break
import torch
from flappy_dqn import QNet

net = QNet()
n_params = sum(p.numel() for p in net.parameters())
print(f"params={n_params}")
# Standard Atari-DQN architecture: 32→64→64 conv + 512 fc → ~1.68M params.
assert 1_500_000 < n_params < 1_800_000, f"unexpected param count {n_params}"

# Forward
x = torch.randn(7, 4, 84, 84)
q = net(x)
assert q.shape == (7, 2), f"bad output shape {q.shape}"

# Backward
loss = q.pow(2).mean()
loss.backward()
g = sum(p.grad.abs().sum().item() for p in net.parameters() if p.grad is not None)
assert g > 0, "no gradient flowed"
print("QNET SMOKE OK")
