"""Unit tests for BC dataset helpers — _runs_from_dones, _subsample_long_runs,
_augment_batch. Pure-Python (with torch for the augmentation test); no
browser required.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "test_bc_helpers" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd()]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import numpy as np
import torch
from flappy_dqn import _runs_from_dones, _subsample_long_runs, _augment_batch

# --- _runs_from_dones --------------------------------------------------------
# Two complete runs.
d = np.array([0, 0, 1, 0, 0, 0, 1], dtype=bool)
assert _runs_from_dones(d) == [(0, 3), (3, 7)]

# Trailing incomplete run after a death.
d = np.array([0, 1, 0, 0, 0], dtype=bool)
assert _runs_from_dones(d) == [(0, 2), (2, 5)]

# All deaths.
d = np.array([1, 1, 1], dtype=bool)
assert _runs_from_dones(d) == [(0, 1), (1, 2), (2, 3)]

# No deaths (one big incomplete run).
d = np.array([0, 0, 0], dtype=bool)
assert _runs_from_dones(d) == [(0, 3)]

# Empty.
assert _runs_from_dones(np.array([], dtype=bool)) == []

# --- _subsample_long_runs ----------------------------------------------------
# All runs short → no change.
d = np.array([0, 0, 1, 0, 1], dtype=bool)
keep = _subsample_long_runs(d, max_per_run=10)
assert list(keep) == [0, 1, 2, 3, 4]

# A long run gets capped; short run untouched; death frame retained.
# Run 1 = 100 steps ending in death at idx 99. Run 2 = 5 steps ending at 104.
d = np.zeros(105, dtype=bool); d[99] = True; d[104] = True
keep = _subsample_long_runs(d, max_per_run=10)
# Run 1 (indices 0..99, death at 99) → ~10 evenly-spaced incl. death frame.
# Run 2 (indices 100..104, death at 104) → all 5 indices kept (≤10).
assert len(keep) <= 10 + 5, f"too many kept: {len(keep)}"
assert 99 in keep, "death frame of long run must be retained"
assert 104 in keep, "death frame of short run must be retained"
assert all(100 <= i <= 104 for i in keep[-5:]), "short run kept entirely"

# Cap exactly at run length → no subsampling.
d = np.zeros(50, dtype=bool); d[49] = True
keep = _subsample_long_runs(d, max_per_run=50)
assert list(keep) == list(range(50))

# max_per_run=None disables subsampling.
d = np.zeros(1000, dtype=bool); d[999] = True
keep = _subsample_long_runs(d, max_per_run=None)
assert len(keep) == 1000

# Death frame always retained even when run is much longer than cap.
d = np.zeros(3000, dtype=bool); d[2999] = True
keep = _subsample_long_runs(d, max_per_run=100)
assert 2999 in keep, "death frame must survive aggressive subsampling"
assert len(keep) <= 100, f"unexpectedly kept {len(keep)} from a 3000-step run capped at 100"

# --- _augment_batch ----------------------------------------------------------
torch.manual_seed(0)
x = torch.full((4, 4, 84, 84), 0.5)   # mid-gray batch
y = _augment_batch(x)
# Output shape preserved.
assert y.shape == x.shape
# Output stays in [0, 1].
assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
# Brightness jitter changed values away from exact 0.5 for at least most samples.
assert not torch.allclose(y, x), "augment_batch did nothing"

# Augmentation with brightness/shift disabled is identity.
y0 = _augment_batch(x, brightness_max=0.0, shift_w_max=0, shift_h_max=0)
assert torch.allclose(y0, x), "zero-strength augment should be identity"

# Spatial shift zeros out the wrapped region (no torch.roll wraparound).
torch.manual_seed(42)
x2 = torch.ones(2, 4, 84, 84)
# Force a deterministic shift by patching torch.randint via repeated trials —
# easier: just check that with shift_max>0 over a few seeds we sometimes get
# zeros at an edge (wraparound was zero-padded).
saw_edge_zero = False
for s in range(20):
    torch.manual_seed(s)
    z = _augment_batch(x2, brightness_max=0.0, shift_w_max=3, shift_h_max=2)
    edges = torch.cat([z[..., :3].flatten(), z[..., -3:].flatten(),
                       z[..., :2, :].flatten(), z[..., -2:, :].flatten()])
    if (edges == 0.0).any():
        saw_edge_zero = True
        break
assert saw_edge_zero, "spatial shift should sometimes zero an edge strip"

print("BC HELPERS OK")
