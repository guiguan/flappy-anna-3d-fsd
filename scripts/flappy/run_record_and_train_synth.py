"""Generate synthetic-expert demos AND train BC online in the same loop.

Drives the game with the forward-simulation expert (constants from
constants.ts), records pixel transitions to a .npz under data/training/,
AND trains a QNet in parallel via class-balanced mini-batches drawn from
a small ring buffer of recent (s, a) pairs. Snapshots every 10k
transitions to data/models/<weights>.10k.pt etc.

The offline BC pipeline (run_bc_synth.py) is the recommended path for the
clean comparison against the human-BC baseline (same algorithm as the
prior 11.6 s baseline). This online variant trades training control
for fused recording-and-training, useful for prototyping continual-
learning workflows or checkpointing intermediate policies.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_record_and_train_synth" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import record_demos_synth, _MODEL_DIR

record_demos_synth(
    target_transitions=50_000,
    expert_depth=8,
    online_bc_weights=str(_MODEL_DIR / "flappy_qnet_bc_online.pt"),
    online_bc_lr=1e-3,
    online_bc_batch=64,
    online_bc_buffer=2000,
    online_bc_step_every=1,
    use_screencast=True,
)
