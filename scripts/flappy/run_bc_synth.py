"""Behavior-cloning baseline trained on the synthetic-expert corpus
(/tmp/flappy_demos_synth.npz), then a 5-minute greedy eval. Mirrors run_bc.py
but reads the synthetic demos and writes to a separate weights file so the
human-demo BC weights aren't clobbered."""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_bc_synth" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import behavior_clone, evaluate_endless

DEMOS   = "/tmp/flappy_demos_synth.npz"
WEIGHTS = "/tmp/flappy_qnet_bc_synth.pt"

behavior_clone(
    demos_path=DEMOS,
    weights_path=WEIGHTS,
    epochs=200,         # ceiling — early stopping will end it sooner
    batch_size=64,
    lr=1e-3,
    val_frac=0.10,
    patience=15,
)

print("\n--- Greedy eval on BC-synth weights (5 min, screencast) ---")
runs = evaluate_endless(weights_path=WEIGHTS,
                        duration_s=300,
                        report_every_s=30.0,
                        use_screencast=True)
