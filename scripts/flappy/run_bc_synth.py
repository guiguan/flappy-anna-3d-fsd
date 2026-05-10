"""Behavior-cloning baseline trained on the synthetic-expert corpus, then
a 5-minute greedy eval. Mirrors run_bc.py but reads the synth demos
(latest data/training/flappy_demos_synth_*.npz) and writes to a separate
weights file so the human-demo BC weights aren't clobbered."""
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

from flappy_dqn import behavior_clone, evaluate_endless, _DEMO_DIR, _MODEL_DIR

# Pick the latest synth recording. Filenames embed YYYYMMDD_HHMMSS so
# sorted-last is chronologically newest.
synth_demos = sorted(_DEMO_DIR.glob("flappy_demos_synth_*.npz"))
if not synth_demos:
    raise SystemExit(
        f"no synth recordings found in {_DEMO_DIR}. "
        "Record one with run_record_demos_synth.py first."
    )
DEMOS   = str(synth_demos[-1])
WEIGHTS = str(_MODEL_DIR / "flappy_qnet_bc_synth.pt")
print(f"BC-synth: training on {DEMOS}")
print(f"          weights -> {WEIGHTS}")

behavior_clone(
    demos_path=DEMOS,
    weights_path=WEIGHTS,
    epochs=200,         # ceiling — early stopping will end it sooner
    batch_size=64,
    lr=1e-3,
    val_frac=0.10,
    patience=15,
    weight_decay=1e-4,    # phase 2A: regularize against the 1.69M-param overfit
    augment_strong=True,  # phase 2A: wider shifts + 3% pixel dropout
)

print("\n--- Greedy eval on BC-synth weights (5 min, screencast) ---")
print("    open http://127.0.0.1:8200/ in another tab to watch the agent's POV")
runs = evaluate_endless(weights_path=WEIGHTS,
                        duration_s=300,
                        report_every_s=30.0,
                        use_screencast=True,
                        use_state_wedge=True,
                        viz_port=8200)
