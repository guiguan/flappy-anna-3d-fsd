"""Behavior-cloning baseline: train QNet on /tmp/flappy_demos.npz via
supervised cross-entropy with early stopping, then run a 5-minute greedy
eval to compare against prior BC best (11.56s avg over 29 runs)."""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_bc" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import behavior_clone, evaluate_endless, list_demo_paths, _MODEL_DIR

WEIGHTS = str(_MODEL_DIR / "flappy_qnet_bc.pt")

# Train on every recorded session under data/training/. Each new run of
# run_record_demos.py adds another timestamped .npz; this picks up all of
# them and concatenates into a single training set.
DEMOS = list_demo_paths()
if not DEMOS:
    raise SystemExit(
        "no demo recordings found in data/training/. "
        "Record some with run_record_demos.py first."
    )
print(f"BC: training on {len(DEMOS)} session(s):")
for p in DEMOS:
    print(f"  {p}")

behavior_clone(
    demos_path=DEMOS,
    weights_path=WEIGHTS,
    epochs=200,         # ceiling — early stopping will end it sooner
    batch_size=64,
    lr=1e-3,
    val_frac=0.10,
    patience=15,        # stop if no val improvement for 15 epochs
)

print("\n--- Greedy eval on BC weights (5 min, screencast) ---")
print("    open http://127.0.0.1:8200/ in another tab to watch the agent's POV")
# Use the endless eval for a tight estimate; prior 60s eval was too noisy
# (only ~7-9 sample runs). 5 min gives ~25-30 runs.
# - use_state_wedge=True: read playerY/gapY from the dev build for the viz
# - viz_port=8200: live agent-view HTTP server (4 stacked frames, action,
#   Q-values, episode/step counters)
runs = evaluate_endless(weights_path=WEIGHTS,
                        duration_s=300,
                        report_every_s=30.0,
                        use_screencast=True,
                        use_state_wedge=True,
                        viz_port=8200)
