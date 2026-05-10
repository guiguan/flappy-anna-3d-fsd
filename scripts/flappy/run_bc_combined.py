"""Combined-corpus BC: train on every human demo session plus the latest
synth recording, then a 5-min greedy eval.

Tests whether mixing human demonstrations (diverse styles, altitude
excursions, recovery moves) with the synthetic-expert's precise gap
threading produces a better BC policy than either source alone. The
function `behavior_clone` already accepts a list of demos paths and
class-balanced subsamples internally, so the wire-up is just a glob.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_bc_combined" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import (behavior_clone, evaluate_endless,
                        list_demo_paths, _DEMO_DIR, _MODEL_DIR)

# All human recordings (filtered to exclude synth files).
HUMAN_DEMOS = list_demo_paths()

# Latest synth corpus only — older v4 / experimental corpora are skipped to
# avoid mixing label quality across expert versions. Filenames embed
# YYYYMMDD_HHMMSS so sorted-last is chronologically newest.
synth_paths = sorted(_DEMO_DIR.glob("flappy_demos_synth_*.npz"))
SYNTH_DEMOS = [str(synth_paths[-1])] if synth_paths else []

DEMOS = HUMAN_DEMOS + SYNTH_DEMOS
if not DEMOS:
    raise SystemExit(
        f"no recordings found in {_DEMO_DIR}. "
        "Record human demos with run_record_demos.py and/or a synth corpus "
        "with run_record_demos_synth.py first."
    )

WEIGHTS = str(_MODEL_DIR / "flappy_qnet_bc_combined.pt")

print(f"BC combined: {len(HUMAN_DEMOS)} human session(s) + "
      f"{len(SYNTH_DEMOS)} synth corpus")
for p in DEMOS:
    print(f"  {p}")
print(f"  weights -> {WEIGHTS}")

behavior_clone(
    demos_path=DEMOS,
    weights_path=WEIGHTS,
    epochs=200,         # ceiling — early stopping will end it sooner
    batch_size=64,
    lr=1e-3,
    val_frac=0.10,
    patience=15,
)

print("\n--- Greedy eval on BC-combined weights (5 min, screencast) ---")
print("    open http://127.0.0.1:8200/ in another tab to watch the agent's POV")
runs = evaluate_endless(weights_path=WEIGHTS,
                        duration_s=300,
                        report_every_s=30.0,
                        use_screencast=True,
                        use_state_wedge=True,
                        viz_port=8200)
