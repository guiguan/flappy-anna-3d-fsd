"""BC training with auxiliary regression head.

Trains a QNetAux: same conv stack as the regular QNet, plus a small
extra head that regresses physical state (`playerY`, `playerVelocityY`,
`gap_dx`, `gap_y` — all normalised to [-1, 1]) from the same conv
features. Loss = CE(action) + aux_weight * MSE(state).

Why: the convnet is forced to learn velocity / altitude / gap-position
features, even though only action is needed at deploy. Often gives
10-30% lift on imitation tasks that depend on physical reasoning.

Reads the latest synth corpus (must contain an 'aux' npz key — re-record
with the updated record_demos_synth if older), writes weights to
data/models/flappy_qnet_bc_synth_aux.pt. The aux head is dead weight at
inference (forward() inherited from QNet skips it), so the deployed
.pt file evaluates with the regular evaluate_endless() path.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_bc_synth_aux" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import behavior_clone, evaluate_endless, _DEMO_DIR, _MODEL_DIR

synth_demos = sorted(_DEMO_DIR.glob("flappy_demos_synth_*.npz"))
if not synth_demos:
    raise SystemExit(f"no synth recordings found in {_DEMO_DIR}")
DEMOS   = str(synth_demos[-1])
WEIGHTS = str(_MODEL_DIR / "flappy_qnet_bc_synth_aux.pt")
print(f"BC-synth-AUX: training on {DEMOS}")
print(f"              weights -> {WEIGHTS}")

behavior_clone(
    demos_path=DEMOS,
    weights_path=WEIGHTS,
    epochs=200,
    batch_size=64,
    lr=1e-3,
    val_frac=0.10,
    patience=15,
    weight_decay=1e-4,
    augment_strong=True,
    aux_weight=1.0,            # match CE-loss magnitude (CE ~0.5, MSE on
                               # 4-dim normalised targets ~0.1-0.5 too)
    aux_hidden=64,
)

print("\n--- Greedy eval on BC-synth-AUX weights (5 min, screencast) ---")
print("    open http://127.0.0.1:8200/ in another tab to watch the agent's POV")
runs = evaluate_endless(weights_path=WEIGHTS,
                        duration_s=300,
                        report_every_s=30.0,
                        use_screencast=True,
                        use_state_wedge=True,
                        viz_port=8200)
