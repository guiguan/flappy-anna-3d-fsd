"""DAgger fine-tuning on top of an offline-BC checkpoint.

Drives the game with the trained BC network (after a brief warmup
where the synth expert drives), but always queries the expert via
window.__agentState as the LABEL — so BC trains on ITS OWN visited
states, with expert-correct actions. This is the textbook fix for
BC's distribution-shift problem (which capped offline BC at ~10 s
avg life when the expert plays 39 s).

Live overfit/underfit monitoring: every 10th incoming sample is
held out as a val set; every 200 gradient steps the val pool is
re-evaluated and val_loss / val_acc / val_jR / val_jP are printed.
Read the train-vs-val gap to spot capacity issues:
  - train_loss << val_loss → overfit (more reg, fewer params, more aug)
  - both high → underfit (bigger arch, more training)
  - both converging → healthy

Reads the latest synth corpus + the latest BC weights from data/.
Writes the DAgger-fine-tuned weights to data/models/flappy_qnet_dagger.pt
(plus snapshots every 10k transitions).
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_dagger" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import record_demos_synth, _MODEL_DIR

INIT_WEIGHTS = str(_MODEL_DIR / "flappy_qnet_bc_synth.pt")  # offline-BC checkpoint
OUT_WEIGHTS  = str(_MODEL_DIR / "flappy_qnet_dagger.pt")

record_demos_synth(
    target_transitions=50_000,
    expert_depth=8,
    use_screencast=True,
    viz_port=8200,                            # http://127.0.0.1:8200/ shows live training health
    online_bc_weights=OUT_WEIGHTS,
    online_bc_init_weights=INIT_WEIGHTS,
    online_bc_lr=1e-4,                        # smaller than offline BC's 1e-3 — we're refining
    online_bc_batch=64,
    online_bc_buffer=2000,
    online_bc_step_every=1,
    online_bc_val_every_nth=10,
    online_bc_val_eval_every=200,
    online_bc_weight_decay=1e-4,              # phase 2A: regularize fine-tune
    online_bc_augment_strong=True,            # phase 2A: stronger pixel-shift + dropout
    online_bc_dagger=True,
    online_bc_dagger_warmup_steps=2000,       # expert-driven warmup before BC takes over
    online_bc_dagger_mix_decay=20_000,        # β: 1.0 → 0.0 over 20k more steps
)
