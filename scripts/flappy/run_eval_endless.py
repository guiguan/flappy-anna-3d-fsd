"""Endless greedy eval — keeps playing forever (or until duration_s elapses)."""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_eval_endless" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import evaluate_endless, _MODEL_DIR

# Run for up to 5 minutes; stop early on KeyboardInterrupt.
# - weights_path → BC1, our current best policy (avg life 11.56s)
# - use_screencast=True: flicker-free playback in your Chrome tab
# - use_state_wedge=True: read playerY/gapY from the dev build for the viz
# - viz_port=8200: open http://127.0.0.1:8200/ in another tab to watch
#   the network's POV (4 stacked frames + chosen action + Q-values)
evaluate_endless(weights_path=str(_MODEL_DIR / "flappy_qnet_bc.pt"),
                 duration_s=300,
                 report_every_s=20.0,
                 use_screencast=True,
                 use_state_wedge=True,
                 viz_port=8200)
