"""60s greedy evaluation rollout."""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_eval" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import evaluate, _MODEL_DIR
runs = evaluate(weights_path=str(_MODEL_DIR / "flappy_qnet.pt"),
                duration_s=60,
                trace_path="/tmp/flappy_eval_trace.txt")
