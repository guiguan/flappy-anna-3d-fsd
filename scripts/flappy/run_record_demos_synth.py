"""Record synthetic-expert gameplay as DQfD-style demonstrations.

Drives the game with a forward-simulation policy that mirrors the game's
physics (constants from constants.ts) and runs depth-limited tree search
over future actions to pick the safest jump/no-jump at each step. Records
pixel transitions in the same .npz format as run_record_demos.py so
behavior_clone() can load them straight into the replay buffer.

Output defaults to <repo>/data/training/flappy_demos_synth_<TS>.npz
(auto-suffixed per session). Requires the dev build with the agent wedge
loaded so __agentState is populated.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_record_demos_synth" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import record_demos_synth

# output=None → data/training/flappy_demos_synth_<YYYYMMDD>_<HHMMSS>.npz
record_demos_synth(target_transitions=50_000,
                   expert_depth=8,
                   use_screencast=True)
