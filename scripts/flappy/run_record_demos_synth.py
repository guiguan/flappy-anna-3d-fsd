"""Record synthetic-expert gameplay as DQfD-style demonstrations.

Drives the game with a forward-simulation policy that mirrors the game's
physics (constants from constants.ts) and runs depth-limited tree search
over future actions to pick the safest jump/no-jump at each step. Records
pixel transitions in the same .npz format as run_record_demos.py so
behavior_clone() can load them straight into the replay buffer.

Requires the dev build with the agent wedge loaded so __agentState is
populated. Connects through browser-harness like the other runners.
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

record_demos_synth(target_transitions=50_000,
                   output="/tmp/flappy_demos_synth.npz",
                   expert_depth=8,
                   use_screencast=True)
