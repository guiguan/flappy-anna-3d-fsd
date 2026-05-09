"""Record human gameplay as DQfD-style demonstrations.

Saves transitions to /tmp/flappy_demos.npz in the same format as
ReplayBuffer.save, so train(demos_path=...) can preload them straight into
the replay buffer.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_record_demos" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

from flappy_dqn import record_demos

# output=None → /tmp/flappy_demos_<YYYYMMDD>_<HHMMSS>.npz (per-session file
# so back-to-back runs don't overwrite each other).
record_demos(duration_s=300,                       # 5 minutes
             every_nth_frame=6)                    # ~10 Hz capture
