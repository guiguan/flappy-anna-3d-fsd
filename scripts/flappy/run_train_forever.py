"""Open-ended training loop. Chains rounds of (train + greedy eval) until:
  * the avg-life curve plateaus across two consecutive rounds (<5% change), OR
  * the user kills the process (Ctrl-C, or task-stop).

Safe to interrupt — weights and replay buffer are flushed at the end of every
round, and only weights from the round just finished are ever saved.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_train_forever" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import time
from flappy_dqn import train, evaluate, _MODEL_DIR, _DEMO_DIR

WEIGHTS = str(_MODEL_DIR / "flappy_qnet.pt")
REPLAY  = str(_DEMO_DIR / "flappy_replay.npz")
EPS_PER_ROUND = 250
EVAL_DURATION_S = 60          # longer eval => lower-variance plateau check
PLATEAU_REL_TOL = 0.05        # stop if (cur - prev) / prev < this two times
PLATEAU_REQUIRE_HITS = 2

t0_total = time.time()
prev_avg = None
plateau_hits = 0
round_num = 0
results = []

print(f"=== run_train_forever started ===  weights={WEIGHTS}  replay={REPLAY}")
try:
    while True:
        round_num += 1
        print(f"\n========== ROUND {round_num} (forever mode) ==========")
        t0 = time.time()
        train(total_episodes=EPS_PER_ROUND,
              log_path=f"/tmp/flappy_forever_round{round_num}.csv",
              weights_path=WEIGHTS,
              init_weights_path=WEIGHTS,
              replay_path=REPLAY,
              eps_start=0.05,
              eps_end=0.02,
              decay_steps=1500,
              warmup=100,
              shaping=True,
              use_screencast=True)
        train_s = time.time() - t0

        print(f"\n--- ROUND {round_num} eval ({EVAL_DURATION_S}s greedy) ---")
        runs = evaluate(weights_path=WEIGHTS, duration_s=EVAL_DURATION_S,
                        trace_path=f"/tmp/flappy_forever_eval_round{round_num}.txt",
                        use_screencast=True)
        avg_steps = (sum(runs) / len(runs)) if runs else 0
        longest_steps = max(runs) if runs else 0
        avg_s = avg_steps * 0.1
        results.append((round_num, train_s, len(runs), avg_steps, longest_steps))
        print(f"\nROUND {round_num} SUMMARY: "
              f"train={train_s:.0f}s  eval_runs={len(runs)}  "
              f"avg_life={avg_s:.2f}s  longest={0.1*longest_steps:.1f}s")

        # Plateau check
        if prev_avg is not None:
            rel = abs(avg_s - prev_avg) / max(prev_avg, 0.5)
            if rel < PLATEAU_REL_TOL:
                plateau_hits += 1
                print(f"  plateau hint #{plateau_hits} (rel={rel:.2%})")
                if plateau_hits >= PLATEAU_REQUIRE_HITS:
                    print(f"\nPLATEAU: avg_life moved <{PLATEAU_REL_TOL:.0%} "
                          f"for {plateau_hits} consecutive rounds — stopping.")
                    break
            else:
                plateau_hits = 0
        prev_avg = avg_s
finally:
    print(f"\n========== STOPPED after {round_num} rounds, {time.time()-t0_total:.0f}s total ==========")
    print(f"{'round':>6} {'train_s':>8} {'eval_runs':>10} {'avg_life_s':>11} {'longest_s':>10}")
    for r, ts, n, avg, lng in results:
        print(f"{r:>6} {ts:>8.0f} {n:>10} {0.1*avg:>11.2f} {0.1*lng:>10.1f}")
