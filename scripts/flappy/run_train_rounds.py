"""Multi-round continuation: alternate `train` and short `evaluate` between rounds
so we can see whether avg-life keeps climbing or plateaus."""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_train_rounds" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import time
from flappy_dqn import train, evaluate, _MODEL_DIR

ROUNDS = 3
EPS_PER_ROUND = 300
EVAL_DURATION_S = 30  # short check between rounds; full endless eval at the end

WEIGHTS = str(_MODEL_DIR / "flappy_qnet.pt")
results = []

t0_total = time.time()
for r in range(1, ROUNDS + 1):
    print(f"\n========== ROUND {r}/{ROUNDS} ==========")
    t0 = time.time()
    train(total_episodes=EPS_PER_ROUND,
          log_path=f"/tmp/flappy_train_log_round{r}.csv",
          weights_path=WEIGHTS,
          init_weights_path=WEIGHTS,
          eps_start=0.05,
          eps_end=0.02,
          decay_steps=1500,
          warmup=100)
    train_s = time.time() - t0

    print(f"\n--- Round {r} eval ({EVAL_DURATION_S}s greedy) ---")
    runs = evaluate(weights_path=WEIGHTS, duration_s=EVAL_DURATION_S,
                    trace_path=f"/tmp/flappy_eval_round{r}.txt")
    avg_steps = (sum(runs) / len(runs)) if runs else 0
    longest_steps = max(runs) if runs else 0
    avg_s = avg_steps * 0.1
    longest_s = longest_steps * 0.1
    results.append((r, train_s, len(runs), avg_steps, longest_steps))
    print(f"\nROUND {r} SUMMARY: train={train_s:.0f}s  eval_runs={len(runs)}  "
          f"avg_life={avg_s:.2f}s  longest={longest_s:.1f}s")

    # Plateau check: stop if last 2 rounds' avg life are within 5% of each other
    if r >= 2:
        prev_avg = results[-2][3] * 0.1
        cur_avg  = avg_s
        if abs(cur_avg - prev_avg) / max(prev_avg, 0.5) < 0.05:
            print(f"\nPLATEAU detected (round {r-1}: {prev_avg:.2f}s vs round {r}: {cur_avg:.2f}s) — stopping early.")
            break

print(f"\n========== DONE ({time.time()-t0_total:.0f}s total) ==========")
print(f"{'round':>6} {'train_s':>8} {'eval_runs':>10} {'avg_life_s':>11} {'longest_s':>10}")
for r, ts, n, avg, lng in results:
    print(f"{r:>6} {ts:>8.0f} {n:>10} {0.1*avg:>11.2f} {0.1*lng:>10.1f}")
