"""Safeguarded chained training.

Compared to run_train_forever.py:
  * Cold-starts (deletes existing weights/replay/optimizer files at launch).
  * Per-round weight snapshot at data/models/flappy_qnet_round{N}.pt
  * Best-so-far tracking: weights from the round with highest avg-life are
    copied to data/models/flappy_qnet_best.pt; on regression-stop the best
    file is promoted back to data/models/flappy_qnet.pt.
  * Persistent Adam optimizer state across rounds (no momentum reset).
  * Larger replay buffer (20 k transitions ~= 4.5 GB peak RAM, 1.1 GB on disk).
  * Regression guard: stops if avg-life is <80% of the best-so-far for two
    consecutive rounds.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_train_safe" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import os, shutil, time
from flappy_dqn import train, evaluate, list_demo_paths, _MODEL_DIR, _DEMO_DIR

WEIGHTS       = str(_MODEL_DIR / "flappy_qnet.pt")
WEIGHTS_BEST  = str(_MODEL_DIR / "flappy_qnet_best.pt")
REPLAY        = str(_DEMO_DIR / "flappy_replay.npz")
OPT_STATE     = str(_MODEL_DIR / "flappy_opt.pt")
# Human demos (most recent recording session). None = skip demo seeding.
_demo_paths   = list_demo_paths()
DEMOS         = _demo_paths[-1] if _demo_paths else None

EPS_PER_ROUND          = 250
EVAL_DURATION_S        = 60
REPLAY_CAPACITY        = 20_000
REGRESSION_THRESHOLD   = 0.80     # avg < 80% of best counts as regression
REGRESSION_HITS_NEEDED = 2
PLATEAU_THRESHOLD      = 0.05     # rel change <5% counts as plateau
PLATEAU_HITS_NEEDED    = 2

# === Cold start: clear all checkpoints ===
for p in [WEIGHTS, WEIGHTS_BEST, REPLAY, OPT_STATE]:
    if os.path.exists(p):
        os.remove(p); print(f"removed {p}")
# Also clear any stale per-round snapshots
for p in _MODEL_DIR.glob("flappy_qnet_round*.pt"):
    p.unlink(); print(f"removed {p}")

best_avg_s = 0.0
best_round = -1
prev_avg_s = None
regression_hits = 0
plateau_hits = 0
round_num = 0
results = []

t0_total = time.time()
print(f"=== run_train_safe started ===")
print(f"  weights={WEIGHTS}  replay={REPLAY}  opt={OPT_STATE}")
print(f"  replay_capacity={REPLAY_CAPACITY}  eps_per_round={EPS_PER_ROUND}")
print(f"  cold-start: yes")
try:
    while True:
        round_num += 1
        print(f"\n========== ROUND {round_num} ==========")
        t0 = time.time()
        # Phase 1 (round 1 only): no warm-start, demos loaded into the buffer.
        # Subsequent rounds inherit weights+buffer from the previous round.
        init_path  = WEIGHTS if round_num > 1 else None
        # Demos are loaded only on round 1; after that they're already in the
        # persisted replay buffer (subject to deque eviction over time).
        demos_arg  = DEMOS if round_num == 1 else None
        train(total_episodes=EPS_PER_ROUND,
              log_path=f"/tmp/flappy_safe_round{round_num}.csv",
              weights_path=WEIGHTS,
              init_weights_path=init_path,
              replay_path=REPLAY,
              replay_capacity=REPLAY_CAPACITY,
              optimizer_path=OPT_STATE,
              demos_path=demos_arg,
              eps_start=0.05 if round_num > 1 else 1.0,
              eps_end=0.05,
              decay_steps=3000,  # only used in round 1; eps==eps_end after
              warmup=100,        # smaller — the buffer starts non-empty thanks to demos
              shaping=True,
              use_screencast=True,
              lr=1e-4)
        train_s = time.time() - t0

        # Snapshot per-round weights so we can roll back to any round.
        snapshot = str(_MODEL_DIR / f"flappy_qnet_round{round_num}.pt")
        shutil.copy(WEIGHTS, snapshot)
        print(f"snapshotted weights to {snapshot}")

        print(f"\n--- ROUND {round_num} eval ({EVAL_DURATION_S}s greedy) ---")
        runs = evaluate(weights_path=WEIGHTS, duration_s=EVAL_DURATION_S,
                        trace_path=f"/tmp/flappy_safe_eval_round{round_num}.txt",
                        use_screencast=True)
        avg_steps     = (sum(runs) / len(runs)) if runs else 0
        longest_steps = max(runs) if runs else 0
        avg_s         = avg_steps * 0.1
        longest_s     = longest_steps * 0.1
        results.append((round_num, train_s, len(runs), avg_steps, longest_steps))
        print(f"\nROUND {round_num} SUMMARY: train={train_s:.0f}s  "
              f"eval_runs={len(runs)}  avg_life={avg_s:.2f}s  longest={longest_s:.1f}s  "
              f"best_so_far={best_avg_s:.2f}s")

        # Best-so-far tracking
        if avg_s > best_avg_s:
            best_avg_s  = avg_s
            best_round  = round_num
            shutil.copy(WEIGHTS, WEIGHTS_BEST)
            print(f"  NEW BEST: {avg_s:.2f}s (round {round_num}) — saved to {WEIGHTS_BEST}")

        # Regression guard
        if best_avg_s > 0 and avg_s < best_avg_s * REGRESSION_THRESHOLD:
            regression_hits += 1
            print(f"  regression hit #{regression_hits} (cur {avg_s:.2f}s < "
                  f"{REGRESSION_THRESHOLD*100:.0f}% of best {best_avg_s:.2f}s)")
            if regression_hits >= REGRESSION_HITS_NEEDED:
                print(f"\nREGRESSION: stopping. Restoring best weights "
                      f"(round {best_round}, {best_avg_s:.2f}s).")
                shutil.copy(WEIGHTS_BEST, WEIGHTS)
                break
        else:
            regression_hits = 0

        # Plateau check (only meaningful once we've made some progress)
        if prev_avg_s is not None and best_avg_s >= 5.0:
            rel = abs(avg_s - prev_avg_s) / max(prev_avg_s, 0.5)
            if rel < PLATEAU_THRESHOLD:
                plateau_hits += 1
                print(f"  plateau hit #{plateau_hits} (rel_change={rel:.1%})")
                if plateau_hits >= PLATEAU_HITS_NEEDED:
                    print(f"\nPLATEAU: stopping. Best round {best_round} = {best_avg_s:.2f}s.")
                    shutil.copy(WEIGHTS_BEST, WEIGHTS)
                    break
            else:
                plateau_hits = 0
        prev_avg_s = avg_s
finally:
    print(f"\n========== STOPPED after {round_num} rounds, "
          f"{time.time()-t0_total:.0f}s total ==========")
    print(f"BEST: round {best_round} = {best_avg_s:.2f}s (in {WEIGHTS_BEST})")
    print(f"{'round':>6} {'train_s':>8} {'eval_runs':>10} {'avg_life_s':>11} {'longest_s':>10}")
    for r, ts, n, avg, lng in results:
        print(f"{r:>6} {ts:>8.0f} {n:>10} {0.1*avg:>11.2f} {0.1*lng:>10.1f}")
