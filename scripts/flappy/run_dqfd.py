"""DQfD-style RL fine-tune from synth-BC weights.

Starts from data/models/flappy_qnet_bc_synth.pt (BC trained on the
synthetic-expert corpus, ~10.5 s avg life as of latest eval) and runs
RL fine-tuning with:
  * Synth corpus PINNED in the replay buffer — appears in 25% of every
    gradient batch and is NEVER evicted, so the BC behavior is
    constantly reinforced no matter how much self-play accumulates.
  * Low ε (0.10 -> 0.02 over 1500 steps) — we're already near a good
    policy, just want corrective experience for off-distribution states.
  * Low lr (1e-5) — small, stable updates so the BC policy isn't
    immediately overwritten.
  * Per-round snapshots, best-tracking, regression-stop (same
    safeguards as run_train_safe.py).

Targets the BC-vs-expert distribution-shift gap: the synth expert
plays ~39 s avg, BC imitates it at ~10 s. RL fine-tuning lets the
agent visit non-expert states under reward signal, exactly the
correction BC can't do via pure imitation.
"""
import sys, pathlib
_here = pathlib.Path(globals().get("__file__", "<exec>"))
_candidates = [_here.parent] if _here.stem == "run_dqfd" else []
_candidates += [pathlib.Path.cwd() / "scripts" / "flappy",
                pathlib.Path.cwd(),
                pathlib.Path("/tmp")]
for _d in _candidates:
    if (_d / "flappy_dqn.py").exists():
        sys.path.insert(0, str(_d))
        break

import os, shutil, time
from flappy_dqn import (train, evaluate, _MODEL_DIR, _DEMO_DIR)

WEIGHTS       = str(_MODEL_DIR / "flappy_qnet_dqfd.pt")
WEIGHTS_BEST  = str(_MODEL_DIR / "flappy_qnet_dqfd_best.pt")
WEIGHTS_INIT  = str(_MODEL_DIR / "flappy_qnet_bc_synth.pt")   # synth-BC baseline
REPLAY        = str(_DEMO_DIR / "flappy_replay_dqfd.npz")
OPT_STATE     = str(_MODEL_DIR / "flappy_opt_dqfd.pt")
# Pin the LATEST synth corpus (parallel-recording produces the largest
# / most diverse one). list_demo_paths() filters out synth, so glob
# directly here.
_synth_paths  = sorted(_DEMO_DIR.glob("flappy_demos_synth_*.npz"))
DEMOS         = str(_synth_paths[-1]) if _synth_paths else None

EPS_PER_ROUND          = 200
EVAL_DURATION_S        = 60
REPLAY_CAPACITY        = 20_000
REGRESSION_THRESHOLD   = 0.80
REGRESSION_HITS_NEEDED = 2

# Cold-start the DQfD-specific files so a fresh run starts from BC.
for p in [WEIGHTS, WEIGHTS_BEST, REPLAY, OPT_STATE]:
    if os.path.exists(p):
        os.remove(p); print(f"removed {p}")
for p in _MODEL_DIR.glob("flappy_qnet_dqfd_round*.pt"):
    p.unlink(); print(f"removed {p}")

assert os.path.exists(WEIGHTS_INIT), \
    f"BC init weights not found at {WEIGHTS_INIT} — run run_bc_synth.py first"
assert DEMOS is not None and os.path.exists(DEMOS), \
    f"synth corpus not found in {_DEMO_DIR} — run "
    "run_record_demos_synth_parallel.py first"

best_avg_s = 0.0
best_round = -1
prev_avg_s = None
regression_hits = 0
round_num = 0
results = []

t0_total = time.time()
print("=== run_dqfd started ===")
print(f"  init weights: {WEIGHTS_INIT}")
print(f"  pinned demos: {DEMOS}")
try:
    while True:
        round_num += 1
        print(f"\n========== DQfD ROUND {round_num} ==========")
        t0 = time.time()
        # Round 1: init from BC. Subsequent rounds: continue from previous round.
        init_path = WEIGHTS_INIT if round_num == 1 else WEIGHTS
        train(total_episodes=EPS_PER_ROUND,
              log_path=f"/tmp/flappy_dqfd_round{round_num}.csv",
              weights_path=WEIGHTS,
              init_weights_path=init_path,
              replay_path=REPLAY,
              replay_capacity=REPLAY_CAPACITY,
              optimizer_path=OPT_STATE,
              pinned_demos_path=DEMOS,    # pinned, never evicted
              eps_start=0.10,             # tiny exploration
              eps_end=0.02,
              decay_steps=1500,
              warmup=0,                   # pinned demos already populate batches
              shaping=True,
              use_screencast=True,
              use_state_wedge=True,       # source-driven exact reward shaping
              viz_port=8200,              # http://127.0.0.1:8200 — agent POV
              lr=1e-5)                    # very small steps to refine BC
        train_s = time.time() - t0

        snap = str(_MODEL_DIR / f"flappy_qnet_dqfd_round{round_num}.pt")
        shutil.copy(WEIGHTS, snap)
        print(f"snapshotted weights to {snap}")

        print(f"\n--- DQfD ROUND {round_num} eval ({EVAL_DURATION_S}s greedy) ---")
        runs = evaluate(weights_path=WEIGHTS, duration_s=EVAL_DURATION_S,
                        trace_path=f"/tmp/flappy_dqfd_eval_round{round_num}.txt",
                        use_screencast=True,
                        use_state_wedge=True,
                        viz_port=8200)
        avg_steps     = (sum(runs) / len(runs)) if runs else 0
        longest_steps = max(runs) if runs else 0
        avg_s         = avg_steps * 0.1
        longest_s     = longest_steps * 0.1
        results.append((round_num, train_s, len(runs), avg_steps, longest_steps))
        print(f"\nDQfD ROUND {round_num} SUMMARY: train={train_s:.0f}s  "
              f"eval_runs={len(runs)}  avg_life={avg_s:.2f}s  longest={longest_s:.1f}s  "
              f"best_so_far={best_avg_s:.2f}s")

        if avg_s > best_avg_s:
            best_avg_s = avg_s
            best_round = round_num
            shutil.copy(WEIGHTS, WEIGHTS_BEST)
            print(f"  NEW BEST: {avg_s:.2f}s (round {round_num}) — saved to {WEIGHTS_BEST}")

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
        prev_avg_s = avg_s
finally:
    print(f"\n========== STOPPED after {round_num} rounds, "
          f"{time.time()-t0_total:.0f}s total ==========")
    print(f"BEST: round {best_round} = {best_avg_s:.2f}s (in {WEIGHTS_BEST})")
    print(f"{'round':>6} {'train_s':>8} {'eval_runs':>10} {'avg_life_s':>11} {'longest_s':>10}")
    for r, ts, n, avg, lng in results:
        print(f"{r:>6} {ts:>8.0f} {n:>10} {0.1*avg:>11.2f} {0.1*lng:>10.1f}")
