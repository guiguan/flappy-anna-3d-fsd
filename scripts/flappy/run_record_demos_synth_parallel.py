"""Parallel synthetic-expert recording across N independent Chrome instances.

Spins up N=4 Chrome processes on distinct CDP debug ports, each with its
own user-data-dir, points each at the wedge dev URL, then launches N
browser-harness recording subprocesses in parallel — one per Chrome.
Each worker writes its own .npz under data/training/, and the script
concatenates them into a single combined corpus at the end.

Why this and not iframes: each Chrome runs at the full 1134x793 internal
resolution that the BC pipeline expects, so the resulting transitions
are pixel-compatible with prior single-Chrome recordings (no need to
retrain BC from scratch).

Why this and not cloud daemons: zero recurring cost, no API key, fully
local. The trade-off is ~500 MB RAM and ~1 CPU core per Chrome — 4
workers fits comfortably on a modern laptop.

Usage:
    browser-harness -c "$(cat scripts/flappy/run_record_demos_synth_parallel.py)"

  ... or run directly with python (it's a plain orchestrator, doesn't
  need browser-harness around it):
    python scripts/flappy/run_record_demos_synth_parallel.py

Requires the Vite dev build (with the agent wedge) to be running at
GAME_URL before launch. By default this is http://localhost:5173/.
"""
import os, sys, subprocess, time, tempfile, shutil, pathlib, urllib.request, urllib.error

# --- Configuration ----------------------------------------------------------
N_WORKERS               = 4
BASE_PORT               = 9300                  # avoid 9222 (user's primary Chrome)
GAME_URL                = "http://localhost:5173/"
TARGET_PER_WORKER       = 12_500                # 4 x 12.5k = 50k total
EXPERT_DEPTH            = 8
WAIT_FOR_AGENT_STATE_S  = 30                    # max wait for window.__agentState

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR  = REPO_ROOT / "data" / "training"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
]
CHROME_BIN = next((p for p in CHROME_CANDIDATES if p and pathlib.Path(p).exists()), None)
if CHROME_BIN is None:
    raise SystemExit(
        "Chrome binary not found. Set CHROME_CANDIDATES to your install path."
    )

print(f"=== parallel synth recording: {N_WORKERS} workers ===")
print(f"  chrome:           {CHROME_BIN}")
print(f"  ports:            {BASE_PORT}..{BASE_PORT + N_WORKERS - 1}")
print(f"  per-worker target:{TARGET_PER_WORKER} transitions")
print(f"  game URL:         {GAME_URL}")
print(f"  output dir:       {DATA_DIR}")


# --- Step 1: launch Chrome processes ---------------------------------------
DATA_DIR.mkdir(parents=True, exist_ok=True)
chromes, tempdirs, ports = [], [], []
for i in range(N_WORKERS):
    port = BASE_PORT + i
    tmpdir = tempfile.mkdtemp(prefix=f"flappy-chrome-w{i}-")
    tempdirs.append(tmpdir); ports.append(port)
    cmd = [
        CHROME_BIN,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={tmpdir}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-features=Translate,AcceptCHFrame,MediaRouter,InterestFeedContentSuggestions",
        "--window-size=1200,800",
        # Tile the windows so they don't all stack — saves the user from
        # alt-tabbing through 4 overlapping Chromes during the recording.
        f"--window-position={(i % 2) * 1220},{(i // 2) * 820}",
        GAME_URL,
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    chromes.append(p)
    print(f"  worker {i}: launched chrome pid={p.pid} on port {port}")


def _stop_chromes():
    for c in chromes:
        try:
            c.terminate()
        except Exception:
            pass
    for d in tempdirs:
        shutil.rmtree(d, ignore_errors=True)


# --- Step 2: wait for each Chrome's debug endpoint to come up --------------
def _wait_for_cdp(port, timeout_s=30):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://localhost:{port}/json/version", timeout=1)
            return True
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.5)
    return False


for i, port in enumerate(ports):
    if not _wait_for_cdp(port, timeout_s=30):
        print(f"  worker {i}: chrome on port {port} never came up; aborting")
        _stop_chromes()
        sys.exit(1)
    print(f"  worker {i}: chrome ready on port {port}")


# --- Step 3: poll each tab for window.__agentState --------------------------
# Use the harness in a tiny one-shot per worker just to verify the wedge
# is loaded. This avoids a long deadline drift inside record_demos_synth.
def _wait_for_agent_state(port, name, timeout_s):
    env = {**os.environ,
           "BU_CDP_URL": f"http://localhost:{port}",
           "BU_NAME": name}
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        probe = subprocess.run(
            ["browser-harness", "-c",
             'state = js("return window.__agentState ? 1 : 0;"); print(state)'],
            env=env, capture_output=True, text=True, timeout=15,
        )
        if "1" in probe.stdout:
            return True
        time.sleep(2)
    return False


for i, port in enumerate(ports):
    name = f"flappy_w{i}"
    if not _wait_for_agent_state(port, name, WAIT_FOR_AGENT_STATE_S):
        print(f"  worker {i}: __agentState not populated within "
              f"{WAIT_FOR_AGENT_STATE_S}s; is the dev build loaded at {GAME_URL}?")
        _stop_chromes()
        sys.exit(1)
    print(f"  worker {i}: agent wedge confirmed")


# --- Step 4: launch N parallel record_demos_synth subprocesses -------------
# Per-worker files use a `flappy_synth_part_*` prefix so neither
# list_demo_paths() (globs flappy_demos_*) nor run_bc_synth.py's glob
# (flappy_demos_synth_*) picks them up. Only the merged corpus,
# saved last with the canonical flappy_demos_synth_<TS>.npz name,
# is consumed downstream.
ts = time.strftime("%Y%m%d_%H%M%S")
worker_outputs, worker_procs = [], []
for i, port in enumerate(ports):
    out_path = str(DATA_DIR / f"flappy_synth_part_{ts}_w{i}.npz")
    worker_outputs.append(out_path)
    env = {**os.environ,
           "BU_CDP_URL": f"http://localhost:{port}",
           "BU_NAME": f"flappy_w{i}"}
    script = (
        "import sys, pathlib\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'scripts' / 'flappy')!r})\n"
        "from flappy_dqn import record_demos_synth\n"
        f"record_demos_synth(target_transitions={TARGET_PER_WORKER},\n"
        f"                   output={out_path!r},\n"
        f"                   expert_depth={EXPERT_DEPTH},\n"
        f"                   use_screencast=True,\n"
        f"                   report_every_s=60.0)\n"
    )
    log_path = pathlib.Path("/tmp") / f"flappy_synth_w{i}.log"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        ["browser-harness", "-c", script],
        env=env, stdout=log_f, stderr=subprocess.STDOUT,
    )
    worker_procs.append((proc, log_f, log_path))
    print(f"  worker {i}: recording → {out_path}  (log: {log_path})")

print(f"\n=== all {N_WORKERS} workers running. tail logs at /tmp/flappy_synth_w{{0..{N_WORKERS-1}}}.log ===\n")


# --- Step 5: wait for completion -------------------------------------------
t_start = time.time()
exit_codes = []
for i, (p, log_f, log_path) in enumerate(worker_procs):
    rc = p.wait()
    log_f.close()
    elapsed = time.time() - t_start
    exit_codes.append(rc)
    print(f"[{elapsed:6.1f}s] worker {i} exited rc={rc}")


# --- Step 6: stop chromes, concat outputs ----------------------------------
_stop_chromes()

import numpy as np
combined_arrays = {}
total = 0
core_keys = ["s", "a", "r", "s2", "d"]
optional_keys = ["aux"]   # carried through if every worker produced it
opt_present = {k: 0 for k in optional_keys}
for path in worker_outputs:
    if not pathlib.Path(path).exists():
        print(f"  skipping missing output: {path}")
        continue
    d = np.load(path)
    n = len(d["a"])
    print(f"  {path}: {n} transitions  (keys: {sorted(d.files)})")
    total += n
    for k in core_keys:
        combined_arrays.setdefault(k, []).append(d[k])
    for k in optional_keys:
        if k in d.files:
            combined_arrays.setdefault(k, []).append(d[k])
            opt_present[k] += 1

if not combined_arrays:
    print("no worker produced output; nothing to merge")
    sys.exit(1)

# An optional key only survives the merge if EVERY worker produced it;
# partial coverage would corrupt index alignment.
n_workers_with_output = sum(1 for p in worker_outputs if pathlib.Path(p).exists())
keys_to_merge = list(core_keys)
for k in optional_keys:
    if opt_present[k] == n_workers_with_output:
        keys_to_merge.append(k)
    elif k in combined_arrays:
        print(f"  WARNING: '{k}' present in only {opt_present[k]}/"
              f"{n_workers_with_output} workers — dropping from merged corpus")
        del combined_arrays[k]
merged = {k: np.concatenate(combined_arrays[k]) for k in keys_to_merge}
out_combined = str(DATA_DIR / f"flappy_demos_synth_{ts}_parallel.npz")
np.savez(out_combined, **merged)
print(f"\n=== DONE ===")
print(f"  total transitions: {total}")
print(f"  combined corpus:   {out_combined}")
print(f"  per-worker files:  kept under {DATA_DIR}/flappy_demos_synth_{ts}_w*.npz")
