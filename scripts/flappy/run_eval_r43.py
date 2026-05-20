"""Standalone deployable eval of the R43 model pair.

Loads:
  data/models/flappy_qnet_rl_score_wd_r39.pt.best.pt   (the policy)
  data/models/vpn_encoder_r43.pt                       (the encoder)

Then runs a greedy eval against the live game on
`http://localhost:5173/` (Vite dev build of the flappy-anna-3d sibling
project) for `DURATION_S` seconds, with the agent viz at
`http://127.0.0.1:8200/`.

Headline R43 result (this exact pair, 5-min eval, 2026-05-20):
  longest single ep : 60.2 s  (~22 pillars threaded)
  avg life          : 18.68 s
  d1 p50/p95        : 34 / 46 ms

Invoke via browser-harness so `js()` and friends are pre-imported and a
Chrome connection is set up automatically:

    browser-harness -c "exec(open('scripts/flappy/run_eval_r43.py').read())"

For a longer run (e.g. to see the long-tail behaviour), edit
`DURATION_S` below, or set `DURATION_S = None` to run until killed.
"""
import sys, os, pathlib

os.environ["BU_DEVICE"] = "mps"
sys.path.insert(0, "/Users/guiguan/Documents/Projects/flappy-anna-3d-fsd/scripts/flappy")
sys.stdout.reconfigure(line_buffering=True)

from flappy_dqn import (evaluate_endless, QNetAuxCompact, _load_encoder,
                       INPUT_C_SALIENT, RESIZE_SALIENT_HW,
                       PIXEL_FORMAT_SALIENT128, _MODEL_DIR)

POLICY_PATH = str(_MODEL_DIR / "flappy_qnet_rl_score_wd_r39.pt.best.pt")
VPN_PATH    = str(_MODEL_DIR / "vpn_encoder_r43.pt")

DURATION_S = 300   # 5 min. Set to None to run forever (Ctrl-C / kill PID).


def model_factory():
    return QNetAuxCompact(in_channels=INPUT_C_SALIENT,
                          input_hw=RESIZE_SALIENT_HW,
                          hidden_dim=512, aux_hidden=64)


print(f"=== R43 deployable eval ===")
print(f"  policy : {POLICY_PATH}")
print(f"  encoder: {VPN_PATH}")
print(f"  duration: {DURATION_S}s" if DURATION_S else "  duration: forever")
print(f"  viz    : http://127.0.0.1:8200/")

assert os.path.exists(POLICY_PATH), f"missing {POLICY_PATH}"
assert os.path.exists(VPN_PATH),    f"missing {VPN_PATH}"

_load_encoder(VPN_PATH, arch="vpn")

js("window.__hardMode = false;")
evaluate_endless(
    weights_path=POLICY_PATH,
    duration_s=DURATION_S,
    report_every_s=30.0,
    use_screencast=True,
    use_state_wedge=True,
    viz_port=8200,
    model_class=model_factory,
    pixel_format=PIXEL_FORMAT_SALIENT128,
)
