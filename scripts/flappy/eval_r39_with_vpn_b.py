"""Eval R39's policy with the multi-task VPN (Option B: vpn_encoder_b.pt)."""
import sys, os
os.environ["BU_DEVICE"] = "mps"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.3"
os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"]  = "0.2"
sys.path.insert(0, "/Users/guiguan/Documents/Projects/flappy-anna-3d-fsd/scripts/flappy")

from flappy_dqn import (evaluate_endless, QNetAuxCompact, _load_encoder,
                       INPUT_C_SALIENT, RESIZE_SALIENT_HW,
                       PIXEL_FORMAT_SALIENT128, _MODEL_DIR)

ENCODER_PATH = str(_MODEL_DIR / "vpn_encoder_b.pt")
BEST_WEIGHTS = str(_MODEL_DIR / "flappy_qnet_rl_score_wd_r39.pt.best.pt")
assert os.path.exists(ENCODER_PATH), f"missing {ENCODER_PATH}"
assert os.path.exists(BEST_WEIGHTS), f"missing {BEST_WEIGHTS}"

def model_factory():
    return QNetAuxCompact(in_channels=INPUT_C_SALIENT,
                          input_hw=RESIZE_SALIENT_HW,
                          hidden_dim=512, aux_hidden=64)

print("=== R39 policy + multi-task VPN (Option B) eval ===")
print(f"  policy  : {BEST_WEIGHTS}")
print(f"  encoder : {ENCODER_PATH} (VPN + wedge head)")
print(f"  baseline: R39+perfect=40.43s, R39+VPN_orig=7.76s")

_load_encoder(ENCODER_PATH, arch="vpn")

js("window.__hardMode = false;")

evaluate_endless(weights_path=BEST_WEIGHTS,
                 duration_s=300,
                 report_every_s=30.0,
                 use_screencast=True,
                 use_state_wedge=True,
                 viz_port=8200,
                 model_class=model_factory,
                 pixel_format=PIXEL_FORMAT_SALIENT128)
