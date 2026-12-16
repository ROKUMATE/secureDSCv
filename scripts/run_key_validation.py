"""
Verified Key Validation & Agreement Sweep (Path 1)
==================================================
Clean, seeded, evaluation-only wrapper around validate_keys.py that:
  1. Fixes the numpy.bool_ JSON serialization bug in validate_keys.py without
     modifying the original validate_keys.py or validation_results.json.
  2. Saves full Exp 1.1, Exp 1.2 (including per-bit P(1) probabilities,
     autocorrelation, min-entropy), and Exp 1.3 (MLP attacker) results.
  3. Measures both bit-level and exact 64-bit key agreement across SNRs
     [0, 3, 6, 9, 12, 15] dB for Model D (securedsc_enhanced.pt) and
     Model B (securedsc_model_B.pt).

Run from repo root:
    python scripts/run_key_validation.py
"""

import json
import math
import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch

from model import CSIKeyGenerator, SecureDSC
from validate_keys import (
    experiment_1_1,
    experiment_1_2,
    experiment_1_3,
    generate_keys,
    load_model,
)


def to_builtin(obj):
    """Recursively convert NumPy/PyTorch scalars to native Python types for JSON."""
    if isinstance(obj, dict):
        return {k: to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def measure_kar_sweep(model_path, snr_list, n_trials=2000, seed=42, device="cpu"):
    """Measure bit-level and exact 64-bit key agreement across SNRs."""
    torch.manual_seed(seed)
    model = load_model(os.path.join(ROOT_DIR, model_path), device)
    sweep = {}
    with torch.no_grad():
        for snr_db in snr_list:
            h_a, h_b, _ = CSIKeyGenerator.simulate_csi(
                n_trials, csi_dim=64, snr_db=snr_db, device=device
            )
            q_a = (model.csi_key_gen(h_a) > 0).float()
            q_b = (model.csi_key_gen(h_b) > 0).float()
            bit_kar = float((q_a == q_b).float().mean().item() * 100.0)
            exact_kar = float((q_a == q_b).all(dim=-1).float().mean().item() * 100.0)
            sweep[str(snr_db)] = {
                "bit_agreement_pct": round(bit_kar, 2),
                "exact_64bit_kar_pct": round(exact_kar, 2),
            }
    return sweep


def main():
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Verified Key Validation] Device={device}, seed={seed}")

    model_d_path = os.path.join(ROOT_DIR, "securedsc_enhanced.pt")
    model_d = load_model(model_d_path, device)

    r1 = experiment_1_1(model_d, device, n_keys=10000)

    # Run Exp 1.2 and also capture the 64 empirical per-bit probabilities
    torch.manual_seed(seed)
    np.random.seed(seed)
    r2 = experiment_1_2(model_d, device, n_keys=2000)

    torch.manual_seed(seed)
    keys_alice, _, _, _, _, _ = generate_keys(model_d, 2000, device=device)
    keys_bin = ((keys_alice.cpu().numpy() + 1) / 2).astype(int)

    # Exact NIST SP 800-22 Rev. 1a Runs test (validate_keys.py line 220 has an inflated var_runs bug)
    bit_stream = keys_bin.flatten()
    n_bits = len(bit_stream)
    n_ones = int(np.sum(bit_stream))
    pi_hat = n_ones / n_bits
    tau_nist = 2.0 / math.sqrt(n_bits)
    runs_obs = 1 + int(np.sum(bit_stream[1:] != bit_stream[:-1]))
    if abs(pi_hat - 0.5) < tau_nist:
        denom_nist = 2.0 * math.sqrt(2.0 * n_bits) * pi_hat * (1.0 - pi_hat)
        p_runs_nist = math.erfc(abs(runs_obs - 2.0 * n_bits * pi_hat * (1.0 - pi_hat)) / denom_nist)
        prereq_pass = True
    else:
        p_runs_nist = 0.0
        prereq_pass = False
    r2["runs_test_exact_nist_sp800_22"] = {
        "n_bits": n_bits,
        "n_ones": n_ones,
        "pi": round(pi_hat, 6),
        "tau": round(tau_nist, 6),
        "prerequisite_pass": prereq_pass,
        "total_runs": runs_obs,
        "p_value": p_runs_nist,
        "pass": prereq_pass and (p_runs_nist >= 0.01),
    }

    p1 = keys_bin.mean(axis=0)
    h_min = [-math.log2(max(float(p), float(1.0 - p), 1e-10)) for p in p1]
    r2["per_bit_prob_ones_seed42"] = [round(float(x), 4) for x in p1]
    r2["min_entropy_seed42_check"] = {
        "avg_per_bit": round(float(sum(h_min) / 64.0), 4),
        "total_per_key": round(float(sum(h_min)), 2),
        "worst_bit": round(float(min(h_min)), 4),
    }

    torch.manual_seed(seed)
    np.random.seed(seed)
    r3 = experiment_1_3(model_d, device, n_train=50000, n_test=10000, epochs=50)

    snr_list = [0, 3, 6, 9, 12, 15]
    kar_d = measure_kar_sweep("securedsc_enhanced.pt", snr_list, n_trials=2000, seed=seed, device=device)
    kar_b = measure_kar_sweep("securedsc_model_B.pt", snr_list, n_trials=2000, seed=seed, device=device)

    out = to_builtin(
        {
            "metadata": {
                "seed": seed,
                "device": str(device),
                "model_D": "securedsc_enhanced.pt",
                "model_B": "securedsc_model_B.pt",
            },
            "experiment_1_1_key_diversity": r1,
            "experiment_1_2_randomness": r2,
            "experiment_1_3_attacker_test": r3,
            "kar_snr_sweep_2000_trials": {
                "Model_D": kar_d,
                "Model_B": kar_b,
            },
        }
    )

    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "validation_results_verified.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Done] Saved -> {out_path}")


if __name__ == "__main__":
    main()
