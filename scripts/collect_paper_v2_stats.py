"""
Collect Clean Supplement Metrics for BTP-Format SecureDSCV2 Paper
==================================================================
Saves ONLY new observed metrics (Zero Model D references) to
results/step2/paper_v2_supplement.json:
  1. SecureDSCV2 Table IX exact module Params, FLOPs, and local CPU latency
  2. Model A, B, C, SecureDSCV2 total parameter counts
  3. Model B (securedsc_model_B.pt) CSIKeyGenerator NIST SP 800-22 & Doppler curves
  4. Real 12 dB autoregressive reconstruction examples across A, B, C, SecureDSCV2

Run from repo root:
    python scripts/collect_paper_v2_stats.py
"""

import json
import os
import platform
import statistics
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoTokenizer

from model import CSIKeyGenerator, SecureDSC
from model_A import SecureDSC_A
from model_C import SecureDSC_C
from scripts.model_v2 import SecureDSCV2
from scripts.tune_csi_keygen import evaluate_binary_keys, jakes_rho
from train import EuroParlDataset
import math


def count_flops(fn):
    prev = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad():
            with FlopCounterMode(display=False) as fc:
                fn()
        return int(fc.get_total_flops())
    finally:
        torch.backends.mha.set_fastpath_enabled(prev)


def benchmark_fn(fn, n_warmup=5, n_runs=25):
    with torch.no_grad():
        for _ in range(n_warmup):
            fn()
        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
    return {
        "n_warmup": n_warmup,
        "n_runs": n_runs,
        "mean_ms": round(statistics.mean(times_ms), 4),
        "median_ms": round(statistics.median(times_ms), 4),
        "std_ms": round(statistics.stdev(times_ms), 4) if len(times_ms) > 1 else 0.0,
    }


def param_count(mod):
    return int(sum(p.numel() for p in mod.parameters()))


def main():
    device = torch.device("cpu")
    vocab_size = 30522
    seq_len = 20
    sos_token = 101

    tok_dir = os.path.join(ROOT_DIR, "tokenizer")
    tok = AutoTokenizer.from_pretrained(tok_dir if os.path.exists(tok_dir) else "bert-base-uncased")

    ma = SecureDSC_A(vocab_size).to(device)
    ma.load_state_dict(torch.load(os.path.join(ROOT_DIR, "securedsc_model_A.pt"), map_location=device, weights_only=False))
    ma.eval()

    mb = SecureDSC(vocab_size).to(device)
    mb.load_state_dict(torch.load(os.path.join(ROOT_DIR, "securedsc_model_B.pt"), map_location=device, weights_only=False))
    mb.eval()

    mc = SecureDSC_C(vocab_size).to(device)
    mc.load_state_dict(torch.load(os.path.join(ROOT_DIR, "securedsc_model_C.pt"), map_location=device, weights_only=False))
    mc.eval()

    mv2 = SecureDSCV2(vocab_size).to(device)
    ck = torch.load(os.path.join(ROOT_DIR, "results", "step2", "securedsc_v2_best.pt"), map_location=device, weights_only=False)
    mv2.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
    mv2.eval()

    # 1. Parameter summary across A, B, C, SecureDSCV2
    model_params = {
        "Model_A": param_count(ma),
        "Model_B": param_count(mb),
        "Model_C": param_count(mc),
        "SecureDSCV2": param_count(mv2),
    }

    # 2. Sample 12 dB reconstructions
    ds = EuroParlDataset(seq_len=seq_len, cache_path=os.path.join(ROOT_DIR, "europarl_cache_seqlen20.pt"))
    tr_sz = int(0.9 * len(ds))
    _, te_ds = torch.utils.data.random_split(ds, [tr_sz, len(ds) - tr_sz], generator=torch.Generator().manual_seed(42))
    sample_indices = [0, 1, 3, 5, 7]
    srcs = torch.stack([te_ds[i][0] for i in sample_indices])
    tgts = torch.stack([te_ds[i][1] for i in sample_indices])

    def decode_rows(rows):
        out = []
        for row in rows:
            toks = [t for t in row.tolist() if t not in (0, 101, 102)]
            out.append(tok.decode(toks, skip_special_tokens=True))
        return out

    torch.manual_seed(42)
    h_a, h_b, _ = CSIKeyGenerator.simulate_csi(len(sample_indices), 64, 12.0, device)
    ka = torch.sign(torch.randn(len(sample_indices), 64))
    kr = torch.sign(torch.randn(len(sample_indices), 64))
    with torch.no_grad():
        ya_b, ya_e = ma.forward_alice(srcs, ka, 12.0)
        yb_b, yb_e, _ = mb.forward_alice(srcs, h_a, 12.0)
        yc_b, yc_e = mc.forward_alice(srcs, ka, 12.0)
        yv2_b, yv2_e, _ = mv2.forward_alice(srcs, h_a, 12.0)

        refs = decode_rows(tgts)
        rec = {
            "ref": refs,
            "Model_A_Bob": decode_rows(ma.autoregressive_decode(ya_b, ka, seq_len, sos_token)),
            "Model_A_Eve": decode_rows(ma.autoregressive_decode_eve(ya_e, kr, seq_len, sos_token)),
            "Model_B_Bob": decode_rows(mb.autoregressive_decode(yb_b, h_b, seq_len, sos_token)),
            "Model_B_Eve": decode_rows(mb.autoregressive_decode_eve(yb_e, seq_len, sos_token)),
            "Model_C_Bob": decode_rows(mc.autoregressive_decode(yc_b, ka, seq_len, sos_token)),
            "Model_C_Eve": decode_rows(mc.autoregressive_decode_eve(yc_e, kr, seq_len, sos_token)),
            "V2_Bob": decode_rows(mv2.autoregressive_decode(yv2_b, h_b, seq_len, sos_token)),
            "V2_Eve": decode_rows(mv2.autoregressive_decode_eve(yv2_e, seq_len, sos_token)),
        }

    # 3. Model B KeyGen NIST (10,000 keys @ 12 dB) + Jakes Doppler (2,000 trials @ 12 dB)
    torch.manual_seed(42)
    ha_10k, hb_10k, _ = CSIKeyGenerator.simulate_csi(10000, 64, 12.0, device)
    with torch.no_grad():
        kb_a = ((mb.csi_key_gen(ha_10k) > 0).cpu().numpy()).astype(np.uint8)
        kb_b = ((mb.csi_key_gen(hb_10k) > 0).cpu().numpy()).astype(np.uint8)
    mb_nist = evaluate_binary_keys(kb_a)
    mb_kar_10k_bit = round(float((kb_a == kb_b).mean() * 100.0), 2)
    mb_kar_10k_exact = round(float((kb_a == kb_b).all(axis=1).mean() * 100.0), 2)

    mb_doppler = {}
    snr_lin = 10 ** (12.0 / 10.0)
    sigma = 1.0 / math.sqrt(2.0 * snr_lin)
    for sp in [0, 3, 15, 30, 60]:
        rho_t, fd = jakes_rho(sp, fc_ghz=2.4, dt_ms=1.0)
        torch.manual_seed(42)
        h_a_true = (torch.randn(2000, 64) + 1j * torch.randn(2000, 64)) / math.sqrt(2.0)
        h_b_true = rho_t * h_a_true + math.sqrt(max(0.0, 1.0 - rho_t ** 2)) * (
            (torch.randn(2000, 64) + 1j * torch.randn(2000, 64)) / math.sqrt(2.0)
        )
        ha_d = h_a_true + sigma * (torch.randn_like(h_a_true.real) + 1j * torch.randn_like(h_a_true.imag))
        hb_d = h_b_true + sigma * (torch.randn_like(h_b_true.real) + 1j * torch.randn_like(h_b_true.imag))
        with torch.no_grad():
            ka_d = (mb.csi_key_gen(ha_d) > 0).numpy()
            kb_d = (mb.csi_key_gen(hb_d) > 0).numpy()
        mb_doppler[str(sp)] = {
            "bit_pct": round(float((ka_d == kb_d).mean() * 100.0), 2),
            "exact_pct": round(float((ka_d == kb_d).all(axis=1).mean() * 100.0), 2),
        }

    # 4. SecureDSCV2 Table IX CPU latency + FLOPs profile (seq_len=20, batch=1, KV cache OFF)
    src1 = torch.randint(1, vocab_size, (1, seq_len), device=device)
    ha1, hb1, _ = CSIKeyGenerator.simulate_csi(1, 64, 12.0, device)
    with torch.no_grad():
        yb1, ye1, _ = mv2.forward_alice(src1, ha1, snr_db=12.0)

    def fn_kg():
        return mv2.csi_key_gen(ha1)

    def fn_tx():
        ka1 = mv2.csi_key_gen(ha1)
        ke1 = mv2._key_embedding(ka1)
        f1 = mv2.sem_encoder(src1)
        c1 = mv2.encryptor(f1, ke1)
        return mv2.ch_encoder(c1)

    def fn_bob():
        return mv2.autoregressive_decode(yb1, hb1, max_len=seq_len, sos_token=sos_token)

    def fn_eve():
        return mv2.autoregressive_decode_eve(ye1, max_len=seq_len, sos_token=sos_token)

    def fn_e2e():
        y_b, _, _ = mv2.forward_alice(src1, ha1, snr_db=12.0)
        return mv2.autoregressive_decode(y_b, hb1, max_len=seq_len, sos_token=sos_token)

    flops_kg = count_flops(fn_kg)
    flops_tx = count_flops(fn_tx)
    flops_bob = count_flops(fn_bob)
    flops_eve = count_flops(fn_eve)

    lat_kg = benchmark_fn(fn_kg, n_warmup=30, n_runs=200)
    lat_tx = benchmark_fn(fn_tx, n_warmup=10, n_runs=40)
    lat_bob = benchmark_fn(fn_bob, n_warmup=3, n_runs=15)
    lat_eve = benchmark_fn(fn_eve, n_warmup=3, n_runs=15)
    lat_e2e = benchmark_fn(fn_e2e, n_warmup=3, n_runs=15)

    v2_profile = {
        "cpu_processor": platform.processor(),
        "torch_num_threads": torch.get_num_threads(),
        "params": {
            "csi_key_gen": param_count(mv2.csi_key_gen),
            "alice_tx_total": param_count(mv2.sem_encoder) + param_count(mv2.encryptor) + param_count(mv2.ch_encoder) + param_count(mv2.key_proj) + param_count(mv2.csi_key_gen),
            "bob_rx_total": param_count(mv2.ch_decoder) + param_count(mv2.decryptor) + param_count(mv2.sem_decoder),
            "eve_rx_total": param_count(mv2.eve_ch_dec) + param_count(mv2.eve_decryptor) + param_count(mv2.eve_sem_dec),
            "end_to_end_total": param_count(mv2),
        },
        "flops": {
            "csi_key_gen": flops_kg,
            "alice_tx_total": flops_tx,
            "bob_rx_total": flops_bob,
            "eve_rx_total": flops_eve,
            "end_to_end_alice_plus_bob": flops_tx + flops_bob,
        },
        "cpu_latency": {
            "csi_key_gen": lat_kg,
            "alice_tx_total": lat_tx,
            "bob_rx_total": lat_bob,
            "eve_rx_total": lat_eve,
            "end_to_end": lat_e2e,
        },
    }

    out = {
        "model_params": model_params,
        "reconstructions_12db": rec,
        "model_b_keygen_validation": {
            "nist": mb_nist,
            "bit_kar_10k_pct": mb_kar_10k_bit,
            "exact_kar_10k_pct": mb_kar_10k_exact,
            "jakes_doppler_12db": mb_doppler,
        },
        "v2_cpu_and_flops_profile": v2_profile,
    }
    out_path = os.path.join(ROOT_DIR, "results", "step2", "paper_v2_supplement.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    main()
