"""
Step 2 Cloud/GPU Evaluation Script: SecureDSCV2 Multi-Mode Benchmark & GPU Profiler
==================================================================================
Evaluates a trained SecureDSCV2 checkpoint (e.g., results/step2/securedsc_v2_best.pt)
on the exact 200-sentence Europarl test split (seed=42) across [0, 3, 6, 9, 12, 15] dB:
  1. zero_comm   : Drop-in CSIKeyGeneratorV2Odd (zero extra communication)
  2. bch_1probe  : Single-probe Guard-Band + BCH(80,66,t=2) + Chase-2 + Toeplitz(64)
  3. bch_2probe  : 2-probe Guard-Band + BCH(108,66,t=6) + Chase-2 + Toeplitz(64)

Also runs:
  - Correlated-Eve stress test @ 12 dB (rho_s in [0.0..0.99]) for both zero_comm
    and 1-probe BCH+Chase+Toeplitz
  - Optional CUDA latency & FLOPs profiler (--profile_gpu) for paper Table IX

Example cloud usage:
    python scripts/eval_securedsc_v2.py --model_path results/step2/securedsc_v2_best.pt --profile_gpu
"""

import argparse
import json
import math
import os
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch

from evaluate import bleu_n
from model import CSIKeyGenerator
from scripts.model_v2 import SecureDSCV2, cumulative_bleu4, load_bert_tokenizer, load_eval_split_tokens
from scripts.tune_csi_keygen import evaluate_binary_keys
from scripts.refine_csi_keygen import (
    CSIKeyGeneratorV2Odd,
    H_1P,
    H_2P,
    TOEP_1P,
    TOEP_2P,
    chase_decode_single,
    run_bch_reconcile_pair,
)


def _pm_from_bits(bits_np: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(bits_np.astype(np.float32) * 2.0 - 1.0).to(device)


def compute_bleu_lists(bob_toks, eve_toks, srcs, tokenizer):
    special = {"[PAD]", "[CLS]", "[SEP]"}
    bob_scores = {n: [] for n in range(1, 5)}
    eve_scores = {n: [] for n in range(1, 5)}
    bob_c4, eve_c4 = [], []

    for i in range(srcs.size(0)):
        rw = [w for w in tokenizer.convert_ids_to_tokens(srcs[i].tolist()) if w not in special]
        if not rw:
            continue
        bw = [w for w in tokenizer.convert_ids_to_tokens(bob_toks[i].tolist()) if w not in special]
        ew = [w for w in tokenizer.convert_ids_to_tokens(eve_toks[i].tolist()) if w not in special]
        for n in range(1, 5):
            bob_scores[n].append(bleu_n(bw, rw, n))
            eve_scores[n].append(bleu_n(ew, rw, n))
        bob_c4.append(cumulative_bleu4(bw, rw))
        eve_c4.append(cumulative_bleu4(ew, rw))

    out = {
        "bob_1g": round(sum(bob_scores[1]) / max(1, len(bob_scores[1])), 4),
        "bob_4g": round(sum(bob_scores[4]) / max(1, len(bob_scores[4])), 4),
        "bob_c4": round(sum(bob_c4) / max(1, len(bob_c4)), 4),
        "eve_1g": round(sum(eve_scores[1]) / max(1, len(eve_scores[1])), 4),
        "eve_4g": round(sum(eve_scores[4]) / max(1, len(eve_scores[4])), 4),
        "eve_c4": round(sum(eve_c4) / max(1, len(eve_c4)), 4),
    }
    return out


def eval_mode_snr_sweep(model, kg128, mode: str, srcs, tokenizer, snr_list, device: torch.device, seed: int = 42):
    model.eval()
    if kg128 is not None:
        kg128.eval()

    sos_token = tokenizer.cls_token_id
    n_sents = srcs.size(0)
    rows = {}

    print(f"\n=== Eval Mode: {mode} ({n_sents} test sentences) ===")
    print(f"{'SNR':>4} | {'BitKAR%':>8} | {'ExKAR%':>7} | {'Bob-1g':>7} | {'Bob-4g':>7} | {'Bob-C4':>7} | {'Eve-1g':>7} | {'Eve-4g':>7} | {'Eve-C4':>7}")
    print("-" * 88)

    with torch.no_grad():
        for snr_db in snr_list:
            torch.manual_seed(seed + int(snr_db) * 1000)
            np.random.seed(seed + int(snr_db) * 1000)

            ha1, hb1, _ = CSIKeyGenerator.simulate_csi(n_sents, csi_dim=64, snr_db=snr_db, device=device)
            if mode == "zero_comm":
                ka = model.csi_key_gen(ha1)
                kb = model.csi_key_gen(hb1)
            elif mode == "bch_1probe":
                sa1 = kg128.forward_raw(ha1.cpu()).numpy()
                sb1 = kg128.forward_raw(hb1.cpu()).numpy()
                ka_b, kb_b, _, _ = run_bch_reconcile_pair(sa1, sb1, 92, 80, 2, 5, H_1P, TOEP_1P)
                ka = _pm_from_bits(ka_b, device)
                kb = _pm_from_bits(kb_b, device)
            elif mode == "bch_2probe":
                ha2, hb2, _ = CSIKeyGenerator.simulate_csi(n_sents, csi_dim=64, snr_db=snr_db, device=device)
                sa_cat = np.concatenate([kg128.forward_raw(ha1.cpu()).numpy(), kg128.forward_raw(ha2.cpu()).numpy()], axis=1)
                sb_cat = np.concatenate([kg128.forward_raw(hb1.cpu()).numpy(), kg128.forward_raw(hb2.cpu()).numpy()], axis=1)
                ka_b, kb_b, _, _ = run_bch_reconcile_pair(sa_cat, sb_cat, 144, 108, 6, 4, H_2P, TOEP_2P)
                ka = _pm_from_bits(ka_b, device)
                kb = _pm_from_bits(kb_b, device)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            bit_kar = float(((ka > 0) == (kb > 0)).float().mean().item() * 100.0)
            exact_kar = float(((ka > 0) == (kb > 0)).all(dim=-1).float().mean().item() * 100.0)

            y_bobs, y_eves = [], []
            for i in range(n_sents):
                yb, ye = model.forward_alice_with_key(srcs[i : i + 1].to(device), ka[i : i + 1], snr_db=snr_db)
                y_bobs.append(yb)
                y_eves.append(ye)

            yb_all = torch.cat(y_bobs, dim=0)
            ye_all = torch.cat(y_eves, dim=0)
            bob_tok = model.autoregressive_decode_with_key(yb_all, kb, max_len=srcs.size(1), sos_token=sos_token)
            eve_tok = model.autoregressive_decode_eve(ye_all, max_len=srcs.size(1), sos_token=sos_token)

            bleu = compute_bleu_lists(bob_tok.cpu(), eve_tok.cpu(), srcs, tokenizer)
            bleu["bit_kar_pct"] = round(bit_kar, 2)
            bleu["exact_kar_pct"] = round(exact_kar, 2)
            rows[str(snr_db)] = bleu
            print(
                f"{snr_db:>4} | {bit_kar:>7.2f}% | {exact_kar:>6.2f}% | "
                f"{bleu['bob_1g']:>7.4f} | {bleu['bob_4g']:>7.4f} | {bleu['bob_c4']:>7.4f} | "
                f"{bleu['eve_1g']:>7.4f} | {bleu['eve_4g']:>7.4f} | {bleu['eve_c4']:>7.4f}"
            )
    return rows


def eval_correlated_eve_stress(model, kg128, srcs, tokenizer, device: torch.device, snr_db: float = 12.0):
    n_sents = min(100, srcs.size(0))
    srcs_sub = srcs[:n_sents]
    sos_token = tokenizer.cls_token_id
    snr_lin = 10.0 ** (snr_db / 10.0)
    sigma = 1.0 / math.sqrt(2.0 * snr_lin)
    rho_list = [0.0, 0.25, 0.50, 0.75, 0.90, 0.99]

    print(f"\n=== Correlated-Eve Stress Test @ {snr_db:.0f} dB ({n_sents} sentences) ===")
    print(f"{'rho_s':>6} | {'ZeroComm Eve 1g/C4':>20} | {'1P-BCH Eve 1g/C4 (KeyBit%)':>28}")
    print("-" * 62)

    out = {}
    torch.manual_seed(42)
    with torch.no_grad():
        for rho_s in rho_list:
            h_true = (torch.randn(n_sents, 64, device=device) + 1j * torch.randn(n_sents, 64, device=device)) / math.sqrt(2.0)
            w_e = (torch.randn(n_sents, 64, device=device) + 1j * torch.randn(n_sents, 64, device=device)) / math.sqrt(2.0)
            h_e_true = rho_s * h_true + math.sqrt(1.0 - rho_s ** 2) * w_e

            ha = h_true + sigma * (torch.randn_like(h_true.real) + 1j * torch.randn_like(h_true.imag))
            hb = h_true + sigma * (torch.randn_like(h_true.real) + 1j * torch.randn_like(h_true.imag))
            he = h_e_true + sigma * (torch.randn_like(h_e_true.real) + 1j * torch.randn_like(h_e_true.imag))

            # ZeroComm correlated Eve
            ka_z = model.csi_key_gen(ha)
            ke_z = model.csi_key_gen(he)
            y_eves_z = [model.forward_alice_with_key(srcs_sub[i : i + 1].to(device), ka_z[i : i + 1], snr_db=snr_db)[1] for i in range(n_sents)]
            et_z = model.autoregressive_decode_eve_with_key(torch.cat(y_eves_z, dim=0), ke_z, srcs_sub.size(1), sos_token)
            zc_scores = compute_bleu_lists(et_z.cpu(), et_z.cpu(), srcs_sub, tokenizer)

            # 1P-BCH correlated Eve (tries decoding using Alice's public mask + syndromes)
            row = {
                "zero_comm_eve_1g": zc_scores["eve_1g"],
                "zero_comm_eve_4g": zc_scores["eve_4g"],
                "zero_comm_eve_c4": zc_scores["eve_c4"],
            }
            if kg128 is not None:
                sa = kg128.forward_raw(ha.cpu()).numpy()
                sb = kg128.forward_raw(hb.cpu()).numpy()
                se = kg128.forward_raw(he.cpu()).numpy()
                ka_b, _, syn_a, mask_a = run_bch_reconcile_pair(sa, sb, 92, 80, 2, 5, H_1P, TOEP_1P, decode_bob=False)
                ke_b = np.zeros_like(ka_b)
                for i in range(n_sents):
                    chosen = np.flatnonzero(mask_a[i])
                    sel_e = (se[i, chosen] > 0).astype(np.uint8)
                    syn_e = (H_1P @ sel_e) & 1
                    rec_e = chase_decode_single(sel_e, se[i, chosen], syn_a[i] ^ syn_e, H_1P, 2, 5)
                    ke_b[i] = (rec_e @ TOEP_1P.T) & 1
                ka_pm = _pm_from_bits(ka_b, device)
                ke_pm = _pm_from_bits(ke_b, device)
                y_eves_b = [model.forward_alice_with_key(srcs_sub[i : i + 1].to(device), ka_pm[i : i + 1], snr_db=snr_db)[1] for i in range(n_sents)]
                et_b = model.autoregressive_decode_eve_with_key(torch.cat(y_eves_b, dim=0), ke_pm, srcs_sub.size(1), sos_token)
                b_scores = compute_bleu_lists(et_b.cpu(), et_b.cpu(), srcs_sub, tokenizer)
                row["bch_1p_eve_bit_kar_pct"] = round(float(np.mean(ka_b == ke_b) * 100.0), 2)
                row["bch_1p_eve_1g"] = b_scores["eve_1g"]
                row["bch_1p_eve_4g"] = b_scores["eve_4g"]
                row["bch_1p_eve_c4"] = b_scores["eve_c4"]
                print(f"{rho_s:>6.2f} | {row['zero_comm_eve_1g']:.4f} / {row['zero_comm_eve_c4']:.4f}    | {row['bch_1p_eve_1g']:.4f} / {row['bch_1p_eve_c4']:.4f} ({row['bch_1p_eve_bit_kar_pct']:5.1f}%)")
            else:
                print(f"{rho_s:>6.2f} | {row['zero_comm_eve_1g']:.4f} / {row['zero_comm_eve_c4']:.4f}    | N/A")
            out[str(rho_s)] = row
    return out


def eval_checkpoint_keygen_nist(model, device: torch.device):
    """Verify embedded CSIKeyGeneratorV2Odd preserves diversity, NIST Monobit/Runs, and 12dB KAR."""
    torch.manual_seed(42)
    with torch.no_grad():
        ha, hb, _ = CSIKeyGenerator.simulate_csi(10000, csi_dim=64, snr_db=12.0, device=device)
        ka_bits = ((model.csi_key_gen(ha) > 0).cpu().numpy()).astype(np.uint8)
        kb_bits = ((model.csi_key_gen(hb) > 0).cpu().numpy()).astype(np.uint8)
    bit_kar = float(np.mean(ka_bits == kb_bits) * 100.0)
    stats = evaluate_binary_keys(ka_bits)
    stats["bit_kar_12db_10k_pct"] = round(bit_kar, 2)
    print(f"\n=== Checkpoint CSIKeyGen (12 dB, 10k keys): KAR={bit_kar:.2f}%, NIST={stats['nist_128k']} ===")
    return stats


def profile_device_latency(model, device: torch.device):
    """Profile TX / Bob AR / Eve AR latency with proper CUDA synchronization for Table IX."""
    import statistics

    model.eval()
    src = torch.randint(10, 1000, (1, 20), device=device)
    ha, hb, _ = CSIKeyGenerator.simulate_csi(1, csi_dim=64, snr_db=12.0, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def bench(fn, warmup=10, runs=50):
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            sync()
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                fn()
                sync()
                times.append((time.perf_counter() - t0) * 1000.0)
        return {"mean_ms": round(statistics.mean(times), 3), "median_ms": round(statistics.median(times), 3)}

    with torch.no_grad():
        yb, ye, _ = model.forward_alice(src, ha, snr_db=12.0)

    prof = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "total_params": int(sum(p.numel() for p in model.parameters())),
        "keygen": bench(lambda: model.csi_key_gen(ha), warmup=30, runs=200),
        "alice_tx": bench(lambda: model.forward_alice(src, ha, snr_db=12.0), warmup=15, runs=100),
        "bob_ar_rx": bench(lambda: model.autoregressive_decode(yb, hb, max_len=20, sos_token=101), warmup=5, runs=30),
        "eve_ar_rx": bench(lambda: model.autoregressive_decode_eve(ye, max_len=20, sos_token=101), warmup=5, runs=30),
    }
    prof["end_to_end_ms"] = round(prof["alice_tx"]["mean_ms"] + prof["bob_ar_rx"]["mean_ms"], 3)
    print(f"\n=== Hardware Latency Profile ({prof['device_name']}) ===")
    print(json.dumps(prof, indent=2))
    return prof


def main():
    parser = argparse.ArgumentParser(description="Evaluate Step 2 SecureDSCV2")
    parser.add_argument("--model_path", type=str, default="results/step2/securedsc_v2_best.pt")
    parser.add_argument("--keygen_ckpt", type=str, default="results/csi_keygen_v2_refined.pt")
    parser.add_argument("--cache_path", type=str, default="europarl_cache_seqlen20.pt")
    parser.add_argument("--tokenizer_path", type=str, default="")
    parser.add_argument("--out_json", type=str, default="results/step2/eval_securedsc_v2_results.json")
    parser.add_argument("--num_sentences", type=int, default=200)
    parser.add_argument("--snr_range", type=float, nargs="+", default=[0, 3, 6, 9, 12, 15])
    parser.add_argument("--profile_gpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Eval] Device: {device}")

    tokenizer, tok_src = load_bert_tokenizer(args.tokenizer_path)
    if tokenizer is None:
        raise RuntimeError("Could not load bert-base-uncased tokenizer. Turn Kaggle/Colab Internet ON or bundle ./tokenizer.")
    print(f"[Eval] Tokenizer loaded from {tok_src}")
    srcs = load_eval_split_tokens(cache_path=args.cache_path, num_sentences=args.num_sentences)

    model = SecureDSCV2(vocab_size=tokenizer.vocab_size).to(device)
    mpath = args.model_path if os.path.isabs(args.model_path) else os.path.join(ROOT_DIR, args.model_path)
    model.load_state_dict(torch.load(mpath, map_location=device, weights_only=True))
    model.eval()
    print(f"[Eval] Loaded SecureDSCV2 <- {mpath}")

    kg128 = None
    kpath = args.keygen_ckpt if os.path.isabs(args.keygen_ckpt) else os.path.join(ROOT_DIR, args.keygen_ckpt)
    if os.path.exists(kpath):
        kg_bundle = torch.load(kpath, map_location="cpu", weights_only=True)
        if "kg_odd_128" in kg_bundle:
            kg128 = CSIKeyGeneratorV2Odd(64, 256, 128, quantize=True)
            kg128.load_state_dict(kg_bundle["kg_odd_128"])
            kg128.eval()
            print(f"[Eval] Loaded kg_odd_128 <- {kpath}")

    modes = ["zero_comm"] + (["bch_1probe", "bch_2probe"] if kg128 is not None else [])
    results = {"model_path": mpath, "device": str(device), "snr_sweeps": {}}
    for mode in modes:
        results["snr_sweeps"][mode] = eval_mode_snr_sweep(model, kg128, mode, srcs, tokenizer, args.snr_range, device)

    results["correlated_eve_12db"] = eval_correlated_eve_stress(model, kg128, srcs, tokenizer, device, snr_db=12.0)
    results["checkpoint_keygen_nist_12db"] = eval_checkpoint_keygen_nist(model, device)

    if args.profile_gpu:
        results["latency_profile"] = profile_device_latency(model, device)

    out_path = args.out_json if os.path.isabs(args.out_json) else os.path.join(ROOT_DIR, args.out_json)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Done] Saved -> {out_path}")


if __name__ == "__main__":
    main()
