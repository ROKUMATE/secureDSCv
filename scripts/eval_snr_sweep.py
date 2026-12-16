"""
Verified Multi-SNR Evaluation Sweep on Saved Checkpoints (Path 1)
=================================================================
Evaluates saved checkpoints (Model A, B, C, D) across SNRs [0, 3, 6, 9, 12, 15] dB
under true greedy autoregressive decoding on the exact 200-sentence Europarl test split
(seed=42), without overwriting any original JSON files.

Implementation notes:
  - Loads token IDs directly from europarl_cache_seqlen20.pt with seed=42 (verified
    bit-identical to EuroParlEvalDataset in evaluate.py).
  - Runs forward_alice with batch_size=1 so WirelessChannel signal power matches
    evaluate.py per sentence, and runs batched autoregressive_decode /
    autoregressive_decode_eve (verified bit-identical to B=1).
  - Reports BOTH evaluate.py's per-n-gram BLEU (BP * p_n) AND standard cumulative
    BLEU-4 (Eq. 16: BP * exp(mean(log p_1..4))).

Run from repo root:
    python scripts/eval_snr_sweep.py
"""

import json
import math
import os
import sys
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
from transformers import AutoTokenizer

from evaluate import bleu_n, bleu_score
from model import CSIKeyGenerator, SecureDSC
from model_A import SecureDSC_A
from model_C import SecureDSC_C


def cumulative_bleu4(hypothesis, reference):
    """Standard geometric-mean BLEU-4 as written in paper Eq. (16)."""
    bp = min(1.0, math.exp(1.0 - len(reference) / max(1, len(hypothesis))))
    log_sum = 0.0
    for n in range(1, 5):
        p_n = bleu_n(hypothesis, reference, n)
        log_sum += 0.25 * math.log(max(p_n, 1e-10))
    return bp * math.exp(log_sum)


def load_test_tokens(seq_len=20, num_sentences=200):
    cache_path = os.path.join(ROOT_DIR, f"europarl_cache_seqlen{seq_len}.pt")
    all_ids = torch.load(cache_path, map_location="cpu", weights_only=True)
    train_size = int(0.9 * len(all_ids))
    test_size = len(all_ids) - train_size
    _, test_subset = torch.utils.data.random_split(
        range(len(all_ids)),
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )
    eval_indices = test_subset.indices[:num_sentences]
    return all_ids[eval_indices]


def evaluate_model_sweep(
    model_name,
    model,
    uses_csi,
    srcs,
    tokenizer,
    snr_list,
    decode_batch_size=100,
    seed=42,
    device="cpu",
):
    model.eval()
    sos_token = tokenizer.cls_token_id
    special = {"[PAD]", "[CLS]", "[SEP]"}
    n_sents = srcs.size(0)

    ref_words_list = []
    for i in range(n_sents):
        rw = [w for w in tokenizer.convert_ids_to_tokens(srcs[i].tolist()) if w not in special]
        ref_words_list.append(rw)

    results = {
        "model_name": model_name,
        "uses_csi": uses_csi,
        "num_sentences": n_sents,
        "seq_len": int(srcs.size(1)),
        "seed": seed,
        "snr": snr_list,
        "bob": {str(n): [] for n in range(1, 5)},
        "eve": {str(n): [] for n in range(1, 5)},
        "cumulative_bleu4": {"bob": [], "eve": []},
    }
    if uses_csi:
        results["csi_key_agreement_eval_sentences"] = {
            "bit_agreement_pct": [],
            "exact_64bit_kar_pct": [],
        }

    print(f"\n=== Evaluating {model_name} ({n_sents} sentences, AR decode batch={decode_batch_size}) ===")
    print(f"{'SNR':>5}  {'Bob-1g':>7}  {'Bob-4g':>7}  {'Bob-C4':>7}  {'Eve-1g':>7}  {'Eve-4g':>7}  {'Eve-C4':>7}  {'Time':>6}")
    print("-" * 68)

    with torch.no_grad():
        for snr_db in snr_list:
            t0 = time.perf_counter()
            torch.manual_seed(seed + int(snr_db) * 1000)

            y_bobs, y_eves = [], []
            h_bs = []
            key_eves = []
            key_bs_random = []
            bit_agrees, exact_agrees = [], []

            for i in range(n_sents):
                s = srcs[i : i + 1].to(device)
                if uses_csi:
                    h_a, h_b, _ = CSIKeyGenerator.simulate_csi(
                        1, csi_dim=64, snr_db=snr_db, device=device
                    )
                    yb, ye, _ = model.forward_alice(s, h_a, snr_db=snr_db)
                    qa = (model.csi_key_gen(h_a) > 0).float()
                    qb = (model.csi_key_gen(h_b) > 0).float()
                    bit_agrees.append(float((qa == qb).float().mean().item()))
                    exact_agrees.append(float((qa == qb).all(dim=-1).float().item()))
                    h_bs.append(h_b)
                else:
                    k_ab = torch.sign(torch.randn(1, 64, device=device))
                    k_eve = torch.sign(torch.randn(1, 64, device=device))
                    yb, ye = model.forward_alice(s, k_ab, snr_db=snr_db)
                    key_bs_random.append(k_ab)
                    key_eves.append(k_eve)
                y_bobs.append(yb)
                y_eves.append(ye)

            y_bob_all = torch.cat(y_bobs, dim=0)
            y_eve_all = torch.cat(y_eves, dim=0)

            bob_toks_all, eve_toks_all = [], []
            for start in range(0, n_sents, decode_batch_size):
                end = min(start + decode_batch_size, n_sents)
                if uses_csi:
                    hb_batch = torch.cat(h_bs[start:end], dim=0)
                    bt = model.autoregressive_decode(
                        y_bob_all[start:end], hb_batch, max_len=srcs.size(1), sos_token=sos_token
                    )
                    et = model.autoregressive_decode_eve(
                        y_eve_all[start:end], max_len=srcs.size(1), sos_token=sos_token
                    )
                else:
                    kb_batch = torch.cat(key_bs_random[start:end], dim=0)
                    ke_batch = torch.cat(key_eves[start:end], dim=0)
                    bt = model.autoregressive_decode(
                        y_bob_all[start:end], kb_batch, max_len=srcs.size(1), sos_token=sos_token
                    )
                    et = model.autoregressive_decode_eve(
                        y_eve_all[start:end], ke_batch, max_len=srcs.size(1), sos_token=sos_token
                    )
                bob_toks_all.append(bt)
                eve_toks_all.append(et)

            bob_toks = torch.cat(bob_toks_all, dim=0).cpu()
            eve_toks = torch.cat(eve_toks_all, dim=0).cpu()

            bob_bleu = {n: [] for n in range(1, 5)}
            eve_bleu = {n: [] for n in range(1, 5)}
            bob_c4, eve_c4 = [], []

            for i in range(n_sents):
                ref_w = ref_words_list[i]
                if not ref_w:
                    continue
                bob_w = [w for w in tokenizer.convert_ids_to_tokens(bob_toks[i].tolist()) if w not in special]
                eve_w = [w for w in tokenizer.convert_ids_to_tokens(eve_toks[i].tolist()) if w not in special]
                bs = bleu_score(bob_w, ref_w)
                es = bleu_score(eve_w, ref_w)
                for n in range(1, 5):
                    bob_bleu[n].append(bs[n])
                    eve_bleu[n].append(es[n])
                bob_c4.append(cumulative_bleu4(bob_w, ref_w))
                eve_c4.append(cumulative_bleu4(eve_w, ref_w))

            for n in range(1, 5):
                results["bob"][str(n)].append(round(sum(bob_bleu[n]) / len(bob_bleu[n]), 4))
                results["eve"][str(n)].append(round(sum(eve_bleu[n]) / len(eve_bleu[n]), 4))
            bc4_avg = round(sum(bob_c4) / len(bob_c4), 4)
            ec4_avg = round(sum(eve_c4) / len(eve_c4), 4)
            results["cumulative_bleu4"]["bob"].append(bc4_avg)
            results["cumulative_bleu4"]["eve"].append(ec4_avg)

            if uses_csi:
                results["csi_key_agreement_eval_sentences"]["bit_agreement_pct"].append(
                    round(sum(bit_agrees) / len(bit_agrees) * 100.0, 2)
                )
                results["csi_key_agreement_eval_sentences"]["exact_64bit_kar_pct"].append(
                    round(sum(exact_agrees) / len(exact_agrees) * 100.0, 2)
                )

            dt = time.perf_counter() - t0
            print(
                f"{snr_db:>5}  {results['bob']['1'][-1]:>7.4f}  {results['bob']['4'][-1]:>7.4f}  "
                f"{bc4_avg:>7.4f}  {results['eve']['1'][-1]:>7.4f}  {results['eve']['4'][-1]:>7.4f}  "
                f"{ec4_avg:>7.4f}  {dt:>5.1f}s"
            )

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", local_files_only=True)
    vocab_size = tokenizer.vocab_size
    srcs = load_test_tokens(seq_len=20, num_sentences=200)
    snr_list = [0, 3, 6, 9, 12, 15]

    results_dir = os.path.join(ROOT_DIR, "results")
    os.makedirs(results_dir, exist_ok=True)

    configs = [
        ("Model_D", SecureDSC, "securedsc_enhanced.pt", True, "eval_results_D_verified.json"),
        ("Model_B", SecureDSC, "securedsc_model_B.pt", True, "eval_results_B_verified.json"),
        ("Model_C", SecureDSC_C, "securedsc_model_C.pt", False, "eval_results_C_verified.json"),
        ("Model_A", SecureDSC_A, "securedsc_model_A.pt", False, "eval_results_A_verified.json"),
    ]

    ablation_12db = {}
    for name, cls, ckpt_fn, uses_csi, out_fn in configs:
        m = cls(vocab_size=vocab_size).to(device)
        m.load_state_dict(torch.load(os.path.join(ROOT_DIR, ckpt_fn), map_location=device, weights_only=True))
        res = evaluate_model_sweep(
            name, m, uses_csi, srcs, tokenizer, snr_list, decode_batch_size=100, seed=42, device=device
        )
        res["checkpoint_file"] = ckpt_fn
        with open(os.path.join(results_dir, out_fn), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        idx_12 = snr_list.index(12)
        ablation_12db[name] = {
            "checkpoint": ckpt_fn,
            "Bob_1g": res["bob"]["1"][idx_12],
            "Bob_4g": res["bob"]["4"][idx_12],
            "Bob_Cumul4g": res["cumulative_bleu4"]["bob"][idx_12],
            "Eve_1g": res["eve"]["1"][idx_12],
            "Eve_4g": res["eve"]["4"][idx_12],
            "Eve_Cumul4g": res["cumulative_bleu4"]["eve"][idx_12],
        }

    with open(os.path.join(results_dir, "ablation_12db_verified.json"), "w", encoding="utf-8") as f:
        json.dump(ablation_12db, f, indent=2)
    print("\n[Done] All verified multi-SNR and 12 dB ablation evaluations saved under results/.")


if __name__ == "__main__":
    main()
