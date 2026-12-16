"""
Evaluation Script for Model A (Base Baseline)
"""
import math
import torch
import json
import argparse
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from collections import Counter

from evaluate import EuroParlEvalDataset, ngram_counts, bleu_n, bleu_score
from model_A import SecureDSC_A

def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Eval] Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    args.vocab_size = tokenizer.vocab_size
    sos_token = tokenizer.cls_token_id

    eval_dataset = EuroParlEvalDataset(
        tokenizer, seq_len=args.seq_len, size=args.num_sentences
    )
    eval_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False)

    model = SecureDSC_A(
        vocab_size  = args.vocab_size,
        d_model     = 128,
        channel_dim = 16,
        key_dim     = 64,
        nhead       = 8,
        num_layers  = 4
    ).to(device)

    if args.model_path:
        state = torch.load(args.model_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"[Eval] Loaded model from {args.model_path}")

    model.eval()

    snr_list = args.snr_range
    results = {"snr": snr_list, "bob": {}, "eve": {}}
    for n in range(1, 5):
        results["bob"][n] = []
        results["eve"][n] = []

    print(f"\n{'SNR':>5}  {'Bob-1g':>7}  {'Bob-4g':>7}  {'Eve-1g':>7}  {'Eve-4g':>7}")
    print("-" * 45)

    with torch.no_grad():
        for snr_db in snr_list:
            bob_bleu_all = {n: [] for n in range(1, 5)}
            eve_bleu_all = {n: [] for n in range(1, 5)}

            for src, raw_text in eval_loader:
                src = src.to(device)
                B = src.size(0)

                # Perfect pre-shared keys for Model A
                key_ab  = torch.sign(torch.randn(B, 64, device=device))
                key_eve = torch.sign(torch.randn(B, 64, device=device))

                y_bob, y_eve = model.forward_alice(src, key_ab, snr_db=snr_db)

                bob_tokens = model.autoregressive_decode(
                    y_bob, key_ab, max_len=args.seq_len, sos_token=sos_token
                )

                eve_tokens = model.autoregressive_decode_eve(
                    y_eve, key_eve, max_len=args.seq_len, sos_token=sos_token
                )

                ref_words = tokenizer.convert_ids_to_tokens(src[0].tolist())
                bob_words = tokenizer.convert_ids_to_tokens(bob_tokens[0].tolist())
                eve_words = tokenizer.convert_ids_to_tokens(eve_tokens[0].tolist())

                special = {'[PAD]', '[CLS]', '[SEP]'}
                ref_words = [w for w in ref_words if w not in special]
                bob_words = [w for w in bob_words if w not in special]
                eve_words = [w for w in eve_words if w not in special]

                if len(ref_words) == 0:
                    continue

                b_scores = bleu_score(bob_words, ref_words)
                e_scores = bleu_score(eve_words, ref_words)

                for n in range(1, 5):
                    bob_bleu_all[n].append(b_scores[n])
                    eve_bleu_all[n].append(e_scores[n])

            bob_avg = {n: sum(v)/max(len(v),1) for n, v in bob_bleu_all.items()}
            eve_avg = {n: sum(v)/max(len(v),1) for n, v in eve_bleu_all.items()}

            for n in range(1, 5):
                results["bob"][n].append(round(bob_avg[n], 4))
                results["eve"][n].append(round(eve_avg[n], 4))

            print(f"{snr_db:>5}  {bob_avg[1]:>7.4f}  {bob_avg[4]:>7.4f}  "
                  f"{eve_avg[1]:>7.4f}  {eve_avg[4]:>7.4f}")

    with open("eval_results_A.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path",   type=str,   default="securedsc_model_A.pt")
    parser.add_argument("--seq_len",      type=int,   default=20)
    parser.add_argument("--num_sentences",type=int,   default=200)
    parser.add_argument("--snr_range",    type=float, nargs="+", default=[0, 3, 6, 9, 12, 15])
    args = parser.parse_args()
    evaluate(args)
