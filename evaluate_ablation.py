"""
Ablation Study Evaluation Script
================================
Calculates 1-gram and 4-gram BLEU scores for Models A, B, C, and D at 12 dB SNR.
"""
import math
import torch
import json
from collections import Counter
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from evaluate import EuroParlEvalDataset, bleu_score
from model_A import SecureDSC_A
from model_C import SecureDSC_C
from model import SecureDSC, CSIKeyGenerator

def run_ablation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Ablation] Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    vocab_size = tokenizer.vocab_size
    sos_token = tokenizer.cls_token_id

    # Use 200 sentences at 12dB for a direct ablation comparison
    num_sentences = 200
    snr_db = 12.0
    
    eval_dataset = EuroParlEvalDataset(tokenizer, seq_len=20, size=num_sentences)
    eval_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False)
    
    # ---------------------------------------------------------
    # 1. LOAD ALL MODELS
    # ---------------------------------------------------------
    print("[Ablation] Loading all models into memory...")
    
    # Model A: Base Baseline (SecureDSC_A)
    model_A = SecureDSC_A(vocab_size=vocab_size).to(device)
    model_A.load_state_dict(torch.load("securedsc_model_A.pt", map_location=device, weights_only=True))
    model_A.eval()

    # Model B: CSI + Fixed Lam (SecureDSC)
    model_B = SecureDSC(vocab_size=vocab_size).to(device)
    model_B.load_state_dict(torch.load("securedsc_model_B.pt", map_location=device, weights_only=True))
    model_B.eval()

    # Model C: Random + Adaptive Lam (SecureDSC_C)
    model_C = SecureDSC_C(vocab_size=vocab_size).to(device)
    model_C.load_state_dict(torch.load("securedsc_model_C.pt", map_location=device, weights_only=True))
    model_C.eval()

    # Model D: Full System (SecureDSC)
    model_D = SecureDSC(vocab_size=vocab_size).to(device)
    model_D.load_state_dict(torch.load("securedsc_enhanced.pt", map_location=device, weights_only=True))
    model_D.eval()

    # ---------------------------------------------------------
    # 2. EVALUATION LOOP
    # ---------------------------------------------------------
    results = {
        "A": {"bob": {1: [], 4: []}, "eve": {1: [], 4: []}},
        "B": {"bob": {1: [], 4: []}, "eve": {1: [], 4: []}},
        "C": {"bob": {1: [], 4: []}, "eve": {1: [], 4: []}},
        "D": {"bob": {1: [], 4: []}, "eve": {1: [], 4: []}}
    }

    print(f"\n[Ablation] Evaluating {num_sentences} sentences at {snr_db} dB SNR...")

    with torch.no_grad():
        for i, (src, _) in enumerate(eval_loader):
            src = src.to(device)
            B = src.size(0)
            
            ref_words = tokenizer.convert_ids_to_tokens(src[0].tolist())
            special = {'[PAD]', '[CLS]', '[SEP]'}
            ref_words = [w for w in ref_words if w not in special]
            if not ref_words:
                continue

            # --- Common Setup ---
            # Random keys for Models A & C
            key_ab = torch.sign(torch.randn(B, 64, device=device))
            key_eve = torch.sign(torch.randn(B, 64, device=device))
            
            # CSI estimates for Models B & D
            h_a, h_b, _ = CSIKeyGenerator.simulate_csi(B, csi_dim=64, snr_db=snr_db, device=device)

            # --- Evaluate Model A ---
            y_bob_A, y_eve_A = model_A.forward_alice(src, key_ab, snr_db=snr_db)
            bob_A = model_A.autoregressive_decode(y_bob_A, key_ab, max_len=20, sos_token=sos_token)
            eve_A = model_A.autoregressive_decode_eve(y_eve_A, key_eve, max_len=20, sos_token=sos_token)

            # --- Evaluate Model B ---
            y_bob_B, y_eve_B, _ = model_B.forward_alice(src, h_a, snr_db=snr_db)
            bob_B = model_B.autoregressive_decode(y_bob_B, h_b, max_len=20, sos_token=sos_token)
            eve_B = model_B.autoregressive_decode_eve(y_eve_B, max_len=20, sos_token=sos_token)

            # --- Evaluate Model C ---
            y_bob_C, y_eve_C = model_C.forward_alice(src, key_ab, snr_db=snr_db)
            bob_C = model_C.autoregressive_decode(y_bob_C, key_ab, max_len=20, sos_token=sos_token)
            eve_C = model_C.autoregressive_decode_eve(y_eve_C, key_eve, max_len=20, sos_token=sos_token)

            # --- Evaluate Model D ---
            y_bob_D, y_eve_D, _ = model_D.forward_alice(src, h_a, snr_db=snr_db)
            bob_D = model_D.autoregressive_decode(y_bob_D, h_b, max_len=20, sos_token=sos_token)
            eve_D = model_D.autoregressive_decode_eve(y_eve_D, max_len=20, sos_token=sos_token)

            # --- Calculate BLEU ---
            def get_scores(tokens):
                words = tokenizer.convert_ids_to_tokens(tokens[0].tolist())
                words = [w for w in words if w not in special]
                return bleu_score(words, ref_words)

            scores_A_bob = get_scores(bob_A); scores_A_eve = get_scores(eve_A)
            scores_B_bob = get_scores(bob_B); scores_B_eve = get_scores(eve_B)
            scores_C_bob = get_scores(bob_C); scores_C_eve = get_scores(eve_C)
            scores_D_bob = get_scores(bob_D); scores_D_eve = get_scores(eve_D)

            results["A"]["bob"][1].append(scores_A_bob[1]); results["A"]["bob"][4].append(scores_A_bob[4])
            results["A"]["eve"][1].append(scores_A_eve[1]); results["A"]["eve"][4].append(scores_A_eve[4])
            
            results["B"]["bob"][1].append(scores_B_bob[1]); results["B"]["bob"][4].append(scores_B_bob[4])
            results["B"]["eve"][1].append(scores_B_eve[1]); results["B"]["eve"][4].append(scores_B_eve[4])
            
            results["C"]["bob"][1].append(scores_C_bob[1]); results["C"]["bob"][4].append(scores_C_bob[4])
            results["C"]["eve"][1].append(scores_C_eve[1]); results["C"]["eve"][4].append(scores_C_eve[4])
            
            results["D"]["bob"][1].append(scores_D_bob[1]); results["D"]["bob"][4].append(scores_D_bob[4])
            results["D"]["eve"][1].append(scores_D_eve[1]); results["D"]["eve"][4].append(scores_D_eve[4])

            if (i+1) % 50 == 0:
                print(f"  ... Decoded {i+1}/200 sentences")

    # ---------------------------------------------------------
    # 3. PRINT REPORT
    # ---------------------------------------------------------
    def avg(lst): return sum(lst) / max(len(lst), 1)

    print("\n========================================================")
    print("      ABLATION STUDY RESULTS (12 dB SNR)                ")
    print("========================================================")
    print("Model | Keys   | Lambda   | Bob-1g | Bob-4g | Eve-1g | Eve-4g")
    print("-" * 65)

    final_json = {}
    for mod, desc in [("A", "Random | Fixed    "), 
                      ("B", "CSI    | Fixed    "), 
                      ("C", "Random | Adaptive "), 
                      ("D", "CSI    | Adaptive ")]:
        b1 = avg(results[mod]["bob"][1])
        b4 = avg(results[mod]["bob"][4])
        e1 = avg(results[mod]["eve"][1])
        e4 = avg(results[mod]["eve"][4])
        
        final_json[mod] = {"Bob_1g": b1, "Bob_4g": b4, "Eve_1g": e1, "Eve_4g": e4}
        print(f"  {mod}   | {desc} | {b1*100:>5.1f}% | {b4*100:>5.1f}% | {e1*100:>5.1f}% | {e4*100:>5.1f}%")

    with open("ablation_results.json", "w") as f:
        json.dump(final_json, f, indent=2)

    print("\n[Done] Saved to ablation_results.json")

if __name__ == "__main__":
    run_ablation()
