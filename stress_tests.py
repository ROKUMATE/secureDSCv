"""
Stress Tests (Experiments 2.4 and 2.5)
======================================
Exp 2.4: Doppler / Time-Gap Reciprocity Stress Test
Exp 2.5: Correlated-Eve Sensitivity Analysis
"""
import torch
import json
import argparse
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from evaluate import EuroParlEvalDataset, bleu_score
from model import SecureDSC, CSIKeyGenerator

def sim_doppler_csi(B, csi_dim, snr_db, rho_t, device):
    h_true_A = (torch.randn(B, csi_dim, device=device) + 1j * torch.randn(B, csi_dim, device=device))
    w = (torch.randn(B, csi_dim, device=device) + 1j * torch.randn(B, csi_dim, device=device))
    
    h_true_B = rho_t * h_true_A + torch.sqrt(torch.tensor(1.0 - rho_t**2, device=device)) * w
    
    snr_linear = 10 ** (snr_db / 10)
    noise_std = 1.0 / torch.sqrt(torch.tensor(snr_linear, device=device))
    
    n_a = noise_std * (torch.randn(B, csi_dim, device=device) + 1j * torch.randn(B, csi_dim, device=device))
    n_b = noise_std * (torch.randn(B, csi_dim, device=device) + 1j * torch.randn(B, csi_dim, device=device))
    
    h_A = h_true_A + n_a
    h_B = h_true_B + n_b
    return h_A, h_B


def sim_correlated_eve_csi(B, csi_dim, snr_db, rho_s, device):
    h_true = (torch.randn(B, csi_dim, device=device) + 1j * torch.randn(B, csi_dim, device=device))
    w_E = (torch.randn(B, csi_dim, device=device) + 1j * torch.randn(B, csi_dim, device=device))
    
    h_true_E = rho_s * h_true + torch.sqrt(torch.tensor(1.0 - rho_s**2, device=device)) * w_E
    
    snr_linear = 10 ** (snr_db / 10)
    noise_std = 1.0 / torch.sqrt(torch.tensor(snr_linear, device=device))
    
    n_a = noise_std * (torch.randn(B, csi_dim, device=device) + 1j * torch.randn(B, csi_dim, device=device))
    n_b = noise_std * (torch.randn(B, csi_dim, device=device) + 1j * torch.randn(B, csi_dim, device=device))
    n_e = noise_std * (torch.randn(B, csi_dim, device=device) + 1j * torch.randn(B, csi_dim, device=device))
    
    h_A = h_true + n_a
    h_B = h_true + n_b
    h_E = h_true_E + n_e
    return h_A, h_B, h_E


def decode_eve_correlated(model, y_received, h_E, max_len, sos_token):
    """
    Custom Eve decoding loop that uses her correlated CSI key
    instead of a random guess.
    """
    device = y_received.device
    B = y_received.size(0)
    
    # Eve generates a key from her correlated channel!
    k_e = model.csi_key_gen(h_E)
    rnd_emb = model._key_embedding(k_e)
    
    feat = model.eve_ch_dec(y_received)
    memory = model.eve_decryptor(feat, rnd_emb, feat)
    
    generated = torch.full((B, 1), sos_token, dtype=torch.long, device=device)
    for _ in range(max_len - 1):
        logits = model.eve_sem_dec(memory, generated)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
    return generated


def run_stress_tests():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stress] Device: {device}")
    
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = SecureDSC(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load("securedsc_enhanced.pt", map_location=device, weights_only=True))
    model.eval()

    # -------------------------------------------------------------------------
    # EXPERIMENT 2.4: DOPPLER / TIME-GAP RECIPROCITY
    # -------------------------------------------------------------------------
    print("\n========================================================")
    print("  Exp 2.4: Doppler Mobility / Time-Gap Stress Test")
    print("========================================================")
    
    rho_t_list = [1.0, 0.99, 0.95, 0.90, 0.85, 0.80, 0.70]
    snr_db = 12.0
    num_trials = 1000
    B = 64
    
    print(f"{'Time Corr (rho_t)':>18}  |  {'Key Agreement Rate (%)':>22}")
    print("-" * 45)
    
    doppler_results = {}
    with torch.no_grad():
        for rho_t in rho_t_list:
            total_agree = 0
            for _ in range(num_trials // B + 1):
                h_a, h_b = sim_doppler_csi(B, 64, snr_db, rho_t, device)
                k_a = model.csi_key_gen(h_a)
                k_b = model.csi_key_gen(h_b)
                
                # Quantize
                q_a = (k_a > 0).float()
                q_b = (k_b > 0).float()
                agree = (q_a == q_b).float().mean().item()
                total_agree += agree
                
            avg_agree = total_agree / (num_trials // B + 1)
            doppler_results[rho_t] = avg_agree * 100
            print(f"{rho_t:>18.2f}  |  {avg_agree*100:>20.2f}%")


    # -------------------------------------------------------------------------
    # EXPERIMENT 2.5: CORRELATED EVE
    # -------------------------------------------------------------------------
    print("\n========================================================")
    print("  Exp 2.5: Correlated Eve Sensitivity (100 sentences)")
    print("========================================================")
    
    rho_s_list = [0.0, 0.25, 0.50, 0.75, 0.90, 0.99]
    eval_dataset = EuroParlEvalDataset(tokenizer, seq_len=20, size=100)
    eval_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False)
    sos_token = tokenizer.cls_token_id
    
    print(f"{'Spatial Corr (rho_s)':>20}  |  {'Eve 1-gram':>10}  |  {'Eve 4-gram':>10}")
    print("-" * 55)
    
    eve_results = {}
    with torch.no_grad():
        for rho_s in rho_s_list:
            bleu_1_all = []
            bleu_4_all = []
            
            for src, _ in eval_loader:
                src = src.to(device)
                B_size = src.size(0)
                
                h_a, h_b, h_e = sim_correlated_eve_csi(B_size, 64, snr_db, rho_s, device)
                
                _, y_eve, _ = model.forward_alice(src, h_a, snr_db=snr_db)
                
                eve_tokens = decode_eve_correlated(model, y_eve, h_e, max_len=20, sos_token=sos_token)
                
                ref_words = tokenizer.convert_ids_to_tokens(src[0].tolist())
                eve_words = tokenizer.convert_ids_to_tokens(eve_tokens[0].tolist())
                
                special = {'[PAD]', '[CLS]', '[SEP]'}
                ref_words = [w for w in ref_words if w not in special]
                eve_words = [w for w in eve_words if w not in special]
                
                if not ref_words:
                    continue
                    
                e_scores = bleu_score(eve_words, ref_words)
                bleu_1_all.append(e_scores[1])
                bleu_4_all.append(e_scores[4])
                
            avg_b1 = sum(bleu_1_all) / max(len(bleu_1_all), 1)
            avg_b4 = sum(bleu_4_all) / max(len(bleu_4_all), 1)
            
            eve_results[rho_s] = {"1g": avg_b1 * 100, "4g": avg_b4 * 100}
            print(f"{rho_s:>20.2f}  |  {avg_b1*100:>9.2f}%  |  {avg_b4*100:>9.2f}%")

    with open("stress_tests_results.json", "w") as f:
        json.dump({"doppler": doppler_results, "eve": eve_results}, f, indent=2)

    print("\n[Done] Saved to stress_tests_results.json")


if __name__ == "__main__":
    run_stress_tests()
