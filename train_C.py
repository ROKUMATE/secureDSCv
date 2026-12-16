"""
Training Script for Model C
===========================
Trains SecureDSC with random pre-shared keys but enables the Adaptive Lambda Scheduler.
"""

import os
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from train import EuroParlDataset
from model_C import SecureDSC_C

def cross_entropy_loss(logits, targets):
    B, L, V = logits.shape
    return nn.NLLLoss(ignore_index=0)(
        logits.reshape(B * L, V),
        targets.reshape(B * L)
    )

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    args.vocab_size = tokenizer.vocab_size

    dataset = EuroParlDataset(seq_len=args.seq_len, cache_path="europarl_cache_seqlen20.pt")
    train_size = int(0.9 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, _ = torch.utils.data.random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=4, pin_memory=True, prefetch_factor=2, persistent_workers=True
    )

    model = SecureDSC_C(
        vocab_size   = args.vocab_size,
        d_model      = 128,
        channel_dim  = 16,
        key_dim      = 64,
        nhead        = 8,
        num_layers   = 4
    ).to(device)

    alice_bob_params = [p for n, p in model.named_parameters() if not n.startswith("eve_")]
    eve_params = [p for n, p in model.named_parameters() if n.startswith("eve_")]
    
    opt_ab  = optim.Adam(alice_bob_params, lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    opt_eve = optim.Adam(eve_params, lr=args.lr, betas=(0.9, 0.98), eps=1e-9)

    history = {"loss_bob": [], "loss_eve": [], "lambda": []}
    start_epoch = 1

    if os.path.exists("checkpoint_model_C.pt"):
        print("[Train] Resuming from checkpoint_model_C.pt...")
        checkpoint = torch.load("checkpoint_model_C.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        opt_ab.load_state_dict(checkpoint['opt_ab_state_dict'])
        opt_eve.load_state_dict(checkpoint['opt_eve_state_dict'])
        model.lambda_sched = checkpoint['lambda_sched']
        history = checkpoint['history']
        start_epoch = checkpoint['epoch'] + 1
        for pg in opt_ab.param_groups: pg['lr'] = args.lr
        for pg in opt_eve.param_groups: pg['lr'] = args.lr

    print("\n[Train] Starting training loop for Model C (Adaptive Lambda) ...\n")
    print(f"{'Epoch':>6}  {'L_Bob':>8}  {'L_Eve':>8}  {'lam':>6}")
    print("-" * 38)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        epoch_loss_bob = 0.0
        epoch_loss_eve = 0.0
        num_batches    = 0

        for batch_idx, (src, tgt) in enumerate(loader):
            src = src.to(device)
            tgt = tgt.to(device)
            B   = src.size(0)

            # Generate random keys
            key_ab  = torch.sign(torch.randn(B, 64, device=device))
            key_eve = torch.sign(torch.randn(B, 64, device=device))

            phase = batch_idx % 4

            if phase == 0:
                opt_ab.zero_grad()
                sem_feat = model.sem_encoder(src)
                sem_out  = model.sem_decoder(sem_feat, tgt[:, :-1])
                loss     = cross_entropy_loss(sem_out, tgt[:, 1:])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(alice_bob_params, max_norm=1.0)
                opt_ab.step()

            elif phase == 1:
                opt_ab.zero_grad()
                key_emb_ab = model._key_embedding(key_ab)
                feat     = model.sem_encoder(src)
                cipher   = model.encryptor(feat, key_emb_ab)
                dec_feat = model.decryptor(cipher, key_emb_ab, cipher)
                loss     = cross_entropy_loss(
                    model.sem_decoder(dec_feat, tgt[:, :-1]), tgt[:, 1:]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(alice_bob_params, max_norm=1.0)
                opt_ab.step()

            elif phase == 2:
                opt_ab.zero_grad()
                bob_log, eve_log = model(src, tgt[:, :-1], key_ab, key_eve, snr_db=args.snr)
                l_bob    = cross_entropy_loss(bob_log, tgt[:, 1:])
                l_eve    = cross_entropy_loss(eve_log, tgt[:, 1:])
                l_joint  = model.lambda_sched.joint_loss(l_bob, l_eve)
                l_joint.backward()
                torch.nn.utils.clip_grad_norm_(alice_bob_params, max_norm=1.0)
                opt_ab.step()
                epoch_loss_bob += l_bob.item()
                epoch_loss_eve += l_eve.item()
                num_batches += 1

            elif phase == 3:
                opt_eve.zero_grad()
                _, y_bar = model.forward_alice(src, key_ab, snr_db=args.snr)
                eve_log  = model.forward_eve(y_bar, tgt[:, :-1], key_eve)
                l_eve_ind = cross_entropy_loss(eve_log, tgt[:, 1:])
                l_eve_ind.backward()
                torch.nn.utils.clip_grad_norm_(eve_params, max_norm=1.0)
                opt_eve.step()

        avg_bob = epoch_loss_bob / max(1, num_batches)
        avg_eve = epoch_loss_eve / max(1, num_batches)
        current_lambda = model.lambda_sched.step(avg_bob, avg_eve)
        
        history["loss_bob"].append(avg_bob)
        history["loss_eve"].append(avg_eve)
        history["lambda"].append(current_lambda)

        print(f"{epoch:>6}  {avg_bob:>8.4f}  {avg_eve:>8.4f}  {current_lambda:>6.2f}")

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'opt_ab_state_dict': opt_ab.state_dict(),
            'opt_eve_state_dict': opt_eve.state_dict(),
            'lambda_sched': model.lambda_sched,
            'history': history
        }, "checkpoint_model_C.pt")

    torch.save(model.state_dict(), "securedsc_model_C.pt")
    with open("training_history_C.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\n[Done] Model saved -> securedsc_model_C.pt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--snr", type=float, default=12.0)
    args = parser.parse_args()
    train(args)
