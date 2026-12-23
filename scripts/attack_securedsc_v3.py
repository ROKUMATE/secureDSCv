"""
Attacks on a trained SecureDSCV3 whose weights are public (the key is the only secret).

  --part keysearch : (a) known plaintext: recover a working key from one known sentence, then read the
                         next message, with a reused key and with a per-message derived key
                     (b) ciphertext only: search for a key using intercepted symbols alone
  --part eve       : fresh Eves trained for long on the frozen system, plus a no-signal control
"""

import argparse
import json
import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch

from model import ChannelDecoder, SemanticDecoder
from scripts.eval_securedsc_v3 import compute_sentence_metrics, random_keys, summarize_with_ci
from scripts.model_v2 import load_bert_tokenizer
from scripts.model_v3 import SecureDSCV3
from scripts.train_securedsc_v2 import cross_entropy_loss, make_autocast, make_grad_scaler, resolve_amp_dtype
from scripts.v3_common import derive_message_key, eval_test_split, strip_after_sep


def alice_symbols(model, tokens, key):
    """Noise-free symbols Alice would send for `tokens` under `key` (computable from public weights)."""
    s = model.ch_encoder(model.encryptor(model.sem_encoder(tokens), key, model._key_embedding(key)))
    return s if model.sym_rot is None else model.sym_rot(s, key, 1.0)


def bob_c4(model, y, key, ref, tok):
    pred = model.autoregressive_decode_with_key(y, key, ref.size(1), tok.cls_token_id)
    return compute_sentence_metrics(pred.cpu(), ref.cpu(), tok)["cumul4"]


@torch.no_grad()
def climb(score, q, n_cand, patience, deadline, max_flips=4):
    """Local search: try random 1..max_flips bit changes, keep the best improvement per target."""
    n, d = q.shape
    al = torch.arange(n, device=q.device)
    rep = al.repeat_interleave(n_cand)
    best, stale, used = score(q, al), torch.zeros(n, device=q.device), 0
    while (stale < patience).any() and time.time() < deadline:
        ranks = torch.rand(n, n_cand, d, device=q.device).argsort(-1).argsort(-1)
        n_flip = 1 + torch.arange(n_cand, device=q.device) % max_flips
        cand = torch.where(ranks < n_flip[None, :, None], -q[:, None], q[:, None])
        val, ix = score(cand.reshape(-1, d), rep).view(n, n_cand).min(1)
        better = val < best
        q = torch.where(better[:, None], cand[al, ix], q)
        best = torch.where(better, val, best)
        stale = torch.where(better, torch.zeros_like(stale), stale + 1)
        used += n_cand
    return q, best, used


def known_plaintext(model, srcs, tok, device, n, snr_db, seconds):
    known, nxt = srcs[:n].to(device), srcs[n : 2 * n].to(device)
    session = random_keys(n, 64, device)
    k2 = derive_message_key(session, 2)
    with torch.no_grad():
        y1, _ = model.forward_alice_with_key(known, session, snr_db)
        y2, _ = model.forward_alice_with_key(nxt, session, snr_db)
        y1d, _ = model.forward_alice_with_key(known, derive_message_key(session, 1), snr_db)
        y2d, _ = model.forward_alice_with_key(nxt, k2, snr_db)

    def run(y_known, true_key, deadline):
        def score(q, idx):
            return ((alice_symbols(model, known[idx], q) - y_known[idx]) ** 2).mean((1, 2))

        al = torch.arange(n, device=device)
        best, key, restarts = torch.full((n,), 1e9, device=device), random_keys(n, 64, device), 0
        while time.time() < deadline:
            z = (0.3 * torch.randn(n, 64, device=device)).requires_grad_()
            opt = torch.optim.Adam([z], lr=0.1)
            for i in range(150):
                loss = score(torch.tanh(z * (1.0 + 3.0 * i / 150)), al).sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
            q, val, _ = climb(score, torch.sign(z.detach()), 96, 6, deadline)
            better = val < best
            best, key = torch.where(better, val, best), torch.where(better[:, None], q, key)
            restarts += 1
        return key, {"restarts": restarts, "exact_key_pct": round(100.0 * (key == true_key).all(1).float().mean().item(), 2),
                     "bit_match_pct": round(100.0 * (key == true_key).float().mean().item(), 2)}

    k_reuse, info_reuse = run(y1, session, time.time() + seconds / 2)
    k_deriv, info_deriv = run(y1d, derive_message_key(session, 1), time.time() + seconds / 2)
    out = {
        "n_targets": n,
        "right_key_c4": summarize_with_ci(bob_c4(model, y2, session, nxt, tok)),
        "reused_key": {**info_reuse, "next_message_c4": summarize_with_ci(bob_c4(model, y2, k_reuse, nxt, tok))},
        "per_message_key": {**info_deriv, "right_key_c4": summarize_with_ci(bob_c4(model, y2d, k2, nxt, tok)),
                            "next_message_c4": summarize_with_ci(bob_c4(model, y2d, k_deriv, nxt, tok))},
    }
    print("[Known plaintext]", json.dumps(out), flush=True)
    return out


def ciphertext_only(model, srcs, tok, device, n, per_key, snr_db, seconds, n_cand=256):
    """Decode under a guessed key, re-encrypt the guess, compare with the intercepted symbols."""
    ref = srcs[: n * per_key].to(device)
    key = random_keys(n, 64, device)
    with torch.no_grad():
        y, _ = model.forward_alice_with_key(ref, key.repeat_interleave(per_key, 0), snr_db)
    y = y.view(n, per_key, *y.shape[1:])

    @torch.no_grad()
    def score(q, idx):
        vals = []
        step = max(1, 1024 // per_key)  # logits for 1024 sentences take about 2.4 GB
        for s in range(0, len(q), step):
            qq, yy = q[s : s + step].repeat_interleave(per_key, 0), y[idx[s : s + step]].flatten(0, 1)
            t = strip_after_sep(model.autoregressive_decode_with_key(yy, qq, ref.size(1), tok.cls_token_id), tok.sep_token_id)
            vals.append(((alice_symbols(model, t, qq) - yy) ** 2).mean((1, 2)).view(-1, per_key).mean(1))
        return torch.cat(vals)

    al, deadline = torch.arange(n, device=device), time.time() + seconds
    best, found, guesses, restarts = torch.full((n,), 1e9, device=device), random_keys(n, 64, device), 0, 0
    while time.time() < deadline:
        pool = random_keys(n * n_cand, 64, device)
        _, ix = score(pool, al.repeat_interleave(n_cand)).view(n, n_cand).min(1)
        q, val, used = climb(score, pool.view(n, n_cand, 64)[al, ix], n_cand, 4, deadline)
        better = val < best
        best, found = torch.where(better, val, best), torch.where(better[:, None], q, found)
        guesses, restarts = guesses + n_cand + used, restarts + 1
    c4 = bob_c4(model, y.flatten(0, 1), found.repeat_interleave(per_key, 0), ref, tok)
    out = {
        "n_keys": n, "messages_per_key": per_key, "guesses_per_key": guesses, "restarts": restarts,
        "score_found": round(best.mean().item(), 5), "score_true_key": round(score(key, al).mean().item(), 5),
        "right_key_c4": summarize_with_ci(bob_c4(model, y.flatten(0, 1), key.repeat_interleave(per_key, 0), ref, tok)),
        "attack_c4": summarize_with_ci(c4), "sentences_c4_above_0.5_pct": round(100.0 * sum(v > 0.5 for v in c4) / len(c4), 2),
    }
    print("[Ciphertext only]", json.dumps(out), flush=True)
    return out


def train_eve(model, train_tokens, srcs, tok, device, mode, n_train, epochs, snr_db):
    """mode: scratch | bob_init | cotrained_init | no_signal (noise input: what language statistics alone give)."""
    torch.manual_seed(7)
    ch, dec = ChannelDecoder(16, model.d_model).to(device), type(model.decryptor)(model.d_model, 64, 8, 4).to(device)
    sem = SemanticDecoder(tok.vocab_size, model.d_model, 8, 4).to(device)
    kp = torch.nn.Sequential(torch.nn.Linear(64, model.d_model), torch.nn.Tanh()).to(device)
    src = {"bob_init": (model.ch_decoder, model.decryptor, model.sem_decoder, model.key_proj),
           "cotrained_init": (model.eve_ch_dec, model.eve_decryptor, model.eve_sem_dec, model.eve_key_proj)}.get(mode)
    mods = [ch, dec, sem, kp]
    if src:
        for a, b in zip(mods, src):
            a.load_state_dict(b.state_dict())
    for m in mods:
        m.requires_grad_(True).train()
    params = [p for m in mods for p in m.parameters()]
    data, bs = train_tokens[:n_train], 512
    steps = epochs * (len(data) // bs)
    opt = torch.optim.AdamW(params, lr=4e-4, betas=(0.9, 0.98), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-4, total_steps=max(2, steps), pct_start=0.05)
    amp, use_scaler = resolve_amp_dtype(device, "auto")
    scaler = make_grad_scaler(device, enabled=use_scaler)

    def forward(x):
        with torch.no_grad():
            _, y = model.forward_alice_with_key(x, random_keys(len(x), 64, device), snr_db)
            y = torch.randn_like(y) * y.std() if mode == "no_signal" else y
        g = random_keys(len(x), 64, device)
        return dec(ch(y), g, kp(g).unsqueeze(1))

    losses = []
    for ep in range(epochs):
        perm, tot, cnt = torch.randperm(len(data)), 0.0, 0
        for s in range(0, len(data) - bs + 1, bs):
            x = data[perm[s : s + bs]].to(device)
            opt.zero_grad(set_to_none=True)
            with make_autocast(device, amp):
                loss = cross_entropy_loss(sem(forward(x), x[:, :-1]), x[:, 1:])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, cnt = tot + loss.item(), cnt + 1
        losses.append(round(tot / max(1, cnt), 4))
        print(f"  [Eve {mode}] epoch {ep + 1}/{epochs} train CE {losses[-1]}", flush=True)
    for m in mods:
        m.eval()
    ref = srcs.to(device)
    with torch.no_grad():
        mem = forward(ref)
        ce = cross_entropy_loss(sem(mem, ref[:, :-1]), ref[:, 1:]).item()
        gen = torch.full((len(ref), 1), tok.cls_token_id, dtype=torch.long, device=device)
        for _ in range(ref.size(1) - 1):
            gen = torch.cat([gen, sem(mem, gen)[:, -1].argmax(-1, keepdim=True)], 1)
    m = compute_sentence_metrics(gen.cpu(), srcs, tok)
    out = {"train_ce": losses, "test_ce": round(ce, 4), **{k: summarize_with_ci(m[k]) for k in ("bleu1", "cumul4", "content_f1")}}
    print(f"[Eve {mode}] test CE {out['test_ce']} C4 {out['cumul4']['mean']} content-F1 {out['content_f1']['mean']}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--cache_path", required=True)
    p.add_argument("--tokenizer_path", default="")
    p.add_argument("--out_json", required=True)
    p.add_argument("--part", choices=["keysearch", "eve"], required=True)
    p.add_argument("--minutes", type=float, default=60.0, help="keysearch: total search time")
    p.add_argument("--candidates", type=int, default=256, help="ciphertext only: keys tried per round")
    p.add_argument("--n_targets", type=int, default=64)
    p.add_argument("--eve_modes", nargs="+", default=["cotrained_init", "no_signal", "bob_init", "scratch"])
    p.add_argument("--eve_train_n", type=int, default=1000000)
    p.add_argument("--eve_epochs", type=int, default=5)
    p.add_argument("--num_sentences", type=int, default=500)
    p.add_argument("--snr_db", type=float, default=12.0)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    tok, _ = load_bert_tokenizer(a.tokenizer_path)
    train_tokens, srcs = eval_test_split(torch.load(a.cache_path, map_location="cpu", weights_only=True), a.num_sentences)
    state = torch.load(a.model_path, map_location=device, weights_only=True)
    model = SecureDSCV3(tok.vocab_size, symbol_rotation=any(k.startswith("sym_rot.") for k in state)).to(device)
    model.load_state_dict(state)
    model.eval().requires_grad_(False)

    res = {"model_path": a.model_path, "snr_db": a.snr_db}

    def save():
        with open(a.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    if a.part == "keysearch":
        sec = 60.0 * a.minutes
        res["known_plaintext"] = known_plaintext(model, srcs, tok, device, a.n_targets, a.snr_db, 0.2 * sec)
        save()
        n = max(2, a.n_targets // 4)
        res["ciphertext_only_1_message"] = ciphertext_only(model, srcs, tok, device, n, 1, a.snr_db, 0.4 * sec, a.candidates)
        save()
        res["ciphertext_only_4_messages"] = ciphertext_only(model, srcs, tok, device, n, 4, a.snr_db, 0.4 * sec, a.candidates)
        save()
    else:
        for mode in a.eve_modes:
            res[mode] = train_eve(model, train_tokens, srcs, tok, device, mode, a.eve_train_n, a.eve_epochs, a.snr_db)
            save()
    print(f"[Done] {a.out_json}")


if __name__ == "__main__":
    main()
