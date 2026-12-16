# Step 2 Cloud / Remote GPU Runbook (`SecureDSCV2`)

> **Note:** Nothing in Step 2 has been executed on local CPU. Run the commands below on an NVIDIA GPU machine (Google Colab T4/L4/A100, Kaggle P100, or a remote CUDA workstation).

---

## 1. Files to Copy to Your Cloud / Remote Workspace

Keep the directory structure identical under your workspace root:

**Required core files:**
* `model.py`, `evaluate.py`, `requirements.txt`
* `europarl_cache_seqlen20.pt` *(328 MB pre-tokenized 2,051,014-sentence EuroParl cache)*
* `scripts/tune_csi_keygen.py`, `scripts/refine_csi_keygen.py`, `scripts/eval_snr_sweep.py`
* `scripts/model_v2.py`, `scripts/train_securedsc_v2.py`, `scripts/eval_securedsc_v2.py`
* `results/csi_keygen_v2_refined.pt` *(1.1 MB Step 1 checkpoint: `kg_odd_64` & `kg_odd_128`)*

**Optional (for fast warm-start instead of 100+ epochs from scratch):**
* `securedsc_model_B.pt` *(104 MB)*

> On Colab / Kaggle / cloud instances with `transformers`, `datasets`, and `scipy` installed, verify dependencies with `pip install torch transformers datasets scipy`.

---

## 2. Step-by-Step Cloud / GPU Commands

### A. Quick 10-Second Smoke Test (Verify Data, AMP, Scalers, Scheduler & Save)
Run this first after uploading files to catch any path or CUDA issues immediately:

```bash
python scripts/train_securedsc_v2.py --init_checkpoint securedsc_model_B.pt --smoke_test
```

### B. Recommended Fast Run: Warm-Start Fine-Tuning (~25–30 Epochs)
Warm-starts the semantic encoder/decoder, cipher, channel, and Eve networks from `securedsc_model_B.pt`, loads Step 1 `kg_odd_64` from `results/csi_keygen_v2_refined.pt` (at `0.05x` LR with Step 1 loss regularization, or add `--freeze_keygen` to keep Step 1 weights strictly fixed), and applies `DecoupledAdaptiveLambdaScheduler`:

```bash
python scripts/train_securedsc_v2.py ^
  --init_checkpoint securedsc_model_B.pt ^
  --keygen_ckpt results/csi_keygen_v2_refined.pt ^
  --epochs 30 ^
  --batch_size 512 ^
  --train_snrs 9 12 15 ^
  --key_mode hybrid_bch ^
  --bch_mix_prob 0.75 ^
  --eval_every 5
```
*(Use `\` instead of `^` for line continuation on Linux/Colab/bash. Use `--key_mode zero_comm` instead of `hybrid_bch` if you want strictly zero-communication training only.)*

Outputs written to `results/step2/`:
* `results/step2/securedsc_v2_best.pt` *(best validation BLEU subject to Eve C4 `< 0.03`)*
* `results/step2/securedsc_v2.pt` *(final epoch weights)*
* `results/step2/checkpoint_v2_latest.pt` *(pass `--resume` to continue an interrupted run)*
* `results/step2/training_history_v2.json`

### C. Full From-Scratch Run (100 Epochs, Camera-Ready Ablation)
If you want a standalone from-scratch model comparable directly against 100-epoch `Model A/B/C/D`:

```bash
python scripts/train_securedsc_v2.py \
  --keygen_ckpt results/csi_keygen_v2_refined.pt \
  --epochs 100 \
  --batch_size 512 \
  --train_snrs 9 12 15 \
  --key_mode zero_comm \
  --eval_every 5
```

### D. Full Evaluation + Table IX GPU Profiling
Evaluates `results/step2/securedsc_v2_best.pt` on the exact 200-sentence EuroParl test set (`seed=42`, `0–15` dB) across **all three key modes** (`zero_comm`, `bch_1probe`, `bch_2probe`), runs the `12` dB correlated-Eve BLEU sweep, and profiles CUDA TX/RX latencies:

```bash
python scripts/eval_securedsc_v2.py \
  --model_path results/step2/securedsc_v2_best.pt \
  --keygen_ckpt results/csi_keygen_v2_refined.pt \
  --profile_gpu
```
Saves results to `results/step2/eval_securedsc_v2_results.json`.
