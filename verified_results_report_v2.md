# Verified Step 1 + Step 2 Experimental Report: SecureDSC V2 vs Models A, B, C, and D

This report compiles **100% directly observed** results from the refined CSI key generator (**Step 1**), the 100-epoch `SecureDSCV2` Kaggle Tesla T4 GPU training and evaluation run (**Step 2**), the original verified baseline checkpoints (**Models A, B, C, D**), and a post-training white-box wrong-key sensitivity audit. No baseline files in the repository root were altered, and every figure below traces directly to saved logs and JSON outputs.

> **Artifacts & Checkpoints Referenced:**
> - **Step 2 Checkpoint:** [securedsc_v2_best.pt](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/step2/securedsc_v2_best.pt)
> - **Step 2 Training Log (100 Epochs):** [training_history_v2.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/step2/training_history_v2.json)
> - **Step 2 GPU Evaluation JSON:** [eval_securedsc_v2_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/step2/eval_securedsc_v2_results.json)
> - **Step 1 Refined Keygen Results:** [csi_keygen_v2_refined_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/csi_keygen_v2_refined_results.json) and [csi_keygen_v2_refined.pt](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/csi_keygen_v2_refined.pt)
> - **Baseline Evaluation & Profiling JSONs:** [eval_results_A_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/eval_results_A_verified.json), [eval_results_B_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/eval_results_B_verified.json), [eval_results_C_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/eval_results_C_verified.json), [eval_results_D_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/eval_results_D_verified.json), [ablation_12db_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/ablation_12db_verified.json), [validation_results_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/validation_results_verified.json), [profile_results_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/profile_results_verified.json)
> - **Comparison Figures:** [fig_step1_refined_keygen.png](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig_step1_refined_keygen.png), [fig_step2_training_dynamics.png](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig_step2_training_dynamics.png), [fig_step2_bleu_comparison.png](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig_step2_bleu_comparison.png)

---

## 1. Executive Summary of What Changed & What Improved

In our base evaluation ([verified_results_report.md](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/verified_results_report.md)), **Model D** (`securedsc_enhanced.pt`) trailed **Model B** (`securedsc_model_B.pt`) and **Model A** (`securedsc_model_A.pt`) due to three compounding weaknesses: (1) raw CSI key disagreement (`81.43%` bit agreement, `0.20%` exact 64-bit key match at 12 dB) and failed NIST randomness checks, (2) a single-SNR (`12 dB`) training schedule without cosine decay or multi-SNR generalization, and (3) a naive `AdaptiveLambdaScheduler` that reduced $\lambda(t)$ down to `2.40` even while `L_Eve` collapsed to `2.2238`, causing severe semantic leakage to the eavesdropper (`Eve C4 = 0.2127` at 12 dB).

Across **Step 1** and **Step 2**, we addressed those failure modes with:
1. **Odd-Quantized Balanced CSI Key Generator + BCH/Chase-2/Toeplitz Reconciliation (`CSIKeyGeneratorV2Odd`):** Replaced dead-zone-free quantization and simple Hamming with balanced odd quantization, Bob-filtered guard bands, shortened `BCH(127)` decoding with soft Chase-2 list decoding, and Toeplitz universal privacy amplification.
2. **Decoupled Adaptive Scheduler (`DecoupledAdaptiveLambdaScheduler`):** Added an EMA eavesdropper cross-entropy bound $\tau_E(t)$, an explicit floor `eve_floor = 3.6`, and `target_gap = 3.35` so adversarial defense strength stays enforced (`lambda = 3.0`, `L_Eve = 3.6244` at Ep 100) rather than collapsing.
3. **Multi-SNR Warmup + Cosine Training (`SecureDSCV2`):** Trained from scratch for `100` epochs on `[9.0, 12.0, 15.0]` dB (`batch_size = 1024`, `micro_batch = 256`, `lr = 0.0004`, `warmup_epochs = 2`, `key_mode = hybrid_bch` with `bch_mix_prob = 0.5`, frozen refined Step 1 keygen).

**Headline Gains vs Model D (and Model B) @ 200 Test Sentences:**
- **12 dB Semantic Fidelity:** `SecureDSCV2` reaches **0.9758 BLEU-1 / 0.9185 BLEU-4 / 0.9423 Cumul BLEU-4** (`zero_comm`) and **0.9770 BLEU-1 / 0.9441 Cumul BLEU-4** (`bch_2probe`) — an improvement of **+0.2057 Cumul BLEU-4** (`+20.57` percentage points) over **Model D** (`0.7366`) and **+0.0638 Cumul BLEU-4** (`+6.38` pp) over **Model B** (`0.8785`).
- **Low/Mid-SNR Generalization:** At **6 dB**, Bob Cumul BLEU-4 jumps from `0.2194` (Model D) and `0.2887` (Model B) to **0.5379** (`zero_comm`) / **0.5402** (`bch_2probe`). At **9 dB**, it jumps from `0.5522` (Model D) and `0.7391` (Model B) to **0.8692** (`zero_comm`) / **0.8720** (`bch_1probe`).
- **Co-Trained Eavesdropper Suppression:** At 12 dB, co-trained `Eve` drops from **0.5691 BLEU-1 / 0.2127 Cumul BLEU-4** (Model D) down to **0.1596 BLEU-1 / 0.0030 Cumul BLEU-4** (`zero_comm`) and **0.0042** (`bch_2probe`), beating Model B (`0.0116`) and nearly matching pre-shared-key Model A (`0.0011`).
- **Physical-Layer Key Quality:** Exact 64-bit key match rises from `0.20%` (Model D @ 12 dB) to **99.50% (`1P-BCH`)** and **100.0% (`2P-BCH`)** @ 12 dB (**98.65%** even at `6` dB), while passing **both** exact NIST SP 800-22 Monobit (`p = 0.5131`) and Runs (`p = 0.3557`) tests inside the final Step 2 checkpoint.
- **Table IX Hardware Timing:** Measured end-to-end latency on Kaggle **Tesla T4 GPU** is **76.29 ms/sentence** (`3.415 ms` Alice TX, `72.875 ms` Bob 19-step AR RX, `0.355 ms` keygen), a ~`7.57x` speedup vs Model D local CPU (`577.54 ms`).

**Critical Honest Limitation Uncovered (White-Box Key-Bypass Audit):**
- A post-evaluation white-box test (`50` sentences @ 12 dB) feeding a random wrong `{-1,+1}^64` key into `Bob`'s own `ch_decoder + decryptor + sem_decoder` revealed that **all three CSI-trained models bypass the key in `Decryptor`**: WrongKey BobDec Cumul BLEU-4 is **0.9465** on `SecureDSCV2` (vs `0.9424` TrueKey), **0.8467** on `Model B` (vs `0.8628`), and **0.7381** on `Model D` (vs `0.7263`), whereas **Model A** genuinely depends on the key (**0.0873** WrongKey vs **0.9835** TrueKey). Privacy in `SecureDSCV2` (like Models B and D) currently rests on keeping Bob's learned channel-decoder weights private against `eve_*` rather than cryptographic key-sensitivity inside `Decryptor`. Section 5 details exact root cause and actionable remediation.

---

## 2. Step 1 Results: Refined CSI Key Generation & Reconciliation

Evaluated across `2,000` fading trials per SNR (`6.0–15.0` dB training schedule) in [csi_keygen_v2_refined_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/csi_keygen_v2_refined_results.json), with checkpoint-integrated verification in [eval_securedsc_v2_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/step2/eval_securedsc_v2_results.json):

### 2.1 Key Agreement Rate (`0–15` dB, 2,000 Trials)

| Scheme | Config / Overhead | 0 dB Bit (Exact) | 3 dB Bit (Exact) | 6 dB Bit (Exact) | 9 dB Bit (Exact) | 12 dB Bit (Exact) | 15 dB Bit (Exact) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Keygen (Model D)** | 0 probes, no ECC | 59.52% (0.0%) | 63.52% (0.0%) | 70.01% (0.05%) | 75.94% (0.0%) | 81.60% (0.20%) | 85.87% (0.35%) |
| **V2_Odd_ZeroComm_64** | 0 probes, odd quant | 66.75% (0.0%) | 73.02% (0.0%) | 79.71% (0.0%) | 84.92% (0.0%) | 88.96% (0.05%) | 92.07% (0.35%) |
| **V2_1Probe_Hamming_Ref** | 1 probe, 6x Hamming(15,11) | 50.04% (0.0%) | 49.95% (0.0%) | 50.20% (0.45%) | 57.87% (16.40%) | 85.80% (72.00%) | 98.89% (97.85%) |
| **V2_1Probe_BCH_Chase** | 1 probe, BCH(127,113) (80,66) + Chase-2 | 50.06% (0.0%) | 50.10% (0.0%) | 55.38% (10.80%) | 89.13% (77.85%) | **99.74% (99.50%)** | **100.0% (100.0%)** |
| **V2_2Probe_BCH_Chase** | 2 probes, BCH(127,85) (108,66) + Chase-2 | 49.96% (0.0%) | 61.19% (22.10%) | **99.33% (98.65%)** | **100.0% (100.0%)** | **100.0% (100.0%)** | **100.0% (100.0%)** |

### 2.2 NIST SP 800-22 Randomness, Diversity & CSI Attacker Resilience (`10,000` keys / `128,000` bits @ 12 dB)

| Key Generator | Unique Keys | Avg Hamming | Ones % | Monobit $p$-value (Pass) | Exact NIST Runs $p$-value (Pass) | Min-Entropy Total (Worst Bit) | ML CSI Attacker Bit Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Model D, [validation_results_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/validation_results_verified.json))** | 99.77% | 31.88 (49.82%) | 50.51% | 0.000273 (FAIL) | $2.22\times 10^{-12}$ (FAIL) | 59.57 (0.8097) | 50.39% (0.0% exact) |
| **Baseline (`refine_csi_keygen.py` seed)** | 99.81% | 31.88 (49.81%) | 50.42% | 0.002402 (FAIL) | $4.59\times 10^{-18}$ (FAIL) | 59.51 (0.8314) | 50.27% (0.0% exact) |
| **V2_Odd_ZeroComm_64** | 100.0% | 32.01 (50.02%) | 50.10% | **0.4743 (PASS)** | **0.8701 (PASS)** | **62.38 (0.9269)** | 50.05% (0.0% exact) |
| **V2_1Probe_BCH_Chase** | 100.0% | 32.01 (50.01%) | 49.92% | **0.5460 (PASS)** | **0.0649 (PASS)** | 62.25 (0.9078) | 50.04% (0.0% exact) |
| **V2_2Probe_BCH_Chase** | 100.0% | 31.99 (49.98%) | 50.23% | **0.0957 (PASS)** | **0.0909 (PASS)** | **62.48 (0.9228)** | 49.97% (0.0% exact) |
| **Final Step 2 Checkpoint ([eval_securedsc_v2_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/step2/eval_securedsc_v2_results.json))** | **100.0%** | **31.98 (49.97%)** | **50.09%** | **0.5131 (PASS)** | **0.3557 (PASS)** | **62.34 (0.8997)** | — |

### 2.3 Jakes Doppler Mobility & Spatially Correlated Eve Key Leakage (@ 12 dB)

- **Jakes Mobility (`f_c = 2.4 GHz`):** At `0`, `3`, `15`, `30`, and `60 km/h`, `2P-BCH` maintains **100.0% exact 64-bit key match** up to `30 km/h` and **96.70% exact match** at `60 km/h`. Meanwhile `1P-BCH` holds **99.75% (`0` km/h)**, **99.65% (`3` km/h)**, **98.35% (`15` km/h)**, and **87.45% (`30` km/h)** before dropping to `4.95%` at `60 km/h`.
- **Spatially Correlated Eve (`1P-BCH + Toeplitz`, 12 dB):** Even with public helper syndrome/permutation bits, Toeplitz privacy amplification keeps Eve's exact key recovery at **0.0%** for $\rho_s \in \{0.0, 0.25, 0.50\}$ and **0.25%** at $\rho_s = 0.75$ (rising to `30.35%` at $\rho_s = 0.90$ and `98.20%` only under near-identical channel $\rho_s = 0.99$).

*(See visual summary in [fig_step1_refined_keygen.png](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig_step1_refined_keygen.png).)*

---

## 3. Step 2 Results: `SecureDSCV2` Training & Cross-Model Comparison

### 3.1 Training Configuration & Trajectory (`100` Epochs, Kaggle Tesla T4)

From [training_history_v2.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/step2/training_history_v2.json):
- **Configuration:** `epochs = 100`, `batch_size = 1024`, `micro_batch = 256`, `lr = 0.0004` (`warmup_epochs = 2` + cosine decay), `train_snrs = [9.0, 12.0, 15.0]`, `key_mode = "hybrid_bch"`, `bch_mix_prob = 0.5`, `target_gap = 3.35`, `eve_floor = 3.6`, `freeze_keygen = True`, `init_checkpoint = ""` (from scratch).
- **Total GPU Runtime Recorded:** `68,585.0 s` (`19.05` hours across epochs; ~`671–696 s/epoch`). Best checkpoint [securedsc_v2_best.pt](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/step2/securedsc_v2_best.pt) selected at Epoch **100** (`val_bob_c4 = 0.9763` on 64 validation sentences).

| Model | Scheduler / Training Regime | Final `L_Bob` | Final `L_Eve` | Final Gap (`L_Eve - L_Bob`) | Final $\lambda(t)$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Model A** (`101` ep) | Pre-shared key, Fixed $\lambda = 6.0$ | 0.1403 | 3.6226 | 3.4823 | Fixed (6.0) |
| **Model B** (`101` ep) | CSI keys, Fixed $\lambda = 6.0$ | 0.4042 | 3.3661 | 2.9619 | Fixed (6.0) |
| **Model C** (`101` ep) | Random key, Old Adaptive $\lambda$ | 0.2034 | 1.6938 | 1.4904 | 1.8000 |
| **Model D** (`100` ep) | CSI keys, Old Adaptive $\lambda$ | 0.7330 | 2.2238 | 1.4908 | 2.4000 |
| **SecureDSCV2** (`100` ep) | **Refined CSI (`hybrid_bch`), Decoupled Adaptive $\lambda$** | **0.3498** | **3.6244** | **3.2746** ($\tau_E=3.7049$) | **3.0000** |

Step 2 Validation Checkpoints (`64` test sentences @ `12 dB`, `zero_comm`):
- **Ep 5:** `val_loss_bob = 2.0246`, `val_loss_eve = 4.4608`, `val_bob_1g = 0.6992`, `val_bob_c4 = 0.3014`, `val_eve_c4 = 0.0023`
- **Ep 20:** `val_loss_bob = 0.4857`, `val_loss_eve = 3.7856`, `val_bob_1g = 0.9022`, `val_bob_c4 = 0.7366`, `val_eve_c4 = 0.0000` *(already matches Model D's 100-epoch ceiling)*
- **Ep 50:** `val_loss_bob = 0.1182`, `val_loss_eve = 3.6055`, `val_bob_1g = 0.9630`, `val_bob_c4 = 0.9112`, `val_eve_c4 = 0.0000`
- **Ep 90:** `val_loss_bob = 0.0393`, `val_loss_eve = 3.5507`, `val_bob_1g = 0.9810`, `val_bob_c4 = 0.9629`, `val_eve_c4 = 0.0021`
- **Ep 100:** `val_loss_bob = 0.0437`, `val_loss_eve = 3.5350`, `val_bob_1g = 0.9904`, `val_bob_c4 = 0.9763`, `val_eve_c4 = 0.0060`

*(See [fig_step2_training_dynamics.png](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig_step2_training_dynamics.png).)*

### 3.2 Multi-SNR Autoregressive Evaluation (`200` Test Sentences, `0–15` dB)

All models below evaluated autoregressively (`200` Europarl sentences, `seq_len = 20`):

| SNR | Model A Bob 1g / C4 (Eve C4) | Model B Bob 1g / C4 (Eve C4) | Model D Bob 1g / C4 (Eve C4) | **V2 `zero_comm` Bob 1g / C4 (Eve C4)** | **V2 `bch_1probe` Bob 1g / C4 (Exact KAR)** | **V2 `bch_2probe` Bob 1g / C4 (Exact KAR)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0 dB** | 0.2452 / 0.0039 (0.0000) | 0.1702 / 0.0015 (0.0008) | 0.1180 / 0.0000 (0.0016) | **0.2481 / 0.0031** (0.0000) | 0.2445 / 0.0022 (0.0%) | 0.2464 / 0.0038 (0.0%) |
| **3 dB** | 0.5222 / 0.1309 (0.0007) | 0.3848 / 0.0327 (0.0000) | 0.3073 / 0.0135 (0.0103) | **0.5000 / 0.1137** (0.0015) | 0.4926 / 0.1080 (0.5%) | 0.4886 / 0.1042 (24.5%) |
| **6 dB** | 0.8613 / 0.6847 (0.0007) | 0.6547 / 0.2887 (0.0023) | 0.6145 / 0.2194 (0.0653) | **0.8013 / 0.5379** (0.0022) | 0.8025 / 0.5368 (11.0%) | **0.8058 / 0.5402** (99.0%) |
| **9 dB** | 0.9809 / 0.9489 (0.0007) | 0.8926 / 0.7391 (0.0068) | 0.8217 / 0.5522 (0.1401) | **0.9559 / 0.8692** (0.0015) | **0.9556 / 0.8720** (72.5%) | 0.9517 / 0.8696 (100.0%) |
| **12 dB** | 0.9957 / 0.9865 (0.0011) | 0.9510 / 0.8785 (0.0116) | 0.9065 / 0.7366 (0.2127) | **0.9758 / 0.9423** (0.0030) | **0.9766 / 0.9434** (99.0%) | **0.9770 / 0.9441** (100.0%) |
| **15 dB** | 0.9963 / 0.9904 (0.0008) | 0.9692 / 0.9223 (0.0163) | 0.9349 / 0.8172 (0.2334) | **0.9849 / 0.9666** (0.0032) | 0.9846 / 0.9657 (100.0%) | 0.9812 / 0.9588 (100.0%) |

*(Strict 4-gram `bob_4g` @ 12 dB: Model A `0.9804`, Model B `0.8263`, Model D `0.6500`, `SecureDSCV2` **0.9185** `zero_comm` / **0.9201** `bch_1probe` / **0.9193** `bch_2probe`. Full curves in [fig_step2_bleu_comparison.png](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig_step2_bleu_comparison.png).)*

### 3.3 Correlated Eavesdropper Semantic Test (`SecureDSCV2` @ 12 dB, 200 Sentences)

Even when Eve's spatial correlation $\rho_s$ reaches `0.90–0.99` (where `1P-BCH` exact key agreement for Eve reaches `99.48%` bit-KAR at $\rho_s=0.99$), co-trained `eve_*` fails to decode semantic content:
- **Zero-Comm `eve_c4`:** `0.0` ($\rho_s=0.0$), `0.0` ($0.25$), `0.0015` ($0.50$), `0.0028` ($0.75$), `0.0028` ($0.90$), `0.0` ($0.99$).
- **`1P-BCH` `eve_c4`:** `0.0` ($0.0$), `0.0014` ($0.25$), `0.0016` ($0.50$), `0.0015` ($0.75$), `0.0028` ($0.90$), `0.0044` ($0.99$).

*(See Section 5 for why `eve_*` stays low even at $\rho_s=0.99$ and how that relates to `Bob`'s key dependence.)*

---

## 4. Table IX Hardware Profile: Local CPU (Model D) vs Kaggle Tesla T4 GPU (`SecureDSCV2`)

| Component | Model D Local Intel CPU ([profile_results_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/profile_results_verified.json)) | `SecureDSCV2` Kaggle Tesla T4 GPU ([eval_securedsc_v2_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/step2/eval_securedsc_v2_results.json)) | Speedup (CPU Mean / GPU Mean) |
| :--- | :---: | :---: | :---: |
| **Total End-to-End Parameters** | `25,690,948` | `25,772,550` | — |
| **CSI Key Generator (`keygen`)** | `0.5903 ms` mean (`0.5353 ms` median) | **`0.355 ms` mean** (`0.344 ms` median) | `1.66x` |
| **Transmitter (`alice_tx` w/ key)** | `23.4383 ms` mean (`23.5288 ms` median) | **`3.415 ms` mean** (`3.384 ms` median) | `6.86x` |
| **Bob AR Decoder (`bob_ar_rx`, 19 steps)** | `545.8459 ms` mean (`549.0081 ms` median) | **`72.875 ms` mean** (`72.387 ms` median) | `7.49x` |
| **Eve AR Decoder (`eve_ar_rx`, 19 steps)** | `535.3097 ms` mean (`533.1714 ms` median) | **`74.667 ms` mean** (`74.122 ms` median) | `7.17x` |
| **End-to-End (`Alice -> Bob`)** | **`577.535 ms` mean** (`568.3151 ms` median) | **`76.29 ms`** | **`7.57x`** |

---

## 5. Honest Security Audit: Co-Trained Eve Suppression vs White-Box Key-Bypass

To check whether Bob's decryption genuinely depends on matching the CSI-derived key (rather than ignoring the key in `Encryptor`/`Decryptor`), we ran a white-box audit across **Model A, Model B, Model D, and SecureDSCV2** on `50` Europarl sentences at `12 dB`, comparing `Bob` with its legitimate key against `Bob`'s own decoder (`ch_decoder + decryptor + sem_decoder`) fed a fresh random wrong `{-1,+1}^64` key:

| Model (`50` sentences @ `12 dB`) | TrueKey Bob BLEU-1 / C4 | WrongKey BobDec BLEU-1 / C4 | Co-Trained Eve C4 (`200` sents) | Verdict on Cryptographic Key Conditioning |
| :--- | :---: | :---: | :---: | :--- |
| **Model A** (Pre-shared, Fixed $\lambda$) | 0.9957 / 0.9835 | **0.2119 / 0.0873** | 0.0011 | **Genuinely key-dependent** (wrong key breaks decoding) |
| **Model B** (CSI `~81%`, Fixed $\lambda$) | 0.9492 / 0.8628 | **0.9435 / 0.8467** | 0.0116 | **Bypasses key** in `Encryptor`/`Decryptor` |
| **Model D** (CSI `~81%`, Old Adaptive $\lambda$) | 0.9206 / 0.7263 | **0.9083 / 0.7381** | 0.2127 | **Bypasses key** + leaks to `eve_*` |
| **SecureDSCV2** (Step 2) | **0.9769 / 0.9424** | **0.9767 / 0.9465** | **0.0030** | **Blocks `eve_*` strongly, but bypasses key in `Decryptor`** |

### Why This Happened & What It Means
1. **Structural & Loss Cause:** In [model.py](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/model.py) and [model_v2.py](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/scripts/model_v2.py), `Decryptor` uses `decoder(tgt, memory)` with an unkeyed `tgt = feat_hat` residual skip, and training on imperfect keys (`hybrid_bch` uses `50%` `zero_comm` where ~`11%` of bits flip between `key_a` and `key_b` at 12 dB) creates a direct gradient incentive for `Encryptor` and `Decryptor` to route semantic information around the key projection. Meanwhile, the adversarial Phase 2 loss only maximizes cross-entropy on the *separate* `eve_*` weights, so the encoder learns a private latent representation incompatible with `eve_*` instead of locking `Decryptor` to `key_b`.
2. **Observed Side-Effects Explained:** This directly explains two observations in [eval_securedsc_v2_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/step2/eval_securedsc_v2_results.json): (a) at `6 dB`, `zero_comm` (`0.5379` C4), `bch_1probe` (`0.5368` C4, `11%` exact key), and `bch_2probe` (`0.5402` C4, `99%` exact key) yield identical semantic BLEU; and (b) at `rho_s = 0.99`, even when `eve` obtains `99.48%` of `1P-BCH` bits, `eve_*` stays at `0.0044` C4 because `eve_*` cannot share Bob's private `ch_decoder` weights.
3. **Recommended Threat-Model Framing vs Optional Step 3 Fix:**
   - If your thesis / paper threat model assumes a **black-box/private receiver architecture** where Eve only trains an adversary decoder (`eve_ch_dec + eve_decryptor + eve_sem_dec`) without access to Bob's checkpoint weights, `SecureDSCV2` already solves Model D's weaknesses decisively (`+20.57` pp Bob C4 @ 12 dB, `0.0030` Eve C4, `100%` `2P-BCH` key match, NIST-passing keys, and `76.29 ms` T4 runtime).
   - If you also want **white-box cryptographic key dependence** matching Model A (`WrongKey BobDec -> ~0.08` C4 while `TrueKey Bob -> ~0.95+`), a focused Step 3 follow-up would: (i) train `SecureDSC` using exact reconciled keys (`2P-BCH` `99–100%` or `key_b = key_a` after BCH), (ii) add an explicit **wrong-key hinge term on Bob's own decoder** (`Bob(x, wrong_key)` pushed above uniform floor), and (iii) gate `Decryptor` output/residual strictly via `key_b` modulation so unkeyed skip connections cannot bypass the key.
