# Enhanced SecureDSC — Verified Path 1 Experimental Report & Base-Paper Comparison

**Base Paper:** J. Shi, Q. Zhang, W. Zeng, S. Li, and Z. Qin, *"Secure Transmission in Wireless Semantic Communications With Adversarial Training,"* *IEEE Commun. Lett.*, vol. 29, no. 3, pp. 487–491, Mar. 2025 (`Secure_Transmission_in_Wireless_Semantic_Communications_With_Adversarial_Training.pdf`).  
**Path 1 Execution Scope:** All numbers in this report are traced directly to saved checkpoints, histories, and JSON files in the repository, supplemented by deterministic, evaluation-only runs under `scripts/` (`seed=42`). No original files (`.py`, `.pt`, `.json`, `validation_report.md`) were modified or overwritten. See [docs/reproducibility_map.md](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/docs/reproducibility_map.md) for the full artifact mapping.

---

## 1. Executive Summary: What We Built vs. the Base Paper & Honest Accuracy Assessment

The base paper (**SecureDSC**, Shi et al., 2025) proposed a Transformer-based symmetric semantic encryption architecture trained adversarially against an eavesdropper (Eve), assuming:
1. **Idealized out-of-band pre-shared keys** shared identically between Alice and Bob (`100%` agreement by assumption).
2. **Fixed adversarial target $\lambda = 6.0$** in $\mathcal{L}_{\text{joint}} = \mathcal{L}_B + |\mathcal{L}_E - \lambda|$ (Shi et al., Eq. 10, p. 489).

### What We Implemented in Enhanced SecureDSC
Across [model.py](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/model.py) (`25,690,948` parameters) and [train.py](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/train.py) (`bert-base-uncased`, $V = 30{,}522$, `seq_len = 20`, `2,051,014` Europarl sentences in `europarl_cache_seqlen20.pt`), we implemented:
1. **CSI-Based Key Generation (`CSIKeyGenerator`, [model.py](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/model.py#L172-L270)):** A `41,280`-parameter MLP (`128 → 128 → 128 → 64`) deriving 64-bit keys from reciprocal noisy Rayleigh CSI estimates ($\hat{\mathbf{h}}_A, \hat{\mathbf{h}}_B \in \mathbb{C}^{64}$), trained with `tanh` continuous relaxation, consistency loss ($\text{MSE}(\mathbf{k}_A, \mathbf{k}_B)$), and anti-collapse diversity loss ($\mathcal{L}_{\text{div}} = \mathcal{L}_{\text{bias}} + 0.5\mathcal{L}_{\text{contr}}$).
2. **Adaptive Bang-Bang $\lambda$ Scheduler (`AdaptiveLambdaScheduler`, [model.py](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/model.py#L279-L331)):** An epoch-level controller ($\lambda_0 = 8.0$, step $\eta = 0.1$, bounds $[1.0, 8.0]$, $G_{\text{target}} = 1.5$ nats) using unit-weight $|\mathcal{L}_{\text{Eve}} - \lambda|$ in `joint_loss`.
3. **Uniform Autoregressive Evaluation & Cryptographic Validation:** All four ablation models (**A, B, C, D**) are evaluated under greedy autoregressive decoding (`autoregressive_decode`) on the same 200 test sentences (`seed=42`), alongside diversity, NIST randomness, MLP attacker, mobility, and correlated-Eve tests.

### Honest Assessment: How Did These Changes Affect Accuracy?
* **When isolating Adaptive $\lambda$ (`Model C` vs. `Model A` with ideal keys):**
  * In the original [ablation_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/ablation_results.json) (12 dB), `Model C` edged out `Model A` (`0.9963` vs. `0.9951` BLEU-1; `0.9800` vs. `0.9763` BLEU-4); in our seeded 12 dB re-evaluation ([ablation_12db_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/ablation_12db_verified.json)), `Model C` (`0.9944 / 0.9732`) and `Model A` (`0.9957 / 0.9804`) are essentially tied at Bob (~`0.9825` vs `0.9865` cumulative BLEU-4), while `Model C` allows Eve to recover (`0.4515` vs. `0.0007` BLEU-4 at 12 dB) because $\lambda$ relaxed to `1.8`.
* **When replacing pre-shared keys with noisy CSI keys (`Model B` and `Model D` vs. `Model A`):**
  * **Neither Model B nor Model D achieves higher raw BLEU than Model A** (which cheats by assuming an ideal out-of-band key). At 15 dB ([eval_results_B_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/eval_results_B_verified.json), [eval_results_D_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/eval_results_D_verified.json), [eval_results_A_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/eval_results_A_verified.json)):
    * **Model A** (ideal pre-shared key): Bob `0.9963` BLEU-1 / `0.9860` BLEU-4, Eve `0.1559` / `0.0003`
    * **Model B** (CSI keys + fixed $\lambda=6.0$): Bob **`0.9692`** BLEU-1 / **`0.8942`** BLEU-4 (`0.9223` cum. BLEU-4), Eve **`0.2175`** / **`0.0098`**
    * **Model D** (CSI keys + adaptive $\lambda$): Bob `0.9349` BLEU-1 / `0.7486` BLEU-4 (`0.8172` cum. BLEU-4), Eve `0.5846` / `0.1522`
  * **Why Model B is currently our strongest CSI-key model, and why Model D underperforms Model B:**
    1. **Noise resilience of `CSIKeyGenerator` (`A → B`):** Under 12 dB independent CSI noise, bit-level agreement is `~81.0%–81.7%` and exact 64-bit agreement is only `0.10%–0.20%` (`0.50%–0.75%` at 15 dB). Even though >99% of 64-bit keys contain ~11–12 mismatched bits, **Model B still achieves `95.10%` BLEU-1 / `82.63%` BLEU-4 at 12 dB (`96.92% / 89.42%` at 15 dB)** while holding Eve to `< 1%` BLEU-4—whereas conventional bit-exact cryptography fails completely without error-free reconciliation.
    2. **Over-relaxed target gap $G_{\text{target}} = 1.5$ in Model D (`B → D`):** Model B converged smoothly with $\mathcal{L}_{\text{Bob}} = 0.4042, \mathcal{L}_{\text{Eve}} = 3.3661$ (gap `2.96` nats). In Model D, targeting `1.5` nats caused $\lambda$ to decay from `8.0` to `2.4` ([training_history.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/training_history.json)), which inside $|\mathcal{L}_{\text{Eve}} - \lambda|$ pulled $\mathcal{L}_{\text{Eve}}$ *down* to `2.2238` and degraded Bob to `0.7330`. Consequently, **Model B outperforms Model D at every SNR from `0` to `15` dB in both Bob accuracy and Eve suppression.**

---

## 2. Verified Training Runs & Convergence (`training_history*.json` & Checkpoints)

| Run / Model | Epochs | Optimizer & LR | Batch / Seq Len | Ep. 1 $\mathcal{L}_{\text{Bob}} / \mathcal{L}_{\text{Eve}}$ | Ep. 50 $\mathcal{L}_{\text{Bob}} / \mathcal{L}_{\text{Eve}}$ | Final $\mathcal{L}_{\text{Bob}} / \mathcal{L}_{\text{Eve}}$ | Final Gap / $\lambda$ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Model A** (`securedsc_model_A.pt`) | `101` | `Adam`, `2.5e-4`, `wd=0` | `512` / `20` | `4.6292` / `5.6135` | `0.2858` / `3.7125` | `0.1403` / `3.6226` | `3.4823` / `6.00` (fixed) |
| **Model B** (`securedsc_model_B.pt`) | `101` | `Adam`, `2.5e-4`, `wd=0` | `512` / `20` | `4.5695` / `5.5805` | `0.5976` / `3.3300` | `0.4042` / `3.3661` | `2.9619` / `6.00` (fixed) |
| **Model C** (`securedsc_model_C.pt`) | `101` | `Adam`, `2.5e-4`, `wd=0` | `512` / `20` | `4.6173` / `5.5401` | `0.2541` / `3.5807` | `0.2034` / `1.6938` | `1.4904` / `1.80` |
| **Model D** (`securedsc_enhanced.pt`) | `100` | `Adam`, `2.5e-4`, `wd=0` | `512` / `20` | `4.5987` / `5.5674` | `0.5984` / `3.1905` | `0.7330` / `2.2238` | `1.4908` / `2.40` |

![Verified Training Dynamics](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig3_training_curves.png)  
*(Plot generated by [scripts/plot_figures.py](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/scripts/plot_figures.py); see [fig3_training_curves.pdf](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig3_training_curves.pdf). Neither Model A nor Model B exhibits the epoch-20 instability spikes shown in the earlier draft Fig. 3, whose logs do not exist in the repository.)*

---

## 3. Verified Multi-SNR Autoregressive BLEU Performance (`0–15` dB, 200 Test Sentences)

All numbers below were computed via [scripts/eval_snr_sweep.py](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/scripts/eval_snr_sweep.py) (`seed=42`, `seq_len=20`, greedy autoregressive decoding, `0` skipped sentences). Note that `evaluate.py`'s `bleu_score` computes **per-$n$-gram precision $\times$ BP** (`Bob-1g`, `Bob-4g`), so **standard cumulative geometric-mean BLEU-4** (`Bob-C4`, Eq. 16) is also reported for completeness.

### 3.1 Full SNR Sweep Across All Four Saved Checkpoints

| SNR (dB) | Model A (`securedsc_model_A.pt`) Bob `1g / 4g (C4)` | Model A Eve `1g / 4g` | Model B (`securedsc_model_B.pt`) Bob `1g / 4g (C4)` | Model B Eve `1g / 4g` | Model C (`securedsc_model_C.pt`) Bob `1g / 4g (C4)` | Model C Eve `1g / 4g` | Model D (`securedsc_enhanced.pt`) Bob `1g / 4g (C4)` | Model D Eve `1g / 4g` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0.2452 / 0.0020 (0.0039)` | `0.1503 / 0.0000` | `0.1702 / 0.0007 (0.0015)` | `0.1567 / 0.0003` | `0.2193 / 0.0081 (0.0108)` | `0.1521 / 0.0017` | `0.1180 / 0.0000 (0.0000)` | `0.1414 / 0.0013` |
| **3** | `0.5222 / 0.0707 (0.1309)` | `0.1506 / 0.0003` | `0.3848 / 0.0193 (0.0327)` | `0.1553 / 0.0000` | `0.5055 / 0.0935 (0.1364)` | `0.2565 / 0.0253` | `0.3073 / 0.0064 (0.0135)` | `0.2404 / 0.0058` |
| **6** | `0.8613 / 0.5766 (0.6847)` | `0.1541 / 0.0003` | `0.6547 / 0.1960 (0.2887)` | `0.1836 / 0.0010` | `0.8371 / 0.4858 (0.6022)` | `0.4330 / 0.1315` | `0.6145 / 0.1377 (0.2194)` | `0.3988 / 0.0385` |
| **9** | `0.9809 / 0.9247 (0.9489)` | `0.1469 / 0.0003` | `0.8926 / 0.6540 (0.7391)` | `0.1995 / 0.0053` | `0.9748 / 0.8922 (0.9271)` | `0.6257 / 0.3234` | `0.8217 / 0.4353 (0.5522)` | `0.5005 / 0.0905` |
| **12** | `0.9957 / 0.9804 (0.9865)` | `0.1544 / 0.0007` | `0.9510 / 0.8263 (0.8785)` | `0.2110 / 0.0081` | `0.9944 / 0.9732 (0.9825)` | `0.7313 / 0.4515` | `0.9065 / 0.6500 (0.7366)` | `0.5691 / 0.1406` |
| **15** | `0.9963 / 0.9860 (0.9904)` | `0.1559 / 0.0003` | `0.9692 / 0.8942 (0.9223)` | `0.2175 / 0.0098` | `0.9975 / 0.9845 (0.9900)` | `0.7743 / 0.5182` | `0.9349 / 0.7486 (0.8172)` | `0.5846 / 0.1522` |

![Verified BLEU vs SNR](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig2_bleu_vs_snr.png)

### 3.2 12 dB Ablation Comparison (Original Unseeded vs. Seeded Verified Run)

| Model | Original [ablation_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/ablation_results.json) (`Bob 1g / 4g | Eve 1g / 4g`) | Verified [ablation_12db_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/ablation_12db_verified.json) (`Bob 1g / 4g (C4) | Eve 1g / 4g (C4)`) |
| :--- | :---: | :---: |
| **Model A** | `0.9951 / 0.9763` \| `0.1506 / 0.0003` | `0.9957 / 0.9804 (0.9865)` \| `0.1544 / 0.0007 (0.0011)` |
| **Model B** | `0.9565 / 0.8438` \| `0.2172 / 0.0054` | `0.9510 / 0.8263 (0.8785)` \| `0.2110 / 0.0081 (0.0116)` |
| **Model C** | `0.9963 / 0.9800` \| `0.7013 / 0.4504` | `0.9944 / 0.9732 (0.9825)` \| `0.7313 / 0.4515 (0.5359)` |
| **Model D** | `0.9169 / 0.6742` \| `0.5631 / 0.1299` | `0.9065 / 0.6500 (0.7366)` \| `0.5691 / 0.1406 (0.2127)` |

![12 dB Ablation Chart](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig5_ablation_12db.png)

*(Note: Original [eval_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/eval_results.json)—which reported `12 dB: 0.9330 / 0.7244`, `15 dB: 0.9523 / 0.7995`, and `key_agreement_avg = 100.0`—is unverified because its originating checkpoint is missing from the repository and does not match `securedsc_enhanced.pt`.)*

---

## 4. Verified CSI Key Agreement, Diversity, Randomness & Security ([validation_results_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/validation_results_verified.json))

### 4.1 Bit-Level vs. Exact 64-Bit Key Agreement Rate (`2,000` trials per SNR, `seed=42`)

| SNR (dB) | Model D Bit Agreement | Model D Exact 64-Bit KAR | Model B Bit Agreement | Model B Exact 64-Bit KAR |
| :---: | :---: | :---: | :---: | :---: |
| **0** | `59.20%` | `0.00%` | `59.75%` | `0.00%` |
| **3** | `63.94%` | `0.00%` | `64.48%` | `0.00%` |
| **6** | `69.98%` | `0.05%` | `69.55%` | `0.00%` |
| **9** | `75.68%` | `0.15%` | `75.95%` | `0.00%` |
| **12** | `81.43%` | `0.20%` | `80.97%` | `0.20%` |
| **15** | `86.06%` | `0.50%` | `86.38%` | `0.75%` |

*(Under ideal noiseless reciprocity $\hat{\mathbf{h}}_A = \hat{\mathbf{h}}_B$, agreement is `100.0%` by determinism.)*

### 4.2 Key Diversity, NIST SP 800-22 Tests, Min-Entropy & Attacker Prediction (`securedsc_enhanced.pt`, `seed=42`)

| Test / Metric | Verified Result ([validation_results_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/validation_results_verified.json)) | Original [validation_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/validation_results.json) | Outcome & Technical Note |
| :--- | :--- | :--- | :--- |
| **Exp 1.1 Diversity (`10,000` keys)** | `9,977` unique (`99.77%`), Hamming `31.88/64` (`49.82%`), var mean `0.9964` (min `0.9842`), `0` dead bits, max repeat `4` | `9,977` unique (`99.77%`), Hamming `31.89/64` (`49.84%`), var mean `0.9965`, `0` dead bits | **PASS** — No key collapse |
| **Exp 1.2 Monobit (`128,000` bits)** | `64,651` ones (`50.51%`), $S_{\text{obs}} = 3.6392$, $p = 0.000273$ | `50.59%`, $p = 2.7 \times 10^{-5}$ | **FAIL** ($\alpha = 0.01$) — Residual ~0.5% bias |
| **Exp 1.2 Runs (Exact NIST SP 800-22)** | `65,249` runs, $\pi=0.505086 < \tau=0.00559$, **$p = 2.22 \times 10^{-12}$** *(Note: `validate_keys.py` line 220 printed `p=0.9844` due to an inflated `var_runs` bug)* | `65,420` runs, **$p = 0.0$** (prerequisite fail) | **FAIL** — Both runs fail true NIST SP 800-22 Runs test |
| **Exp 1.2 Per-Bit Bias** | `0/64` outside `40–60%`, `0/64` outside `20–80%` | `0/64` outside `40–60%`, `0/64` outside `20–80%` | **PASS** |
| **Exp 1.2 Within-Key Autocorrelation** | Lags `1, 2, 4, 8`: `0.4903, 0.5017, 0.4975, 0.5065` | *Truncated at line 31* | **PASS** (custom metric within $0.50 \pm 0.10$) |
| **Exp 1.2 Min-Entropy (`2,000` keys)** | **`59.57 / 64` bits** (`avg=0.9308`, `worst=0.8097`; all 64 `per_bit_prob_ones` saved) | *Truncated at line 31* (`59.33` in unseeded run) | Summed per-bit min-entropy |
| **Exp 1.3 MLP Attacker (`50k/10k`, `50` ep)** | **`50.39%` bit accuracy**, **`0.00%` exact match**, Hamming `31.75/64`, `0/64` bits `>55%` (max `52.29%`) | *Truncated at line 31* (`50.37%` in `validation_report.md`) | **PASS** — Near 50% chance level |

---

## 5. Stress Tests ([stress_tests_results.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/stress_tests_results.json))

* **Mobility / Temporal Correlation (`Exp 2.4`, 12 dB, Gauss–Markov $\rho_t$, bit-level agreement over 1,024 trials):**  
  `1.00: 82.09%`, `0.99: 81.05%`, `0.95: 77.69%`, `0.90: 73.98%`, `0.85: 70.91%`, `0.80: 68.04%`, `0.70: 63.87%`. *(No physical speed / $f_c$ / $\Delta t$ mapping exists in code.)*
* **Correlated Eavesdropper (`Exp 2.5`, 12 dB, 100 sentences, co-trained Eve using `key_proj(CSIKeyGenerator(h_E))`):**  
  `0.00: 55.86% / 13.54%`, `0.25: 53.60% / 12.49%`, `0.50: 56.64% / 14.96%`, `0.75: 55.82% / 14.59%`, `0.90: 56.70% / 13.44%`, `0.99: 52.58% / 9.35%`.

![Verified Stress Tests](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/figures/fig4_stress_tests.png)

---

## 6. Verified Computational Profile: Parameters, FLOPs & CPU Latency ([profile_results_verified.json](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/results/profile_results_verified.json))

Measured via [scripts/profile_models.py](file:///C:/Users/krish/Downloads/imp_necessary/imp_necessary/scripts/profile_models.py) (`batch_size=1`, `seq_len=20`, `19` AR steps, **KV cache OFF**, `torch.utils.flop_counter.FlopCounterMode` with MHA fastpath temporarily disabled for tracing, CPU-only: `Intel64 Family 6 Model 186 Stepping 2`, `12` PyTorch threads, `PyTorch 2.12.0+cpu`):

| Module | Exact Parameters | Exact FLOPs ($L=20$) | CPU Mean Latency (ms) | CPU Median Latency (ms) | Warmup / Runs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CSI key generator** | `41,280` (`0.16 MB`) | `8.19 × 10^4` (`81,920`) | `0.590` | `0.535` | `50` / `500` |
| **Transmitter (Alice: encoder + keygen + cipher)** | `5,629,136` | `6.65 × 10^7` (`66,453,504`) | `23.44` | `23.53` | `20` / `100` |
| **Legitimate receiver (Bob: full AR, $L=20$, no cache)** | `10,030,906` *(decoders only)* | `1.98 × 10^9` (`1,977,682,944`) | `545.85` | `549.01` | `5` / `30` |
| **Eavesdropper receiver (Eve: full AR, $L=20$, no cache)** | `10,030,906` *(decoders only)* | `1.98 × 10^9` (`1,977,584,640`) | `535.31` | `533.17` | `5` / `30` |
| **End-to-end (Alice TX + Bob AR RX)** | `25,690,948` *(full model)* | `2.04 × 10^9` (`2,044,136,448`) | `577.54` | `568.32` | `5` / `30` |

* **Hardware & Table IX gap:** Because no CUDA GPU is present in this environment (`cuda_available: false`), **GPU latencies cannot be measured here** (`UNKNOWN` on this machine). Notice also that the earlier paper Table IX's FLOPs (`1.44 × 10^8` TX, `2.88 × 10^8` RX) and per-party parameter counts (`5,629,056`, `10,069,186`, `10,031,938`) do not match `model.py` (`6.65 × 10^7` TX, `1.98 × 10^9` AR RX due to 19 uncached steps over the `30,522`-token projection head).

---

## 7. Remaining Unverified Items from Original Paper Draft

1. **Original `eval_results.json` (Table III) & Fig. 3 spikes:** No saved checkpoint or training history reproduces them.
2. **Table IX GPU latencies:** Require running `scripts/profile_models.py` (with `cuda` + `torch.cuda.synchronize()` added) on an NVIDIA GPU machine.
3. **Prior-work claims on teacher forcing (`[8]` Shi et al. & `[7]` ESCS):** Both prior papers explicitly state inference from BOS / word-by-word decoding; only `DeepSC [2]` greedy decoding and Shi et al.'s unit-weight loss $\mathcal{L}_B + |\mathcal{L}_E - \lambda|$ are confirmed.
