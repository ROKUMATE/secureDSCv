# Enhanced SecureDSC Step 2 — Ready-to-Run Kaggle & Colab GPU Package

Everything needed to run Step 2 (`SecureDSCV2` + `DecoupledAdaptiveLambdaScheduler` + Step 1 `CSIKeyGeneratorV2Odd` & `BCH+Chase-2+Toeplitz` evaluation + Table IX GPU latency profiling) is packaged in this `cloud/` folder:

| File | Purpose |
| :--- | :--- |
| `securedsc_step2_bundle.zip` | Single compressed upload bundle containing all `14` required files (`europarl_cache_seqlen20.pt`, `securedsc_model_B.pt`, `csi_keygen_v2_refined.pt`, scripts, and offline `tokenizer/`) |
| `SecureDSC_Step2_Kaggle.ipynb` | Kaggle GPU notebook (`GPU T4 x2` / `P100`, pre-configured with optimal Kaggle defaults, works offline too) |
| `SecureDSC_Step2_Colab.ipynb` | Google Colab GPU notebook with Google Drive checkpoints & auto-resume |

---

## Optimal Kaggle Hyperparameters Pre-Configured in `SecureDSC_Step2_Kaggle.ipynb`

| Setting | Default Value | Why It Is Optimal |
| :--- | :---: | :--- |
| `RUN_MODE` | `'from_scratch_100'` | Full `100` epochs matching Model A/B/C/D for clean paper comparisons (`30` epochs available via `'warm_start_30'`) |
| `BATCH_SIZE` / `MICRO_BATCH` | `1024` / `256` | Keeps `batch_size=1024` optimization while splitting backward passes into `256`-sample micro-batches so Phase 2 stays safely within ~3–4 GB on `14.56 GB` T4/P100 GPUs |
| Peak `LR` & Schedule | `4.0e-4` -> `4.0e-5` *(auto)* | 2-epoch linear warmup (`4e-5 -> 4e-4`) + smooth cosine decay to `10%` min LR (`2.0e-4 -> 2.0e-5` if warm-start) |
| Data Caching | GPU VRAM tensor slice | Caches the ~295 MB train tensor in GPU VRAM when >=8 GB is free, eliminating `DataLoader` IPC bottlenecks on 2-CPU Kaggle VMs |
| `KEY_MODE` / `BCH_MIX_PROB` | `'hybrid_bch'` / `0.50` | Mixes 50% zero-comm CSI keys + 50% empirical 1P-BCH keys so one model excels under both zero-comm & BCH reconciliation |
| `FREEZE_KEYGEN` | `True` | Locks Step 1 `CSIKeyGeneratorV2Odd` (`88.96%` 12 dB KAR, NIST Monobit `p=0.4743`, Runs `p=0.8701`) |
| `TARGET_GAP` / `EVE_FLOOR` | `3.35` / `3.60` nats | Calibrated from Model A's unconditional Europarl ceiling (`L_Eve = 3.6226`, `gap = 3.4823`) so $\lambda$ stabilizes instead of saturating |
| `TRAIN_SNRS` | `'9 12 15'` | Improves channel robustness without drowning gradients in `0–6` dB noise |

---

## Running on Kaggle GPU (3 Steps)

1. **Upload dataset (1 file):**  
   Kaggle -> **Datasets -> + New Dataset** -> drop **`cloud/securedsc_step2_bundle.zip`**. Name it e.g. `securedsc-step2`.
2. **Import notebook:**  
   Kaggle -> **Code -> + New Notebook -> File -> Import Notebook** -> select **`cloud/SecureDSC_Step2_Kaggle.ipynb`**.
3. **Configure & Run:**  
   * Right sidebar -> **Add Input** -> select your `securedsc-step2` dataset.
   * **Settings -> Accelerator -> `GPU T4 x2`** *(recommended)* or `GPU P100`.
   * Run once with `RUN_MODE = 'smoke_test'` (~10s check), switch back to `RUN_MODE = 'from_scratch_100'`, and click **Save Version -> Save & Run All (Commit)**.
   * Download **`step2_outputs.zip`** from the **Output** tab when complete.
