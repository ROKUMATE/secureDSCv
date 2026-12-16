"""
Generate Publication-Quality Model A (Base Paper) vs SecureDSCV2 Figures
========================================================================
Creates two dedicated comparison figures for faculty presentation:
  1. figures/fig_modelA_vs_v2_performance.{png,pdf}
  2. figures/fig_modelA_vs_v2_capabilities.{png,pdf}

Reads ONLY verified workspace JSON files. Run from repo root:
    python scripts/plot_modelA_vs_v2.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
STEP2_DIR = os.path.join(RESULTS_DIR, "step2")
FIGURES_DIR = os.path.join(ROOT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, stem):
    pdf_path = os.path.join(FIGURES_DIR, f"{stem}.pdf")
    png_path = os.path.join(FIGURES_DIR, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {png_path} and {pdf_path}")


def plot_performance_comparison():
    eval_a = load_json(os.path.join(RESULTS_DIR, "eval_results_A_verified.json"))
    eval_d = load_json(os.path.join(RESULTS_DIR, "eval_results_D_verified.json"))
    eval_v2 = load_json(os.path.join(STEP2_DIR, "eval_securedsc_v2_results.json"))
    h_a = load_json(os.path.join(ROOT_DIR, "training_history_A.json"))
    h_v2 = load_json(os.path.join(STEP2_DIR, "training_history_v2.json"))

    snrs = eval_a["snr"]
    skeys = [str(s) for s in snrs]

    v2_zc_b1 = [eval_v2["snr_sweeps"]["zero_comm"][k]["bob_1g"] for k in skeys]
    v2_zc_c4 = [eval_v2["snr_sweeps"]["zero_comm"][k]["bob_c4"] for k in skeys]
    v2_2p_b1 = [eval_v2["snr_sweeps"]["bch_2probe"][k]["bob_1g"] for k in skeys]
    v2_2p_c4 = [eval_v2["snr_sweeps"]["bch_2probe"][k]["bob_c4"] for k in skeys]

    v2_zc_e1 = [eval_v2["snr_sweeps"]["zero_comm"][k]["eve_1g"] for k in skeys]
    v2_zc_ec4 = [eval_v2["snr_sweeps"]["zero_comm"][k]["eve_c4"] for k in skeys]
    v2_2p_e1 = [eval_v2["snr_sweeps"]["bch_2probe"][k]["eve_1g"] for k in skeys]
    v2_2p_ec4 = [eval_v2["snr_sweeps"]["bch_2probe"][k]["eve_c4"] for k in skeys]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.8))
    plt.subplots_adjust(wspace=0.26)

    # Panel (a): Bob semantic quality (Model A vs SecureDSCV2)
    ax = axes[0]
    ax.plot(snrs, eval_a["bob"]["1"], "-o", color="#4d4d4d", lw=2.0, ms=5, label="Model A Bob BLEU-1 (Pre-shared Key)")
    ax.plot(snrs, eval_a["cumulative_bleu4"]["bob"], "--o", color="#7f7f7f", lw=1.7, ms=4.5, label="Model A Bob C4 (Pre-shared Key)")
    ax.plot(snrs, v2_zc_b1, "-D", color="#1f77b4", lw=2.2, ms=5.5, label="SecureDSCV2 Bob BLEU-1 (Zero-Comm CSI)")
    ax.plot(snrs, v2_2p_c4, "--*", color="#0055aa", lw=2.0, ms=6.5, label="SecureDSCV2 Bob C4 (2P-BCH CSI)")
    ax.plot(snrs, v2_zc_c4, "-.", color="#2ca02c", lw=1.7, label="SecureDSCV2 Bob C4 (Zero-Comm CSI)")
    ax.plot(snrs, eval_d["cumulative_bleu4"]["bob"], ":^", color="#d62728", lw=1.5, ms=4.5, alpha=0.8, label="Old CSI Baseline (Model D C4)")

    ax.annotate(
        "At 12 dB (no pre-shared key):\n97.70% BLEU-1 | 94.41% C4",
        xy=(12, v2_2p_c4[4]),
        xytext=(6.8, 0.12),
        arrowprops=dict(arrowstyle="->", color="#0055aa", lw=1.1),
        fontsize=7.3,
        color="#004488",
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef6ff", ec="#1f77b4", lw=0.8),
    )
    ax.set_title("(a) Legitimate Receiver (Bob) BLEU vs SNR", fontsize=11)
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("BLEU Score (200 Test Sentences)")
    ax.set_xticks(snrs)
    ax.set_ylim(-0.03, 1.32)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=6.6, loc="upper center", ncol=2, framealpha=0.95)

    # Panel (b): Eavesdropper secrecy (Model A vs SecureDSCV2)
    ax2 = axes[1]
    ax2.plot(snrs, eval_a["eve"]["1"], "-o", color="#4d4d4d", lw=1.9, ms=5, label="Model A Eve BLEU-1")
    ax2.plot(snrs, eval_a["cumulative_bleu4"]["eve"], "--o", color="#7f7f7f", lw=1.6, ms=4.5, label="Model A Eve C4 (0.0011 @12dB)")
    ax2.plot(snrs, v2_zc_e1, "-D", color="#1f77b4", lw=2.0, ms=5, label="SecureDSCV2 Eve BLEU-1 (Zero-Comm)")
    ax2.plot(snrs, v2_zc_ec4, "--D", color="#0055aa", lw=1.8, ms=4.5, label="SecureDSCV2 Eve C4 (0.0030 @12dB)")
    ax2.plot(snrs, v2_2p_e1, ":*", color="#2ca02c", lw=1.7, ms=6, label="SecureDSCV2 Eve BLEU-1 (2P-BCH)")
    ax2.plot(snrs, v2_2p_ec4, "-.", color="#2ca02c", lw=1.4, alpha=0.85, label="SecureDSCV2 Eve C4 (2P-BCH)")
    ax2.plot(snrs, eval_d["cumulative_bleu4"]["eve"], ":^", color="#d62728", lw=1.5, ms=4.5, alpha=0.85, label="Old CSI Model D Eve C4 (Leaks: 0.2127)")
    ax2.set_title("(b) Eavesdropper Suppression (Lower = Better)", fontsize=11)
    ax2.set_xlabel("Channel SNR (dB)")
    ax2.set_ylabel("Eve BLEU Score (200 Test Sentences)")
    ax2.set_xticks(snrs)
    ax2.set_ylim(-0.02, 0.36)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=7.1, loc="upper left", framealpha=0.93)

    # Panel (c): Training convergence (100 epochs)
    ax3 = axes[2]
    ep_a = np.arange(1, len(h_a["loss_bob"]) + 1)
    ep_v2 = np.arange(1, len(h_v2["loss_bob"]) + 1)
    ax3.plot(ep_a, h_a["loss_bob"], color="#4d4d4d", ls="-", lw=1.8, label="Model A L_Bob (Fixed λ=6, 12dB)")
    ax3.plot(ep_a, h_a["loss_eve"], color="#4d4d4d", ls="--", lw=1.6, alpha=0.85, label="Model A L_Eve (3.623 @Ep100)")
    ax3.plot(ep_v2, h_v2["loss_bob"], color="#1f77b4", ls="-", lw=2.2, label="SecureDSCV2 L_Bob (Multi-SNR [9,12,15])")
    ax3.plot(ep_v2, h_v2["loss_eve"], color="#1f77b4", ls="--", lw=2.0, label="SecureDSCV2 L_Eve (3.624 @Ep100)")
    ax3.axhline(3.6, color="#2ca02c", ls="-.", lw=1.2, alpha=0.8, label="Adaptive Eve Floor (3.60)")
    ax3.set_title("(c) Training Loss Convergence (100 Epochs)", fontsize=11)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Cross-Entropy Loss (nats)")
    ax3.set_xlim(1, 102)
    ax3.set_ylim(0, 7.6)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(fontsize=7.2, loc="upper right", framealpha=0.93)

    fig.suptitle(
        "Base Paper Model A (Pre-Shared Key Ceiling) vs SecureDSCV2 (Physical-Layer CSI Keys)",
        fontsize=12.5,
        y=1.02,
    )
    save_fig(fig, "fig_modelA_vs_v2_performance")


def plot_capabilities_comparison():
    kg = load_json(os.path.join(RESULTS_DIR, "csi_keygen_v2_refined_results.json"))
    eval_v2 = load_json(os.path.join(STEP2_DIR, "eval_securedsc_v2_results.json"))

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.7))
    plt.subplots_adjust(wspace=0.28)

    # Panel (a): CSI Key Agreement Rate (what Model A assumes vs what V2 achieves)
    ax = axes[0]
    snrs = [0, 3, 6, 9, 12, 15]
    skeys = [str(s) for s in snrs]
    kar = kg["kar_sweep_2000_trials"]
    ax.axhline(100.0, color="#4d4d4d", ls=":", lw=1.8, label="Model A Assumption: Pre-Shared Key (No CSI)")
    ax.plot(snrs, [kar["Baseline"][k]["exact_pct"] for k in skeys], "--^", color="#d62728", lw=1.7, ms=5, label="Unrefined CSI Keygen Exact Match (0.2% @12dB)")
    ax.plot(snrs, [kar["V2_1Probe_BCH_Chase"][k]["exact_pct"] for k in skeys], "-s", color="#2ca02c", lw=2.0, ms=5, label="SecureDSCV2 1P-BCH+Chase Exact (99.5% @12dB)")
    ax.plot(snrs, [kar["V2_2Probe_BCH_Chase"][k]["exact_pct"] for k in skeys], "-D", color="#1f77b4", lw=2.2, ms=5.5, label="SecureDSCV2 2P-BCH+Chase Exact (100% @9-15dB)")
    ax.plot(snrs, [kar["V2_Odd_ZeroComm_64"][k]["bit_pct"] for k in skeys], "-.", color="#9467bd", lw=1.7, label="SecureDSCV2 Zero-Comm Bit-KAR (89.0% @12dB)")
    ax.set_title("(a) Physical-Layer Key Establishment (No Pre-Sharing)", fontsize=10.6)
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("64-bit Key Agreement Rate (%)")
    ax.set_xticks(snrs)
    ax.set_ylim(-3, 132)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=7.0, loc="upper left", framealpha=0.94)

    # Panel (b): NIST SP 800-22 Statistical Randomness Pass (p-values)
    ax2 = axes[1]
    base_nist = kg["diversity_and_nist"]["Baseline"]["nist_128k"]
    v2_nist = eval_v2["checkpoint_keygen_nist_12db"]["nist_128k"]
    v2_2p_nist = kg["diversity_and_nist"]["V2_2Probe_BCH_Chase"]["nist_128k"]

    cats = ["Baseline CSI\nKeygen", "SecureDSCV2\n(Zero-Comm Ckpt)", "SecureDSCV2\n(2P-BCH)"]
    mono_p = [base_nist["monobit_p"], v2_nist["monobit_p"], v2_2p_nist["monobit_p"]]
    runs_p = [base_nist["runs_p_exact_nist"], v2_nist["runs_p_exact_nist"], v2_2p_nist["runs_p_exact_nist"]]

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax2.bar(x - w / 2, mono_p, w, color="#1f77b4", label="NIST Monobit p-value")
    b2 = ax2.bar(x + w / 2, runs_p, w, color="#2ca02c", label="NIST Exact Runs p-value")
    ax2.axhline(0.01, color="#d62728", ls="--", lw=1.4, label="NIST Pass Threshold (p > 0.01)")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            lbl = f"{h:.3f}" if h >= 0.001 else f"{h:.1e}"
            ax2.annotate(lbl, (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    ax2.set_title("(b) Key Randomness (NIST SP 800-22, 128k bits)", fontsize=10.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("p-value (Model A uses external PRNG)")
    ax2.set_ylim(0, 0.65)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=7.3, loc="upper right", framealpha=0.94)

    # Panel (c): Correlated Eve Spatial Secrecy & Lightweight Footprint
    ax3 = axes[2]
    ce = eval_v2["correlated_eve_12db"]
    rhos = ["0.0", "0.25", "0.5", "0.75", "0.9", "0.99"]
    rx = np.arange(len(rhos))
    ax3.plot(rx, [ce[r]["zero_comm_eve_1g"] for r in rhos], "-o", color="#1f77b4", lw=1.8, label="V2 Zero-Comm Eve BLEU-1")
    ax3.plot(rx, [ce[r]["zero_comm_eve_c4"] for r in rhos], "--o", color="#0055aa", lw=1.8, label="V2 Zero-Comm Eve C4 (0.000 @0.99)")
    ax3.plot(rx, [ce[r]["bch_1p_eve_1g"] for r in rhos], "-s", color="#2ca02c", lw=1.8, label="V2 1P-BCH Eve BLEU-1")
    ax3.plot(rx, [ce[r]["bch_1p_eve_c4"] for r in rhos], "--s", color="#1a7a1a", lw=1.8, label="V2 1P-BCH Eve C4 (0.0044 @0.99)")
    ax3.annotate(
        "Overhead vs Model A:\n+0.479% params (122.9k / 25.77M)\n0.355 ms T4 keygen (0.47% latency)",
        xy=(2.5, 0.02),
        xytext=(0.3, 0.19),
        fontsize=7.5,
        color="#111111",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f6f9ff", ec="#1f77b4", lw=0.9),
    )
    ax3.set_title("(c) Correlated Eve Privacy @ 12 dB & Overhead", fontsize=10.6)
    ax3.set_xticks(rx)
    ax3.set_xticklabels(rhos)
    ax3.set_xlabel("Spatial Correlation ρ_s (Eve vs Bob)")
    ax3.set_ylabel("Co-Trained Eve BLEU (200 Sentences)")
    ax3.set_ylim(-0.01, 0.28)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(fontsize=7.2, loc="upper left", framealpha=0.94)

    fig.suptitle(
        "What SecureDSCV2 Adds Beyond Base Paper Model A: Dynamic CSI Keys, NIST Pass & Spatial Secrecy",
        fontsize=12.5,
        y=1.02,
    )
    save_fig(fig, "fig_modelA_vs_v2_capabilities")


if __name__ == "__main__":
    plot_performance_comparison()
    plot_capabilities_comparison()
