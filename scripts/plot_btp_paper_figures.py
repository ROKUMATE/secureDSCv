"""
Generate IEEE-Style Figures for the BTP-Format SecureDSCV2 Paper
==================================================================
Comparisons ONLY across:
  - Model A (Base Paper Protocol: Pre-shared random keys, fixed lambda=6.0)
  - Model B (Ablation 1: Unreconciled CSI keys, fixed lambda=6.0)
  - Model C (Ablation 2: Pre-shared random keys, bang-bang adaptive lambda)
  - SecureDSCV2 (Proposed: Odd-CSI + BCH/Chase-2/Toeplitz + Decoupled Adaptive lambda)

Zero references to prior prototype versions. Run after collect_paper_v2_stats.py:
    python scripts/plot_btp_paper_figures.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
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
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {png_path} and {pdf_path}")


def plot_architecture_diagram():
    fig, ax = plt.subplots(figsize=(12.2, 4.5))
    ax.set_xlim(0, 122)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", ec="#222222", lw=1.1, ls="-", fs=8.3, bold=False):
        r = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.8",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls
        )
        ax.add_patch(r)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=("bold" if bold else "normal"), color="#111111"
        )

    def arr(x1, y1, x2, y2, color="#222222", ls="-", lw=1.2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, mutation_scale=10)
        )

    # Outer group regions (leaving Input text m and Output m_hat / m_bar cleanly outside)
    ax.add_patch(patches.Rectangle((8.5, 22), 43.8, 21.5, fill=False, ls="--", lw=0.9, ec="#888888"))
    ax.text(30.4, 44.3, "Alice (Transmitter)", ha="center", va="bottom", fontsize=9, color="#444444", fontweight="bold")

    ax.add_patch(patches.Rectangle((69.3, 22), 43.8, 21.5, fill=False, ls="--", lw=0.9, ec="#888888"))
    ax.text(91.2, 44.3, "Bob (Legitimate Receiver)", ha="center", va="bottom", fontsize=9, color="#444444", fontweight="bold")

    ax.add_patch(patches.Rectangle((69.3, 2.0), 43.8, 16.5, fill=False, ls="--", lw=0.9, ec="#b22222"))
    ax.text(91.2, 0.2, "Eve (Passive Eavesdropper)", ha="center", va="bottom", fontsize=9, color="#b22222", fontweight="bold")

    # Alice pipeline
    ax.text(4.0, 36.8, "Input\ntext m", ha="center", va="center", fontsize=8.5, fontweight="bold")
    arr(7.2, 36.8, 9.8, 36.8)
    box(10.0, 33.8, 11.0, 6.0, "Semantic\nEncoder", fc="#f4f8fc", ec="#1f77b4")
    arr(21.4, 36.8, 24.4, 36.8)
    ax.text(22.9, 38.2, "F", fontsize=8, ha="center")
    box(24.7, 33.8, 11.0, 6.0, "Encryptor", fc="#f4f8fc", ec="#1f77b4")
    arr(36.1, 36.8, 39.1, 36.8)
    ax.text(37.6, 38.2, "C", fontsize=8, ha="center")
    box(39.4, 33.8, 11.5, 6.0, "Channel\nEncoder", fc="#f4f8fc", ec="#1f77b4")

    # Wireless channel
    box(54.8, 32.8, 11.8, 8.0, "Wireless\nChannel\n(AWGN)", fc="#e5e7eb", ec="#111111", bold=True)
    arr(51.3, 36.8, 54.4, 36.8)
    ax.text(52.9, 38.2, "x", fontsize=8.5, ha="center")

    # Bob pipeline
    arr(67.0, 36.8, 70.6, 36.8)
    ax.text(68.8, 38.2, "y_B", fontsize=8, ha="center")
    box(71.0, 33.8, 11.2, 6.0, "Channel\nDecoder", fc="#f4f8fc", ec="#1f77b4")
    arr(82.6, 36.8, 85.4, 36.8)
    box(85.7, 33.8, 11.0, 6.0, "Decryptor", fc="#f4f8fc", ec="#1f77b4")
    arr(97.1, 36.8, 100.0, 36.8)
    box(100.3, 33.8, 11.5, 6.0, "Semantic\nDecoder", fc="#f4f8fc", ec="#1f77b4")
    arr(112.2, 36.8, 115.2, 36.8)
    ax.text(117.8, 36.8, "Output\nm_hat", ha="center", va="center", fontsize=8.5, fontweight="bold")

    # CSI KeyGen V2Odd + BCH + Toeplitz
    box(19.5, 23.4, 21.0, 6.2, "CSIKeyGenV2Odd\n+ Guard-Band + BCH(127)", fc="#edf7ed", ec="#2ca02c", fs=7.7, bold=True)
    box(52.5, 23.4, 15.8, 6.2, "Reciprocal Channel\nh  &  Public Helpers\n(Syndrome / Mask)", fc="#f5f5f5", ec="#555555", ls="--", fs=7.3)
    box(81.5, 23.4, 20.5, 6.2, "CSIKeyGenV2Odd\n+ Chase-2 + Toeplitz", fc="#edf7ed", ec="#2ca02c", fs=7.7, bold=True)

    arr(52.1, 26.5, 40.9, 26.5, color="#2ca02c", ls="--")
    arr(68.7, 26.5, 81.1, 26.5, color="#2ca02c", ls="--")
    arr(30.2, 29.9, 30.2, 33.4, color="#2ca02c")
    ax.text(31.8, 31.6, "k_A", fontsize=8, color="#1a7a1a", fontweight="bold")
    arr(91.2, 29.9, 91.2, 33.4, color="#2ca02c")
    ax.text(92.8, 31.6, "k_B", fontsize=8, color="#1a7a1a", fontweight="bold")

    # Eve interception & branch
    ax.plot([68.4, 68.4], [36.8, 13.0], color="#b22222", lw=1.2)
    arr(68.4, 13.0, 70.6, 13.0, color="#b22222")
    ax.text(66.5, 20.0, "y_E", fontsize=8.5, color="#b22222", fontweight="bold")

    box(71.0, 10.0, 11.2, 6.0, "Eve Channel\nDecoder", fc="#fff4f4", ec="#b22222")
    arr(82.6, 13.0, 85.4, 13.0, color="#b22222")
    box(85.7, 10.0, 11.0, 6.0, "Eve\nDecryptor", fc="#fff4f4", ec="#b22222")
    arr(97.1, 13.0, 100.0, 13.0, color="#b22222")
    box(100.3, 10.0, 11.5, 6.0, "Eve Semantic\nDecoder", fc="#fff4f4", ec="#b22222")
    arr(112.2, 13.0, 115.2, 13.0, color="#b22222")
    ax.text(117.8, 13.0, "Output\nm_bar", ha="center", va="center", fontsize=8.5, color="#b22222", fontweight="bold")

    box(84.2, 3.0, 14.0, 4.2, "Random Key r ~ N(0,I)", fc="#ffffff", ec="#777777", fs=7.6)
    arr(91.2, 7.5, 91.2, 9.6, color="#555555")

    # Adaptive scheduler callout
    box(2.0, 5.2, 54.0, 11.6,
        "Decoupled Adaptive Adversarial Training\n"
        "tau_E(t) = max(3.60, EMA(L_Bob) + 3.35)\n"
        "L_joint = L_Bob + lambda(t) * ReLU(tau_E(t) - L_Eve)\n"
        "Multi-SNR [9, 12, 15] dB Warmup+Cosine LR  +  50% Hybrid BCH",
        fc="#eef4fc", ec="#1f77b4", fs=7.8)
    arr(56.4, 11.0, 68.0, 11.0, color="#1f77b4", ls=":")

    save_fig(fig, "fig_btp_v2_arch")


def plot_bleu_ablation():
    ea = load_json(os.path.join(RESULTS_DIR, "eval_results_A_verified.json"))
    eb = load_json(os.path.join(RESULTS_DIR, "eval_results_B_verified.json"))
    ec = load_json(os.path.join(RESULTS_DIR, "eval_results_C_verified.json"))
    ev2 = load_json(os.path.join(STEP2_DIR, "eval_securedsc_v2_results.json"))

    snrs = ea["snr"]
    skeys = [str(s) for s in snrs]

    v2_zc_b1 = [ev2["snr_sweeps"]["zero_comm"][k]["bob_1g"] for k in skeys]
    v2_zc_c4 = [ev2["snr_sweeps"]["zero_comm"][k]["bob_c4"] for k in skeys]
    v2_zc_e1 = [ev2["snr_sweeps"]["zero_comm"][k]["eve_1g"] for k in skeys]
    v2_zc_ec4 = [ev2["snr_sweeps"]["zero_comm"][k]["eve_c4"] for k in skeys]
    v2_2p_c4 = [ev2["snr_sweeps"]["bch_2probe"][k]["bob_c4"] for k in skeys]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.35))
    plt.subplots_adjust(wspace=0.22)

    # Panel (a): BLEU-1
    ax = axes[0]
    ax.plot(snrs, ea["bob"]["1"], "-o", color="#4d4d4d", lw=1.7, ms=4.5, label="Model A (Base) — Bob")
    ax.plot(snrs, eb["bob"]["1"], "-s", color="#2ca02c", lw=1.7, ms=4.5, label="Model B (Abl. CSI) — Bob")
    ax.plot(snrs, ec["bob"]["1"], "-^", color="#ff7f0e", lw=1.6, ms=4.5, label="Model C (Abl. Bang-Bang λ) — Bob")
    ax.plot(snrs, v2_zc_b1, "-D", color="#1f77b4", lw=2.2, ms=5.0, label="SecureDSCV2 (Ours) — Bob")

    ax.plot(snrs, ea["eve"]["1"], "--o", color="#4d4d4d", lw=1.3, ms=3.8, alpha=0.8, label="Model A — Eve")
    ax.plot(snrs, eb["eve"]["1"], "--s", color="#2ca02c", lw=1.3, ms=3.8, alpha=0.8, label="Model B — Eve")
    ax.plot(snrs, ec["eve"]["1"], "--^", color="#ff7f0e", lw=1.6, ms=4.2, label="Model C — Eve (Leaks)")
    ax.plot(snrs, v2_zc_e1, "--D", color="#1f77b4", lw=1.6, ms=4.2, label="SecureDSCV2 (Ours) — Eve")

    ax.set_title("(a) Word-Level BLEU-1 vs. SNR", fontsize=10.5)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("BLEU Score (200 Test Sentences, AR)")
    ax.set_xticks(snrs)
    ax.set_ylim(-0.03, 1.28)
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(fontsize=6.6, loc="upper center", ncol=2, framealpha=0.95)

    # Panel (b): Cumulative BLEU-4
    ax2 = axes[1]
    ax2.plot(snrs, ea["cumulative_bleu4"]["bob"], "-o", color="#4d4d4d", lw=1.7, ms=4.5, label="Model A (Base) — Bob C4")
    ax2.plot(snrs, eb["cumulative_bleu4"]["bob"], "-s", color="#2ca02c", lw=1.7, ms=4.5, label="Model B (Abl. CSI) — Bob C4")
    ax2.plot(snrs, ec["cumulative_bleu4"]["bob"], "-^", color="#ff7f0e", lw=1.6, ms=4.5, label="Model C (Abl. λ) — Bob C4")
    ax2.plot(snrs, v2_zc_c4, "-D", color="#1f77b4", lw=2.2, ms=5.0, label="SecureDSCV2 (Zero-Comm) — Bob C4")
    ax2.plot(snrs, v2_2p_c4, ":*", color="#004c99", lw=1.8, ms=6.0, label="SecureDSCV2 (2P-BCH) — Bob C4")

    ax2.plot(snrs, ec["cumulative_bleu4"]["eve"], "--^", color="#ff7f0e", lw=1.7, ms=4.2, label="Model C — Eve C4 (0.536 @12dB)")
    ax2.plot(snrs, eb["cumulative_bleu4"]["eve"], "--s", color="#2ca02c", lw=1.3, ms=3.8, alpha=0.8, label="Model B — Eve C4")
    ax2.plot(snrs, v2_zc_ec4, "--D", color="#1f77b4", lw=1.6, ms=4.0, label="SecureDSCV2 — Eve C4 (0.003 @12dB)")

    ax2.set_title("(b) Phrase-Level Cumulative BLEU-4 vs. SNR", fontsize=10.5)
    ax2.set_xlabel("SNR (dB)")
    ax2.set_ylabel("Cumulative BLEU-4 (AR Decoding)")
    ax2.set_xticks(snrs)
    ax2.set_ylim(-0.03, 1.08)
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(fontsize=6.7, loc="upper left", ncol=1, framealpha=0.94)

    save_fig(fig, "fig_btp_v2_bleu_ablation")


def plot_training_dynamics():
    ha = load_json(os.path.join(ROOT_DIR, "training_history_A.json"))
    hb = load_json(os.path.join(ROOT_DIR, "training_history_B.json"))
    hc = load_json(os.path.join(ROOT_DIR, "training_history_C.json"))
    hv2 = load_json(os.path.join(STEP2_DIR, "training_history_v2.json"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    plt.subplots_adjust(wspace=0.25)

    ep_a = np.arange(1, len(ha["loss_bob"]) + 1)
    ep_b = np.arange(1, len(hb["loss_bob"]) + 1)
    ep_c = np.arange(1, len(hc["loss_bob"]) + 1)
    ep_v2 = np.arange(1, len(hv2["loss_bob"]) + 1)

    ax = axes[0]
    ax.plot(ep_a, ha["loss_bob"], color="#4d4d4d", ls="-", lw=1.4, label="Model A L_Bob (Fixed λ=6)")
    ax.plot(ep_a, ha["loss_eve"], color="#4d4d4d", ls=":", lw=1.4, label="Model A L_Eve")
    ax.plot(ep_b, hb["loss_bob"], color="#2ca02c", ls="-", lw=1.5, label="Model B L_Bob (CSI, Fixed λ=6)")
    ax.plot(ep_b, hb["loss_eve"], color="#2ca02c", ls="--", lw=1.3, alpha=0.8, label="Model B L_Eve")
    ax.plot(ep_c, hc["loss_bob"], color="#ff7f0e", ls="-", lw=1.5, label="Model C L_Bob (Bang-Bang λ)")
    ax.plot(ep_c, hc["loss_eve"], color="#ff7f0e", ls="--", lw=1.6, label="Model C L_Eve (Collapses -> 1.69)")
    ax.plot(ep_v2, hv2["loss_bob"], color="#1f77b4", ls="-", lw=2.2, label="SecureDSCV2 L_Bob (Multi-SNR)")
    ax.plot(ep_v2, hv2["loss_eve"], color="#1f77b4", ls="--", lw=1.9, label="SecureDSCV2 L_Eve (Floor 3.62)")
    ax.set_title("(a) Adversarial Cross-Entropy Loss Convergence", fontsize=10.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (nats)")
    ax.set_ylim(0, 7.2)
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(fontsize=6.8, loc="upper right", framealpha=0.94)

    ax2 = axes[1]
    ax2.plot(ep_c, hc["lambda"], color="#ff7f0e", ls="--", lw=1.8, label="Model C λ(t) (Relaxes -> 1.80)")
    ax2.plot(ep_v2, hv2["lambda"], color="#1f77b4", ls="-", lw=2.1, label="SecureDSCV2 λ(t) (PI -> 3.00)")
    ax2.axhline(6.0, color="#4d4d4d", ls=":", lw=1.3, label="Model A & B Fixed λ = 6.0")
    ax2.set_title("(b) Adaptive Secrecy Controller Dynamics", fontsize=10.5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Controller Weight λ(t)", color="#1f77b4")
    ax2.set_ylim(0.5, 11.5)
    ax2.grid(True, ls=":", alpha=0.6)

    ax2r = ax2.twinx()
    gap_c = np.array(hc["loss_eve"]) - np.array(hc["loss_bob"])
    ax2r.plot(ep_c, gap_c, color="#d62728", ls=":", lw=1.6, label="Model C Gap (1.49 nats)")
    ax2r.plot(ep_v2, hv2["gap"], color="#9467bd", ls="-", lw=2.0, label="SecureDSCV2 Gap (3.27 nats)")
    ax2r.axhline(3.35, color="#9467bd", ls="-.", lw=1.1, alpha=0.7, label="SecureDSCV2 Target Gap (3.35)")
    ax2r.set_ylabel("Secrecy Gap (L_Eve - L_Bob)", color="#9467bd")
    ax2r.set_ylim(0.5, 4.9)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, fontsize=6.5, loc="upper center", ncol=2, framealpha=0.95)

    save_fig(fig, "fig_btp_v2_training")


def plot_key_stress():
    kg = load_json(os.path.join(RESULTS_DIR, "csi_keygen_v2_refined_results.json"))
    val = load_json(os.path.join(RESULTS_DIR, "validation_results_verified.json"))
    sup = load_json(os.path.join(STEP2_DIR, "paper_v2_supplement.json"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.15))
    plt.subplots_adjust(wspace=0.22)

    snrs = [0, 3, 6, 9, 12, 15]
    skeys = [str(s) for s in snrs]
    kar = kg["kar_sweep_2000_trials"]
    mb_kar = val["kar_snr_sweep_2000_trials"]["Model_B"]

    ax = axes[0]
    ax.plot(snrs, [mb_kar[k]["exact_64bit_kar_pct"] for k in skeys], ":s", color="#2ca02c", lw=1.7, ms=4.5, label="Model B CSI Exact Key (0.2% @12dB)")
    ax.plot(snrs, [mb_kar[k]["bit_agreement_pct"] for k in skeys], ":o", color="#7fbf7f", lw=1.4, ms=4, label="Model B CSI Bit-KAR (81.0% @12dB)")
    ax.plot(snrs, [kar["V2_Odd_ZeroComm_64"][k]["bit_pct"] for k in skeys], "-.", color="#9467bd", lw=1.8, label="SecureDSCV2 Zero-Comm Bit-KAR (89.0%)")
    ax.plot(snrs, [kar["V2_1Probe_BCH_Chase"][k]["exact_pct"] for k in skeys], "-^", color="#ff7f0e", lw=2.0, ms=5, label="SecureDSCV2 1P-BCH+Chase Exact (99.5%)")
    ax.plot(snrs, [kar["V2_2Probe_BCH_Chase"][k]["exact_pct"] for k in skeys], "-D", color="#1f77b4", lw=2.2, ms=5, label="SecureDSCV2 2P-BCH+Chase Exact (100%)")
    ax.set_title("(a) 64-bit Physical-Layer Key Agreement vs. SNR", fontsize=10.5)
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("Agreement Rate (%, 2,000 Trials)")
    ax.set_xticks(snrs)
    ax.set_ylim(-3, 134)
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(fontsize=6.7, loc="upper center", ncol=2, framealpha=0.95)

    ax2 = axes[1]
    speeds = ["0", "3", "15", "30", "60"]
    x = np.arange(len(speeds))
    dop_v2 = kg["jakes_doppler_12db"]
    dop_mb = sup["model_b_keygen_validation"]["jakes_doppler_12db"]

    ax2.plot(x, [dop_mb[s]["exact_pct"] for s in speeds], ":s", color="#2ca02c", lw=1.7, ms=4.5, label="Model B Raw CSI Exact Key (%)")
    ax2.plot(x, [dop_mb[s]["bit_pct"] for s in speeds], ":o", color="#7fbf7f", lw=1.4, ms=4, label="Model B Raw CSI Bit-KAR (%)")
    ax2.plot(x, [dop_v2[s]["V2_Odd64_bit_pct"] for s in speeds], "-.", color="#9467bd", lw=1.8, label="SecureDSCV2 Zero-Comm Bit-KAR (%)")
    ax2.plot(x, [dop_v2[s]["1P_BCH_exact_pct"] for s in speeds], "-^", color="#ff7f0e", lw=2.0, ms=5, label="SecureDSCV2 1P-BCH Exact Key (%)")
    ax2.plot(x, [dop_v2[s]["2P_BCH_exact_pct"] for s in speeds], "-D", color="#1f77b4", lw=2.2, ms=5, label="SecureDSCV2 2P-BCH Exact Key (%)")
    ax2.set_title("(b) Jakes Doppler Mobility Stress Test @ 12 dB", fontsize=10.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s} km/h" for s in speeds])
    ax2.set_xlabel("Terminal Speed (f_c = 2.4 GHz)")
    ax2.set_ylabel("Agreement Rate (%, 2,000 Trials)")
    ax2.set_ylim(-3, 108)
    ax2.grid(True, ls=":", alpha=0.6)
    ax2.legend(fontsize=6.9, loc="lower left", framealpha=0.94)

    save_fig(fig, "fig_btp_v2_key_stress")


def main():
    plot_architecture_diagram()
    plot_bleu_ablation()
    plot_training_dynamics()
    plot_key_stress()


if __name__ == "__main__":
    main()
