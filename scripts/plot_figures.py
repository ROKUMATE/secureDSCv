"""
Generate Verified Figures from Real Logs and Evaluation Outputs (Path 1)
=======================================================================
Reads ONLY verified JSON files from the repository and results/ directory:
  - results/eval_results_A_verified.json
  - results/eval_results_B_verified.json
  - results/eval_results_D_verified.json
  - results/ablation_12db_verified.json
  - training_history.json, training_history_A.json,
    training_history_B.json, training_history_C.json
  - stress_tests_results.json

Outputs PDF and PNG figures into figures/.

Run from repo root after eval_snr_sweep.py:
    python scripts/plot_figures.py
"""

import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
FIGURES_DIR = os.path.join(ROOT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, stem):
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, f"{stem}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_bleu_vs_snr():
    eval_a = load_json(os.path.join(RESULTS_DIR, "eval_results_A_verified.json"))
    eval_b = load_json(os.path.join(RESULTS_DIR, "eval_results_B_verified.json"))
    eval_d = load_json(os.path.join(RESULTS_DIR, "eval_results_D_verified.json"))
    snr = eval_d["snr"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True, sharey=True)
    styles = [
        ("Model A (Pre-shared, Fixed λ=6)", eval_a, "#1f77b4", "-o", "--o"),
        ("Model B (CSI Keys, Fixed λ=6)", eval_b, "#2ca02c", "-s", "--s"),
        ("Model D (CSI Keys, Adaptive λ)", eval_d, "#d62728", "-^", "--^"),
    ]

    for ax, ngram, title in [
        (axes[0], "1", "BLEU-1 (Unigram Precision × BP)"),
        (axes[1], "4", "BLEU-4 (4-gram Precision × BP)"),
    ]:
        for label, data, color, fmt_b, fmt_e in styles:
            ax.plot(snr, data["bob"][ngram], fmt_b, color=color, linewidth=2, markersize=5, label=f"{label} — Bob")
            ax.plot(snr, data["eve"][ngram], fmt_e, color=color, linewidth=1.4, markersize=4, alpha=0.75, label=f"{label} — Eve")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("SNR (dB)")
        ax.set_xticks(snr)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, linestyle=":", alpha=0.6)

    axes[0].set_ylabel("BLEU Score (Autoregressive, 200 test sentences)")
    axes[1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    fig.suptitle("Verified Semantic Decoding Performance Across SNRs (Saved Checkpoints)", fontsize=12, y=1.02)
    save_fig(fig, "fig2_bleu_vs_snr")


def plot_fig3_training_curves():
    h_d = load_json(os.path.join(ROOT_DIR, "training_history.json"))
    h_a = load_json(os.path.join(ROOT_DIR, "training_history_A.json"))
    h_b = load_json(os.path.join(ROOT_DIR, "training_history_B.json"))
    h_c = load_json(os.path.join(ROOT_DIR, "training_history_C.json"))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    ep_d = range(1, len(h_d["loss_bob"]) + 1)
    ep_b = range(1, len(h_b["loss_bob"]) + 1)
    ep_a = range(1, len(h_a["loss_bob"]) + 1)
    ep_c = range(1, len(h_c["loss_bob"]) + 1)

    ax = axes[0]
    ax.plot(ep_a, h_a["loss_bob"], color="#1f77b4", linestyle="-", linewidth=1.7, label="Model A Bob (Fixed λ=6)")
    ax.plot(ep_a, h_a["loss_eve"], color="#1f77b4", linestyle="--", linewidth=1.3, alpha=0.7, label="Model A Eve")
    ax.plot(ep_b, h_b["loss_bob"], color="#2ca02c", linestyle="-", linewidth=1.7, label="Model B Bob (Fixed λ=6)")
    ax.plot(ep_b, h_b["loss_eve"], color="#2ca02c", linestyle="--", linewidth=1.3, alpha=0.7, label="Model B Eve")
    ax.plot(ep_d, h_d["loss_bob"], color="#d62728", linestyle="-", linewidth=2.0, label="Model D Bob (Adaptive λ)")
    ax.plot(ep_d, h_d["loss_eve"], color="#d62728", linestyle="--", linewidth=1.5, alpha=0.85, label="Model D Eve")
    ax.set_title("Training Cross-Entropy Loss (All Saved Epochs)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (nats)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=7.8, loc="upper right")

    ax2 = axes[1]
    ax2.plot(ep_d, h_d["lambda"], color="#d62728", linewidth=2.0, label="Model D λ(t) (CSI keys, G_target=1.5)")
    ax2.plot(ep_c, h_c["lambda"], color="#9467bd", linewidth=1.8, label="Model C λ(t) (Random keys, G_target=1.5)")
    ax2.axhline(6.0, color="#2ca02c", linestyle="--", linewidth=1.5, label="Models A & B Fixed λ = 6.0")
    ax2.set_title("Adversarial Target λ(t) Trajectory")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("λ(t)")
    ax2.set_ylim(0.5, 8.5)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Verified Training Dynamics from Saved Histories (training_history*.json)", fontsize=12, y=1.02)
    save_fig(fig, "fig3_training_curves")


def plot_fig4_stress_tests():
    st = load_json(os.path.join(ROOT_DIR, "stress_tests_results.json"))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    plt.subplots_adjust(wspace=0.25)

    # Left: Doppler / temporal decorrelation (Gauss-Markov rho_t -> bit agreement)
    dop = st["doppler"]
    rho_t_keys = sorted(dop.keys(), key=lambda x: float(x), reverse=True)
    rho_t_vals = [float(k) for k in rho_t_keys]
    kar_vals = [dop[k] for k in rho_t_keys]

    ax0 = axes[0]
    ax0.plot(range(len(rho_t_vals)), kar_vals, "-o", color="#2ca02c", linewidth=2, markersize=6)
    for i, val in enumerate(kar_vals):
        ax0.annotate(f"{val:.2f}%", (i, val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax0.set_xticks(range(len(rho_t_vals)))
    ax0.set_xticklabels([f"{v:.2f}" for v in rho_t_vals])
    ax0.set_ylim(55, 90)
    ax0.set_xlabel("Temporal Correlation ρ_t (Gauss–Markov)")
    ax0.set_ylabel("Per-Bit Key Agreement Rate (%)")
    ax0.set_title("Mobility Stress Test (12 dB, Bit-Level)", fontsize=10.5)
    ax0.grid(True, linestyle=":", alpha=0.6)

    # Right: Spatially correlated Eve
    eve = st["eve"]
    rho_s_keys = sorted(eve.keys(), key=lambda x: float(x))
    rho_s_vals = [float(k) for k in rho_s_keys]
    e1 = [eve[k]["1g"] for k in rho_s_keys]
    e4 = [eve[k]["4g"] for k in rho_s_keys]

    ax1 = axes[1]
    ax1.plot(rho_s_vals, e1, "-s", color="#d62728", linewidth=2, markersize=5, label="Eve BLEU-1 (%)")
    ax1.plot(rho_s_vals, e4, "-^", color="#ff7f0e", linewidth=2, markersize=5, label="Eve BLEU-4 (%)")
    ax1.set_ylim(0, 70)
    ax1.set_xlabel("Spatial Correlation ρ_s (Eve vs. Bob)")
    ax1.set_ylabel("Eve BLEU Score (%)")
    ax1.set_title("Correlated Eavesdropper (12 dB, Co-trained Eve)", fontsize=10.5)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    fig.suptitle("Verified Stress Tests (stress_tests_results.json)", fontsize=12, y=1.02)
    save_fig(fig, "fig4_stress_tests")


def plot_fig5_ablation():
    ab = load_json(os.path.join(RESULTS_DIR, "ablation_12db_verified.json"))
    models = ["Model_A", "Model_B", "Model_C", "Model_D"]
    labels = [
        "Model A\n(Random, Fixed λ)",
        "Model B\n(CSI, Fixed λ)",
        "Model C\n(Random, Adapt. λ)",
        "Model D\n(CSI, Adapt. λ)",
    ]
    x = np.arange(len(models))
    w = 0.19

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    b1 = [ab[m]["Bob_1g"] for m in models]
    b4 = [ab[m]["Bob_4g"] for m in models]
    e1 = [ab[m]["Eve_1g"] for m in models]
    e4 = [ab[m]["Eve_4g"] for m in models]

    bars1 = ax.bar(x - 1.5 * w, b1, w, label="Bob BLEU-1", color="#1f77b4")
    bars2 = ax.bar(x - 0.5 * w, b4, w, label="Bob BLEU-4", color="#2ca02c")
    bars3 = ax.bar(x + 0.5 * w, e1, w, label="Eve BLEU-1", color="#ff7f0e")
    bars4 = ax.bar(x + 1.5 * w, e4, w, label="Eve BLEU-4", color="#d62728")

    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("BLEU Score (Autoregressive, 200 sentences)")
    ax.set_title("12 dB Ablation Comparison Across Saved Checkpoints")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(ncol=4, loc="upper center", fontsize=8.5)
    save_fig(fig, "fig5_ablation_12db")


def main():
    plot_fig2_bleu_vs_snr()
    plot_fig3_training_curves()
    plot_fig4_stress_tests()
    plot_fig5_ablation()
    print(f"[Figures] Saved PDF and PNG figures into {FIGURES_DIR}")


if __name__ == "__main__":
    main()
