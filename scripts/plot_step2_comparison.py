"""
Generate Step 1 + Step 2 Publication Comparison Figures
=======================================================
Reads verified JSON logs/evaluations from disk and produces:
  1. figures/fig_step2_training_dynamics.{png,pdf}
  2. figures/fig_step2_bleu_comparison.{png,pdf}
  3. figures/fig_step1_refined_keygen.{png,pdf}

Run from repo root:
    python scripts/plot_step2_comparison.py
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


def plot_step2_training_dynamics():
    h_a = load_json(os.path.join(ROOT_DIR, "training_history_A.json"))
    h_b = load_json(os.path.join(ROOT_DIR, "training_history_B.json"))
    h_d = load_json(os.path.join(ROOT_DIR, "training_history.json"))
    h_v2 = load_json(os.path.join(STEP2_DIR, "training_history_v2.json"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))
    plt.subplots_adjust(wspace=0.28)

    ep_a = np.arange(1, len(h_a["loss_bob"]) + 1)
    ep_b = np.arange(1, len(h_b["loss_bob"]) + 1)
    ep_d = np.arange(1, len(h_d["loss_bob"]) + 1)
    ep_v2 = np.arange(1, len(h_v2["loss_bob"]) + 1)

    # Panel (a): Cross-entropy training losses
    ax = axes[0]
    ax.plot(ep_a, h_a["loss_bob"], color="#7f7f7f", linestyle="-", linewidth=1.4, label="Model A Bob (Pre-shared)")
    ax.plot(ep_a, h_a["loss_eve"], color="#7f7f7f", linestyle=":", linewidth=1.3, alpha=0.85, label="Model A Eve")
    ax.plot(ep_b, h_b["loss_bob"], color="#2ca02c", linestyle="-", linewidth=1.6, label="Model B Bob (CSI, Fixed λ=6)")
    ax.plot(ep_b, h_b["loss_eve"], color="#2ca02c", linestyle="--", linewidth=1.3, alpha=0.75, label="Model B Eve")
    ax.plot(ep_d, h_d["loss_bob"], color="#d62728", linestyle="-", linewidth=1.8, label="Model D Bob (Old Adapt. λ)")
    ax.plot(ep_d, h_d["loss_eve"], color="#d62728", linestyle="--", linewidth=1.5, alpha=0.85, label="Model D Eve (Collapses)")
    ax.plot(ep_v2, h_v2["loss_bob"], color="#1f77b4", linestyle="-", linewidth=2.2, label="SecureDSCV2 Bob (Step 2)")
    ax.plot(ep_v2, h_v2["loss_eve"], color="#1f77b4", linestyle="--", linewidth=1.9, label="SecureDSCV2 Eve (Protected)")
    ax.axhline(h_v2["config"]["eve_floor"], color="#444444", linestyle="-.", linewidth=1.0, alpha=0.7, label="Eve Floor (3.60)")
    ax.set_title("(a) Training Loss Trajectories", fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (nats)")
    ax.set_ylim(0, 7.8)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=7.3, loc="upper right", ncol=1)

    # Panel (b): Scheduler comparison (lambda and Gap)
    ax2 = axes[1]
    ax2.plot(ep_d, h_d["lambda"], color="#d62728", linestyle="--", linewidth=1.8, label="Model D λ(t) (decays to 2.40)")
    ax2.plot(ep_v2, h_v2["lambda"], color="#1f77b4", linestyle="-", linewidth=2.1, label="SecureDSCV2 λ(t) (capped @ 3.0)")
    ax2.set_title("(b) Decoupled Adaptive Scheduler", fontsize=11)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Adversarial Weight λ(t)", color="#1f77b4")
    ax2.set_ylim(0.5, 4.2)
    ax2.grid(True, linestyle=":", alpha=0.6)

    ax2_r = ax2.twinx()
    gap_d = np.array(h_d["loss_eve"]) - np.array(h_d["loss_bob"])
    ax2_r.plot(ep_d, gap_d, color="#ff7f0e", linestyle=":", linewidth=1.7, label="Model D Gap (L_Eve - L_Bob)")
    ax2_r.plot(ep_v2, h_v2["gap"], color="#9467bd", linestyle="-", linewidth=2.0, label="SecureDSCV2 Gap (3.2746)")
    ax2_r.axhline(h_v2["config"]["target_gap"], color="#9467bd", linestyle="-.", linewidth=1.1, alpha=0.7, label="Target Gap (3.35)")
    ax2_r.set_ylabel("Secrecy Loss Gap (L_Eve - L_Bob)", color="#9467bd")
    ax2_r.set_ylim(0.8, 3.8)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="lower right")

    # Panel (c): Step 2 validation BLEU curve + Model B/D 12dB references
    ax3 = axes[2]
    val_ep = np.array(h_v2["val_epochs"])
    val_m = h_v2["val_metrics"]
    vb1 = [m["val_bob_1g"] for m in val_m]
    vbc4 = [m["val_bob_c4"] for m in val_m]
    ve1 = [m["val_eve_1g"] for m in val_m]
    vec4 = [m["val_eve_c4"] for m in val_m]

    ab = load_json(os.path.join(RESULTS_DIR, "ablation_12db_verified.json"))

    ax3.plot(val_ep, vb1, "-o", color="#1f77b4", linewidth=2.0, markersize=4, label="V2 Val Bob BLEU-1 (64 sents)")
    ax3.plot(val_ep, vbc4, "-s", color="#2ca02c", linewidth=2.0, markersize=4, label="V2 Val Bob Cumul BLEU-4")
    ax3.plot(val_ep, ve1, "--^", color="#ff7f0e", linewidth=1.6, markersize=4, label="V2 Val Eve BLEU-1")
    ax3.plot(val_ep, vec4, "--v", color="#d62728", linewidth=1.6, markersize=4, label="V2 Val Eve Cumul BLEU-4")
    ax3.axhline(ab["Model_B"]["Bob_Cumul4g"], color="#2ca02c", linestyle=":", linewidth=1.5,
                label=f"Model B 12dB Bob C4 ({ab['Model_B']['Bob_Cumul4g']:.4f})")
    ax3.axhline(ab["Model_D"]["Bob_Cumul4g"], color="#d62728", linestyle=":", linewidth=1.5,
                label=f"Model D 12dB Bob C4 ({ab['Model_D']['Bob_Cumul4g']:.4f})")
    ax3.set_title("(c) Step 2 Validation Progress @ 12 dB", fontsize=11)
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("BLEU Score (AR Greedy Decode)")
    ax3.set_ylim(-0.04, 1.06)
    ax3.set_xlim(0, 105)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(fontsize=7.3, loc="center right")

    fig.suptitle(
        "SecureDSCV2 Training Dynamics vs Baselines (100 Epochs, Kaggle Tesla T4 GPU)",
        fontsize=12.5,
        y=1.02,
    )
    save_fig(fig, "fig_step2_training_dynamics")


def plot_step2_bleu_comparison():
    eval_a = load_json(os.path.join(RESULTS_DIR, "eval_results_A_verified.json"))
    eval_b = load_json(os.path.join(RESULTS_DIR, "eval_results_B_verified.json"))
    eval_d = load_json(os.path.join(RESULTS_DIR, "eval_results_D_verified.json"))
    eval_v2 = load_json(os.path.join(STEP2_DIR, "eval_securedsc_v2_results.json"))
    ab = load_json(os.path.join(RESULTS_DIR, "ablation_12db_verified.json"))

    snr = eval_d["snr"]
    snr_keys = [str(s) for s in snr]

    v2_z_bob_1g = [eval_v2["snr_sweeps"]["zero_comm"][k]["bob_1g"] for k in snr_keys]
    v2_z_bob_c4 = [eval_v2["snr_sweeps"]["zero_comm"][k]["bob_c4"] for k in snr_keys]
    v2_z_eve_1g = [eval_v2["snr_sweeps"]["zero_comm"][k]["eve_1g"] for k in snr_keys]
    v2_z_eve_c4 = [eval_v2["snr_sweeps"]["zero_comm"][k]["eve_c4"] for k in snr_keys]
    v2_b2_bob_c4 = [eval_v2["snr_sweeps"]["bch_2probe"][k]["bob_c4"] for k in snr_keys]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.8))
    plt.subplots_adjust(wspace=0.26)

    # Panel (a): BLEU-1 across SNRs
    ax = axes[0]
    ax.plot(snr, eval_a["bob"]["1"], "-o", color="#7f7f7f", linewidth=1.6, markersize=4.5, label="Model A Bob (Pre-shared)")
    ax.plot(snr, eval_b["bob"]["1"], "-s", color="#2ca02c", linewidth=1.8, markersize=4.5, label="Model B Bob (CSI, Fixed λ)")
    ax.plot(snr, eval_d["bob"]["1"], "-^", color="#d62728", linewidth=1.8, markersize=4.5, label="Model D Bob (CSI, Old λ)")
    ax.plot(snr, v2_z_bob_1g, "-D", color="#1f77b4", linewidth=2.3, markersize=5.5, label="SecureDSCV2 Bob (Zero-Comm)")

    ax.plot(snr, eval_d["eve"]["1"], "--^", color="#d62728", linewidth=1.4, markersize=4, alpha=0.8, label="Model D Eve (Leaks)")
    ax.plot(snr, eval_b["eve"]["1"], "--s", color="#2ca02c", linewidth=1.3, markersize=4, alpha=0.75, label="Model B Eve")
    ax.plot(snr, v2_z_eve_1g, "--D", color="#1f77b4", linewidth=1.5, markersize=4, alpha=0.85, label="SecureDSCV2 Eve")
    ax.set_title("(a) BLEU-1 vs SNR (200 Test Sentences)", fontsize=11)
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("BLEU-1 Score")
    ax.set_xticks(snr)
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel (b): Cumulative BLEU-4 across SNRs
    ax2 = axes[1]
    ax2.plot(snr, eval_a["cumulative_bleu4"]["bob"], "-o", color="#7f7f7f", linewidth=1.6, markersize=4.5, label="Model A Bob C4")
    ax2.plot(snr, eval_b["cumulative_bleu4"]["bob"], "-s", color="#2ca02c", linewidth=1.8, markersize=4.5, label="Model B Bob C4")
    ax2.plot(snr, eval_d["cumulative_bleu4"]["bob"], "-^", color="#d62728", linewidth=1.8, markersize=4.5, label="Model D Bob C4")
    ax2.plot(snr, v2_z_bob_c4, "-D", color="#1f77b4", linewidth=2.3, markersize=5.5, label="SecureDSCV2 Bob C4 (Zero-Comm)")
    ax2.plot(snr, v2_b2_bob_c4, ":*", color="#0055aa", linewidth=1.7, markersize=6, label="SecureDSCV2 Bob C4 (2P-BCH)")

    ax2.plot(snr, eval_d["cumulative_bleu4"]["eve"], "--^", color="#d62728", linewidth=1.5, markersize=4, alpha=0.85, label="Model D Eve C4 (0.2127 @12dB)")
    ax2.plot(snr, v2_z_eve_c4, "--D", color="#1f77b4", linewidth=1.5, markersize=4, alpha=0.85, label="SecureDSCV2 Eve C4 (0.0030 @12dB)")
    ax2.set_title("(b) Cumulative BLEU-4 vs SNR (200 Sentences)", fontsize=11)
    ax2.set_xlabel("Channel SNR (dB)")
    ax2.set_ylabel("Cumulative BLEU-4 Score")
    ax2.set_xticks(snr)
    ax2.set_ylim(-0.03, 1.08)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=6.9, loc="upper left", framealpha=0.92)

    # Panel (c): 12 dB Security Audit (TrueKey Bob, Co-Trained Eve [n=200], White-Box WrongKey BobDec [n=50, task-705])
    ax3 = axes[2]
    models = ["Model A\n(Pre-shared)", "Model B\n(CSI Fixed)", "Model D\n(Old Adapt.)", "SecureDSCV2\n(Step 2)"]
    true_bob_c4 = [
        ab["Model_A"]["Bob_Cumul4g"],
        ab["Model_B"]["Bob_Cumul4g"],
        ab["Model_D"]["Bob_Cumul4g"],
        eval_v2["snr_sweeps"]["zero_comm"]["12"]["bob_c4"],
    ]
    cotrained_eve_c4 = [
        ab["Model_A"]["Eve_Cumul4g"],
        ab["Model_B"]["Eve_Cumul4g"],
        ab["Model_D"]["Eve_Cumul4g"],
        eval_v2["snr_sweeps"]["zero_comm"]["12"]["eve_c4"],
    ]
    # Observed verbatim from task-705 white-box wrong-key audit (50 sentences @ 12 dB)
    wrong_key_bob_dec_c4 = [0.0873, 0.8467, 0.7381, 0.9465]

    x = np.arange(len(models))
    w = 0.26
    b1 = ax3.bar(x - w, true_bob_c4, w, color="#1f77b4", label="TrueKey Bob C4 (n=200)")
    b2 = ax3.bar(x, cotrained_eve_c4, w, color="#2ca02c", label="Co-Trained Eve C4 (n=200)")
    b3 = ax3.bar(x + w, wrong_key_bob_dec_c4, w, color="#d62728", alpha=0.88, hatch="//", edgecolor="#7f0000",
                 label="WrongKey BobDec C4 (n=50)")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax3.annotate(
                f"{h:.3f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.8,
            )

    ax3.set_title("(c) 12 dB Security & Key-Dependence Audit", fontsize=11)
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, fontsize=8.5)
    ax3.set_ylabel("Cumulative BLEU-4 Score")
    ax3.set_ylim(0, 1.46)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax3.legend(fontsize=7.0, loc="upper left", framealpha=0.95)
    ax3.annotate(
        "Key-bypass gap:\nCSI models ignore wrong\nkey in Bob's Decryptor",
        xy=(3 + w, 0.96),
        xytext=(1.85, 1.08),
        arrowprops=dict(arrowstyle="->", color="#7f0000", lw=1.2),
        fontsize=7.0,
        color="#7f0000",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff2f2", ec="#d62728", lw=0.9),
    )

    fig.suptitle(
        "SecureDSCV2 vs Models A, B, D: Semantic Quality, Co-Trained Privacy, and White-Box Key Audit",
        fontsize=12.5,
        y=1.02,
    )
    save_fig(fig, "fig_step2_bleu_comparison")


def plot_step1_refined_keygen():
    kg = load_json(os.path.join(RESULTS_DIR, "csi_keygen_v2_refined_results.json"))
    eval_v2 = load_json(os.path.join(STEP2_DIR, "eval_securedsc_v2_results.json"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    plt.subplots_adjust(wspace=0.26)

    snrs = [0, 3, 6, 9, 12, 15]
    skeys = [str(s) for s in snrs]
    kar = kg["kar_sweep_2000_trials"]

    # Panel (a): Exact & Bit KAR vs SNR
    ax = axes[0]
    ax.plot(snrs, [kar["Baseline"][k]["exact_pct"] for k in skeys], ":o", color="#7f7f7f", linewidth=1.6, label="Baseline Exact Key (%)")
    ax.plot(snrs, [kar["V2_1Probe_Hamming_Ref"][k]["exact_pct"] for k in skeys], "--s", color="#ff7f0e", linewidth=1.7, label="V2 1P-Hamming Exact (%)")
    ax.plot(snrs, [kar["V2_1Probe_BCH_Chase"][k]["exact_pct"] for k in skeys], "-^", color="#2ca02c", linewidth=2.0, label="V2 1P-BCH+Chase Exact (%)")
    ax.plot(snrs, [kar["V2_2Probe_BCH_Chase"][k]["exact_pct"] for k in skeys], "-D", color="#1f77b4", linewidth=2.2, label="V2 2P-BCH+Chase Exact (%)")
    ax.plot(snrs, [kar["Baseline"][k]["bit_pct"] for k in skeys], ":", color="#aaaaaa", linewidth=1.2, label="Baseline Bit-KAR (%)")
    ax.plot(snrs, [kar["V2_Odd_ZeroComm_64"][k]["bit_pct"] for k in skeys], "-.", color="#9467bd", linewidth=1.7, label="V2 Zero-Comm Bit-KAR (%)")
    ax.set_title("(a) Key Agreement Rate vs SNR (2,000 trials)", fontsize=10.8)
    ax.set_xlabel("Channel SNR (dB)")
    ax.set_ylabel("Agreement Rate (%)")
    ax.set_xticks(snrs)
    ax.set_ylim(-3, 134)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=6.8, loc="upper center", ncol=2, framealpha=0.94)

    # Panel (b): Jakes Doppler Mobility @ 12 dB
    ax2 = axes[1]
    dop = kg["jakes_doppler_12db"]
    speeds = [0, 3, 15, 30, 60]
    sp_keys = [str(s) for s in speeds]
    x = np.arange(len(speeds))
    ax2.plot(x, [dop[k]["2P_BCH_exact_pct"] for k in sp_keys], "-D", color="#1f77b4", linewidth=2.2, label="2P-BCH Exact Key (%)")
    ax2.plot(x, [dop[k]["1P_BCH_exact_pct"] for k in sp_keys], "-^", color="#2ca02c", linewidth=2.0, label="1P-BCH Exact Key (%)")
    ax2.plot(x, [dop[k]["V2_Odd64_bit_pct"] for k in sp_keys], "-.", color="#9467bd", linewidth=1.7, label="V2 Zero-Comm Bit-KAR (%)")
    ax2.plot(x, [dop[k]["Base_bit_pct"] for k in sp_keys], ":o", color="#7f7f7f", linewidth=1.6, label="Baseline Bit-KAR (%)")
    ax2.set_title("(b) Jakes Mobility Stress Test @ 12 dB", fontsize=10.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s} km/h" for s in speeds])
    ax2.set_xlabel("User Velocity (f_c = 2.4 GHz)")
    ax2.set_ylabel("Agreement Rate (%)")
    ax2.set_ylim(-3, 106)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=7.5, loc="lower left")

    # Panel (c): Correlated Eve @ 12 dB (CSI Key Leakage vs Semantic Leakage)
    ax3 = axes[2]
    ce = kg["correlated_eve_12db"]
    c_eval = eval_v2["correlated_eve_12db"]
    rhos = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99]
    rkeys = ["0.0", "0.25", "0.5", "0.75", "0.9", "0.99"]
    rx = np.arange(len(rhos))

    ax3.plot(rx, [ce[k]["1P_BCH_Toep_eve_exact_pct"] for k in rkeys], "-^", color="#d62728", linewidth=2.0,
             label="Eve Exact 64-bit Key Leakage (%) [1P-BCH]")
    ax3.plot(rx, [ce[k]["V2_Odd64_eve_bit_pct"] for k in rkeys], "--s", color="#ff7f0e", linewidth=1.6,
             label="Eve Bit-KAR (%) [V2 Zero-Comm]")
    ax3_r = ax3.twinx()
    ax3_r.plot(rx, [c_eval[k]["bch_1p_eve_c4"] for k in rkeys], "-o", color="#1f77b4", linewidth=2.0,
               label="SecureDSCV2 Co-Trained Eve C4 [1P-BCH]")
    ax3_r.set_ylabel("Co-Trained Eve Cumul BLEU-4", color="#1f77b4")
    ax3_r.set_ylim(-0.02, 0.25)

    ax3.set_title("(c) Spatially Correlated Eve @ 12 dB", fontsize=10.8)
    ax3.set_xticks(rx)
    ax3.set_xticklabels(rkeys)
    ax3.set_xlabel("Spatial Correlation ρ_s (Eve vs Bob)")
    ax3.set_ylabel("Eve Key Agreement / Leakage (%)")
    ax3.set_ylim(-3, 106)
    ax3.grid(True, linestyle=":", alpha=0.6)

    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, fontsize=7.2, loc="upper left")

    fig.suptitle(
        "Step 1 CSI Key Generation & BCH/Chase-2/Toeplitz Reconciliation Analysis",
        fontsize=12.5,
        y=1.02,
    )
    save_fig(fig, "fig_step1_refined_keygen")


def main():
    plot_step2_training_dynamics()
    plot_step2_bleu_comparison()
    plot_step1_refined_keygen()

    # Print quick numerical verification summary for audit
    eval_v2 = load_json(os.path.join(STEP2_DIR, "eval_securedsc_v2_results.json"))
    h_v2 = load_json(os.path.join(STEP2_DIR, "training_history_v2.json"))
    print(
        f"[Verify V2] Final Ep100 loss_bob={h_v2['loss_bob'][-1]:.4f}, "
        f"loss_eve={h_v2['loss_eve'][-1]:.4f}, gap={h_v2['gap'][-1]:.4f}, "
        f"lambda={h_v2['lambda'][-1]:.4f}"
    )
    print(
        f"[Verify V2 12dB] zero_comm Bob_1g={eval_v2['snr_sweeps']['zero_comm']['12']['bob_1g']:.4f}, "
        f"Bob_C4={eval_v2['snr_sweeps']['zero_comm']['12']['bob_c4']:.4f}, "
        f"Eve_C4={eval_v2['snr_sweeps']['zero_comm']['12']['eve_c4']:.4f}"
    )


if __name__ == "__main__":
    main()
