import argparse
import csv
import json
import os
import numpy as np
from scipy.stats import mannwhitneyu
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def cliffs_delta(x, y):
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / float(len(x) * len(y))


def plot_learning_curves(raw_data, figures_dir):
    envs = list(raw_data["runs"].keys())
    specs = raw_data["env_specs"]
    colors = {"SCDT": "#0ea5e9", "StreamQ+ObGD": "#f97316", "ContinualBackprop": "#8b5cf6"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for idx, env_key in enumerate(envs):
        ax = axes[idx]
        bin_size = specs[env_key]["bin_size"]
        shift_step = specs[env_key]["shift_step"]

        for agent_name, runs in raw_data["runs"][env_key].items():
            curves = np.array([r["curve"] for r in runs], dtype=np.float64)
            if "xor" in env_key:
                curves = curves * 100.0
            mean_c = np.nanmean(curves, axis=0)
            std_c = np.nanstd(curves, axis=0)
            xs = (np.arange(len(mean_c)) + 1) * bin_size

            ax.plot(xs, mean_c, label=agent_name, color=colors.get(agent_name), linewidth=2.0)
            ax.fill_between(xs, mean_c - std_c, mean_c + std_c, color=colors.get(agent_name), alpha=0.15)

        ax.axvline(shift_step, color="#ef4444", linestyle="--", linewidth=1.2, label="Shift / Inversion")
        ax.set_title(env_key.replace("_", " ").title())
        ax.set_xlabel("Environment Steps")
        ax.set_ylabel("Accuracy (%)" if "xor" in env_key else "Episode Return")
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(figures_dir, "learning_curves.png")
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_compute_tradeoff(raw_data, figures_dir):
    env_key = "cartpole_inverted"
    if env_key not in raw_data["runs"]:
        return

    agents = list(raw_data["runs"][env_key].keys())
    flops = [raw_data["runs"][env_key][a][0]["flops_per_step"] / 1000.0 for a in agents]
    latencies = [
        float(np.mean([r["latency_us_per_step"] for r in raw_data["runs"][env_key][a]]))
        for a in agents
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    palette = ["#0ea5e9", "#f97316", "#8b5cf6"]

    ax1.bar(agents, flops, color=palette)
    ax1.set_title("Theoretical Compute (CartPole-v1)")
    ax1.set_ylabel("kFLOPs / step")
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(agents, latencies, color=palette)
    ax2.set_title("Measured Wall-Clock CPU Latency (CartPole-v1)")
    ax2.set_ylabel("Microseconds / step")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_path = os.path.join(figures_dir, "flops_vs_latency.png")
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def plot_ablations(ablation_data, figures_dir):
    envs = list(ablation_data["runs"].keys())
    fig, axes = plt.subplots(1, len(envs), figsize=(11, 4.2))
    if len(envs) == 1:
        axes = [axes]

    for ax, env_key in zip(axes, envs):
        variants = list(ablation_data["runs"][env_key].keys())
        means = [float(np.mean(ablation_data["runs"][env_key][v])) for v in variants]
        stds = [float(np.std(ablation_data["runs"][env_key][v], ddof=1)) if len(ablation_data["runs"][env_key][v]) > 1 else 0.0 for v in variants]
        ax.bar(variants, means, yerr=stds, capsize=4, color=["#0ea5e9", "#64748b", "#94a3b8", "#f59e0b"])
        ax.set_title(f"Ablations: {env_key.replace('_', ' ').title()}")
        ax.set_ylabel("Post-Shift Accuracy (%)" if "xor" in env_key else "Post-Inversion Return")
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out_path = os.path.join(figures_dir, "ablations.png")
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis and figure generation.")
    parser.add_argument("--input", type=str, default="results/tables/", help="Input tables dir")
    parser.add_argument("--figures", type=str, default="results/figures/", help="Output figures dir")
    args = parser.parse_args()

    os.makedirs(args.figures, exist_ok=True)
    bench_path = os.path.join(args.input, "benchmarks_raw.json")
    ablat_path = os.path.join(args.input, "ablations_raw.json")

    if not os.path.exists(bench_path):
        print(f"File not found: {bench_path}. Run experiments/run_benchmarks.py first.")
        return

    with open(bench_path, "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    plot_learning_curves(bench_data, args.figures)
    plot_compute_tradeoff(bench_data, args.figures)

    stats_rows = []
    md_lines = [
        "| Benchmark | SCDT (Zero Backprop) | StreamQ(λ)+ObGD | Continual Backprop | p-value (vs StreamQ) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for env_key, agent_dict in bench_data["runs"].items():
        scdt_scores = [r["metric"] for r in agent_dict["SCDT"]]
        sq_scores = [r["metric"] for r in agent_dict["StreamQ+ObGD"]]
        cb_scores = [r["metric"] for r in agent_dict["ContinualBackprop"]]

        u_sq, p_sq = mannwhitneyu(scdt_scores, sq_scores, alternative="two-sided")
        d_sq = cliffs_delta(scdt_scores, sq_scores)
        u_cb, p_cb = mannwhitneyu(scdt_scores, cb_scores, alternative="two-sided")
        d_cb = cliffs_delta(scdt_scores, cb_scores)

        stats_rows.append(
            {
                "environment": env_key,
                "scdt_mean": round(float(np.mean(scdt_scores)), 2),
                "scdt_std": round(float(np.std(scdt_scores, ddof=1)) if len(scdt_scores) > 1 else 0.0, 2),
                "streamq_mean": round(float(np.mean(sq_scores)), 2),
                "streamq_std": round(float(np.std(sq_scores, ddof=1)) if len(sq_scores) > 1 else 0.0, 2),
                "cbp_mean": round(float(np.mean(cb_scores)), 2),
                "cbp_std": round(float(np.std(cb_scores, ddof=1)) if len(cb_scores) > 1 else 0.0, 2),
                "p_vs_streamq": round(float(p_sq), 5),
                "cliffs_d_vs_streamq": round(float(d_sq), 3),
                "p_vs_cbp": round(float(p_cb), 5),
                "cliffs_d_vs_cbp": round(float(d_cb), 3),
            }
        )

        row = stats_rows[-1]
        md_lines.append(
            f"| **{env_key}** | {row['scdt_mean']} ± {row['scdt_std']} | "
            f"{row['streamq_mean']} ± {row['streamq_std']} | "
            f"{row['cbp_mean']} ± {row['cbp_std']} | {row['p_vs_streamq']:.4f} |"
        )

    stats_csv = os.path.join(args.input, "stats_report.csv")
    with open(stats_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats_rows[0].keys()))
        writer.writeheader()
        writer.writerows(stats_rows)

    md_path = os.path.join(args.input, "readme_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n--- Ready-to-Paste README Summary Table ---")
    print("\n".join(md_lines))
    print(f"\nSaved stats report to {stats_csv}")

    if os.path.exists(ablat_path):
        with open(ablat_path, "r", encoding="utf-8") as f:
            ablat_data = json.load(f)
        plot_ablations(ablat_data, args.figures)


if __name__ == "__main__":
    main()
