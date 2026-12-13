import argparse
import csv
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.scdt import SCDTAgent
from src.envs.contextual_xor import ContextualXOREnv
from src.envs.inverted_control import InvertedControlEnv


VARIANTS = {
    "SCDT (Full)": {"use_surprise": True, "use_dual_timescale": True, "use_pruning": False},
    "No Surprise": {"use_surprise": False, "use_dual_timescale": True, "use_pruning": False},
    "Single Timescale": {"use_surprise": True, "use_dual_timescale": False, "use_pruning": False},
    "With Pruning": {"use_surprise": True, "use_dual_timescale": True, "use_pruning": True},
}


def run_ablation_seed(env_key, variant_cfg, seed):
    if env_key == "contextual_xor":
        env = ContextualXOREnv(rule_switch_interval=1000, episode_len=100, seed=seed)
        total_steps, shift_step, gamma = 4000, 1000, 0.0
    else:
        env = InvertedControlEnv("CartPole-v1", invert_step=8000, seed=seed)
        total_steps, shift_step, gamma = 16000, 8000, 0.99

    agent = SCDTAgent(
        obs_dim=env.obs_dim,
        n_actions=env.n_actions,
        gamma=gamma,
        seed=seed,
        **variant_cfg,
    )

    obs, _ = env.reset(seed=seed)
    ep_ret = 0.0
    post_scores = []

    for step in range(total_steps):
        action, cache = agent.select_action(obs)
        next_obs, reward, done, _, _ = env.step(action)
        agent.update(obs, action, reward, next_obs, done, cache=cache)
        ep_ret += reward
        if env_key == "contextual_xor" and step >= shift_step:
            post_scores.append(100.0 if reward > 0 else 0.0)
        obs = next_obs
        if done:
            if env_key != "contextual_xor" and step >= shift_step:
                post_scores.append(ep_ret)
            ep_ret = 0.0
            obs, _ = env.reset()

    if hasattr(env, "close"):
        env.close()
    return float(np.mean(post_scores)) if post_scores else ep_ret


def main():
    parser = argparse.ArgumentParser(description="Run SCDT component ablations.")
    parser.add_argument("--seeds", type=int, default=10, help="Number of blind seeds")
    parser.add_argument("--output", type=str, default="results/tables/", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    seeds = [200 + i for i in range(args.seeds)]

    raw = {"seeds": seeds, "runs": {}}
    rows = []

    for env_key in ["contextual_xor", "cartpole_inverted"]:
        raw["runs"][env_key] = {}
        print(f"\n=== Ablations on {env_key} ({args.seeds} seeds) ===")
        for name, cfg in VARIANTS.items():
            scores = [run_ablation_seed(env_key, cfg, s) for s in seeds]
            raw["runs"][env_key][name] = scores
            mean_s = float(np.mean(scores))
            std_s = float(np.std(scores, ddof=1) if len(scores) > 1 else 0.0)
            print(f"  {name:18s} | {mean_s:7.2f} +/- {std_s:6.2f}")
            rows.append(
                {
                    "environment": env_key,
                    "variant": name,
                    "mean_score": round(mean_s, 3),
                    "std_score": round(std_s, 3),
                    "n_seeds": args.seeds,
                }
            )

    raw_path = os.path.join(args.output, "ablations_raw.json")
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2)

    csv_path = os.path.join(args.output, "ablations_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved ablation results to {csv_path}")


if __name__ == "__main__":
    main()
