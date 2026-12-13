import argparse
import json
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.scdt import SCDTAgent
from src.baselines.streamq_obgd import StreamQObGDAgent
from src.baselines.continual_backprop import ContinualBackpropAgent
from src.envs.contextual_xor import ContextualXOREnv
from src.envs.inverted_control import InvertedControlEnv


def evaluate_config(agent_cls, agent_kwargs, env_name, seeds, total_steps):
    scores = []
    for seed in seeds:
        if env_name == "contextual_xor":
            env = ContextualXOREnv(rule_switch_interval=800, episode_len=100, seed=seed)
            gamma = 0.0
        else:
            env = InvertedControlEnv("CartPole-v1", invert_step=total_steps // 2, seed=seed)
            gamma = 0.99

        agent = agent_cls(
            obs_dim=env.obs_dim,
            n_actions=env.n_actions,
            gamma=gamma,
            seed=seed,
            **agent_kwargs,
        )

        obs, _ = env.reset(seed=seed)
        ep_ret = 0.0
        ep_returns = []
        for _ in range(total_steps):
            action, cache = agent.select_action(obs)
            next_obs, reward, done, _, _ = env.step(action)
            agent.update(obs, action, reward, next_obs, done, cache=cache)
            ep_ret += reward
            obs = next_obs
            if done:
                ep_returns.append(ep_ret)
                ep_ret = 0.0
                obs, _ = env.reset()

        if hasattr(env, "close"):
            env.close()
        scores.append(float(np.mean(ep_returns[-10:])) if ep_returns else ep_ret)
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description="Fair hyperparameter calibration on tuning seeds.")
    parser.add_argument("--seeds", type=int, default=3, help="Number of tuning seeds (0..N-1)")
    parser.add_argument("--output", type=str, default="results/tables/", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    tuning_seeds = list(range(args.seeds))

    grids = {
        "scdt": (
            SCDTAgent,
            [
                {"alpha_fast": 0.12, "alpha_slow": 0.02, "surprise_tau": 1.30},
                {"alpha_fast": 0.18, "alpha_slow": 0.03, "surprise_tau": 1.35},
                {"alpha_fast": 0.25, "alpha_slow": 0.04, "surprise_tau": 1.40},
            ],
        ),
                "streamq_obgd": (
            StreamQObGDAgent,
            [
                {"lr": 0.5, "kappa": 0.5, "lam": 0.8},
                {"lr": 0.5, "kappa": 1.0, "lam": 0.8},
                {"lr": 0.5, "kappa": 2.0, "lam": 0.75},
            ],
        ),

        "continual_backprop": (
            ContinualBackpropAgent,
            [
                {"lr": 0.005, "replacement_rate": 1e-3},
                {"lr": 0.01, "replacement_rate": 1e-3},
                {"lr": 0.02, "replacement_rate": 2e-3},
            ],
        ),
    }

    best_params = {}
    for env_name, steps in [("contextual_xor", 2400), ("cartpole_inverted", 8000)]:
        best_params[env_name] = {}
        print(f"\n=== Calibrating on {env_name} ({args.seeds} tuning seeds) ===")
        for name, (cls, candidates) in grids.items():
            best_score = -1e18
            best_cfg = candidates[0]
            for cfg in candidates:
                score = evaluate_config(cls, cfg, env_name, tuning_seeds, steps)
                print(f"  {name:20s} {cfg} -> {score:.2f}")
                if score > best_score:
                    best_score = score
                    best_cfg = cfg
            best_params[env_name][name] = best_cfg
            print(f"  >> Selected {name}: {best_cfg} (score={best_score:.2f})")

    out_path = os.path.join(args.output, "calibrated_params.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)
    print(f"\nSaved calibrated parameters to {out_path}")


if __name__ == "__main__":
    main()
