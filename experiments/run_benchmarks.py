import argparse
import csv
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.scdt import SCDTAgent
from src.baselines.streamq_obgd import StreamQObGDAgent
from src.baselines.continual_backprop import ContinualBackpropAgent
from src.envs.contextual_xor import ContextualXOREnv, FeatureDriftXOREnv
from src.envs.inverted_control import InvertedControlEnv


ENV_SPECS = {
    "contextual_xor": {
        "total_steps": 4000,
        "shift_step": 1000,
        "bin_size": 200,
        "gamma": 0.0,
    },
    "feature_drift_xor": {
        "total_steps": 4500,
        "shift_step": 1500,
        "bin_size": 250,
        "gamma": 0.0,
    },
    "cartpole_inverted": {
        "total_steps": 16000,
        "shift_step": 8000,
        "bin_size": 800,
        "gamma": 0.99,
    },
    "acrobot_inverted": {
        "total_steps": 16000,
        "shift_step": 8000,
        "bin_size": 800,
        "gamma": 0.99,
    },
}


def make_env(env_key, seed):
    spec = ENV_SPECS[env_key]
    if env_key == "contextual_xor":
        return ContextualXOREnv(rule_switch_interval=1000, episode_len=100, seed=seed)
    if env_key == "feature_drift_xor":
        return FeatureDriftXOREnv(rule_switch_interval=1000, drift_interval=1500, episode_len=100, seed=seed)
    if env_key == "cartpole_inverted":
        return InvertedControlEnv("CartPole-v1", invert_step=spec["shift_step"], seed=seed)
    if env_key == "acrobot_inverted":
        return InvertedControlEnv("Acrobot-v1", invert_step=spec["shift_step"], seed=seed)
    raise ValueError(f"Unknown env: {env_key}")


def make_agent(agent_name, obs_dim, n_actions, gamma, seed, calibrated=None):
    cal = calibrated or {}
    if agent_name == "SCDT":
        kw = cal.get("scdt", {"alpha_fast": 0.18, "alpha_slow": 0.03, "surprise_tau": 1.35})
        return SCDTAgent(obs_dim=obs_dim, n_actions=n_actions, gamma=gamma, seed=seed, **kw)
    if agent_name == "StreamQ+ObGD":
        kw = cal.get("streamq_obgd", {"lr": 1.0, "kappa": 2.0, "lam": 0.8})
        return StreamQObGDAgent(obs_dim=obs_dim, n_actions=n_actions, gamma=gamma, seed=seed, **kw)
    if agent_name == "ContinualBackprop":
        kw = cal.get("continual_backprop", {"lr": 0.01, "replacement_rate": 1e-3})
        return ContinualBackpropAgent(obs_dim=obs_dim, n_actions=n_actions, gamma=gamma, seed=seed, **kw)
    raise ValueError(f"Unknown agent: {agent_name}")


def warmup_numba():
    env = ContextualXOREnv(seed=999)
    agent = SCDTAgent(obs_dim=env.obs_dim, n_actions=env.n_actions, gamma=0.0, seed=999)
    obs, _ = env.reset(seed=999)
    for _ in range(20):
        a, c = agent.select_action(obs)
        nobs, r, d, _, _ = env.step(a)
        agent.update(obs, a, r, nobs, d, cache=c)
        obs = nobs

def warmup_numba():
    env = ContextualXOREnv(seed=999)
    for agent_name in ["SCDT", "StreamQ+ObGD", "ContinualBackprop"]:
        agent = make_agent(agent_name, env.obs_dim, env.n_actions, 0.0, seed=999)
        obs, _ = env.reset(seed=999)
        for _ in range(25):
            a, c = agent.select_action(obs)
            nobs, r, d, _, _ = env.step(a)
            agent.update(obs, a, r, nobs, d, cache=c)
            obs = nobs


def run_single(env_key, agent_name, seed, calibrated):
    spec = ENV_SPECS[env_key]
    total_steps = spec["total_steps"]
    shift_step = spec["shift_step"]
    bin_size = spec["bin_size"]
    n_bins = total_steps // bin_size

    env = make_env(env_key, seed)
    cal_key = "contextual_xor" if "xor" in env_key else "cartpole_inverted"
    agent = make_agent(
        agent_name, env.obs_dim, env.n_actions, spec["gamma"], seed, calibrated.get(cal_key)
    )

    obs, _ = env.reset(seed=seed)
    bin_sums = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)
    post_shift_rewards = []
    ep_ret = 0.0
    post_shift_ep_returns = []

    agent_time_s = 0.0
    for step in range(total_steps):
        t0 = time.perf_counter()
        action, cache = agent.select_action(obs)
        t1 = time.perf_counter()
        next_obs, reward, done, _, _ = env.step(action)
        t2 = time.perf_counter()
        agent.update(obs, action, reward, next_obs, done, cache=cache)
        t3 = time.perf_counter()
        agent_time_s += (t1 - t0) + (t3 - t2)

        ep_ret += reward
        b = min(step // bin_size, n_bins - 1)
        if "xor" in env_key:
            bin_sums[b] += 1.0 if reward > 0 else 0.0
            bin_counts[b] += 1
            if step >= shift_step:
                post_shift_rewards.append(1.0 if reward > 0 else 0.0)
        elif done:
            bin_sums[b] += ep_ret
            bin_counts[b] += 1
            if step >= shift_step:
                post_shift_ep_returns.append(ep_ret)

        obs = next_obs
        if done:
            ep_ret = 0.0
            obs, _ = env.reset()

    if hasattr(env, "close"):
        env.close()

    curve = [
        float(bin_sums[i] / bin_counts[i]) if bin_counts[i] > 0 else float("nan")
        for i in range(n_bins)
    ]

    if "xor" in env_key:
        metric = float(np.mean(post_shift_rewards)) * 100.0
    else:
        metric = float(np.mean(post_shift_ep_returns)) if post_shift_ep_returns else ep_ret

    return {
        "seed": seed,
        "metric": metric,
        "flops_per_step": agent.flops_per_step(),
        "latency_us_per_step": (agent_time_s / total_steps) * 1e6,
        "curve": curve,
    }


def main():
    parser = argparse.ArgumentParser(description="Run blind-seed continual RL benchmarks.")
    parser.add_argument("--seeds", type=int, default=10, help="Number of blind seeds (starting at 100)")
    parser.add_argument("--output", type=str, default="results/tables/", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    cal_path = os.path.join(args.output, "calibrated_params.json")
    calibrated = {}
    if os.path.exists(cal_path):
        with open(cal_path, "r", encoding="utf-8") as f:
            calibrated = json.load(f)
        print(f"Loaded calibrated parameters from {cal_path}")

    print("Warming up Numba JIT...")
    warmup_numba()

    blind_seeds = [100 + i for i in range(args.seeds)]
    agents = ["SCDT", "StreamQ+ObGD", "ContinualBackprop"]
    raw_results = {"seeds": blind_seeds, "env_specs": ENV_SPECS, "runs": {}}
    summary_rows = []

    for env_key in ENV_SPECS:
        raw_results["runs"][env_key] = {}
        print(f"\n=== Benchmark: {env_key} ({args.seeds} blind seeds) ===")
        for agent_name in agents:
            runs = [run_single(env_key, agent_name, s, calibrated) for s in blind_seeds]
            raw_results["runs"][env_key][agent_name] = runs

            metrics = [r["metric"] for r in runs]
            latencies = [r["latency_us_per_step"] for r in runs]
            flops = runs[0]["flops_per_step"]
            mean_m, std_m = float(np.mean(metrics)), float(np.std(metrics, ddof=1) if len(metrics) > 1 else 0.0)
            mean_lat = float(np.mean(latencies))

            print(
                f"  {agent_name:18s} | score: {mean_m:7.2f} +/- {std_m:6.2f} | "
                f"FLOPs/step: {flops:6d} | CPU: {mean_lat:6.1f} us/step"
            )
            summary_rows.append(
                {
                    "environment": env_key,
                    "agent": agent_name,
                    "mean_score": round(mean_m, 3),
                    "std_score": round(std_m, 3),
                    "flops_per_step": flops,
                    "latency_us_per_step": round(mean_lat, 2),
                    "n_seeds": args.seeds,
                }
            )

    raw_path = os.path.join(args.output, "benchmarks_raw.json")
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw_results, f, indent=2)

    csv_path = os.path.join(args.output, "benchmarks_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved raw logs to {raw_path}")
    print(f"Saved summary table to {csv_path}")


if __name__ == "__main__":
    main()
