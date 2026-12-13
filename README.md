# SCDT: Sparse Conjunctive Dispersed Trait for Backpropagation-Free Continual RL

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

**SCDT (Sparse Conjunctive Dispersed Trait)** is a lightweight, backpropagation-free, replay-buffer-free reinforcement learning architecture designed for fast online adaptation in low-dimensional non-stationary environments.

This repository contains the Numba-accelerated reference implementation, fair-calibration benchmarking suite (with all agents compiled via Numba `@njit` for apples-to-apples CPU timing), component ablations, statistical analysis scripts, and a standalone interactive browser demo comparing SCDT against **StreamQ(λ)+ObGD** and **Continual Backprop**.

---

## Architecture Overview

Rather than relying on dense multi-layer perceptrons, global backpropagation, or experience replay buffers, SCDT combines four minimal local mechanisms:

* **Zero Backpropagation & Zero Replay Buffer:** All synaptic updates are strictly local, online, and driven by sparse eligibility traces.
* **Fixed Sparse Conjunctive Projections ($c=4$) + $k$-WTA:** Maps observations into $M=256$ units with $k=16$ active winners per step (6.25% sparsity), reducing destructive interference across state regions.
* **Dual-Timescale Arbitration ($w_{\text{fast}}$ / $w_{\text{slow}}$):** Blends plastic fast weights with consolidated slow weights through an arbitration gate $g$.
* **Surprise-Based Gating ($\bar{s}$):** Tracks the ratio of fast-to-slow TD prediction error to detect abrupt dynamics or rule shifts, boosting fast plasticity and decaying stale traces/slow weights on high surprise.

---

## Empirical Summary & Explicit Limitations

This release is presented as a reproducible empirical study and lightweight architectural prototype—not a universal replacement for gradient-based deep RL.

### Where SCDT Performs Well
* **Non-Stationary Control (`CartPole-v1` Inverted):** Across 30 blind test seeds, SCDT achieves **274.01 ± 78.20** post-inversion episode return, substantially outperforming calibrated **StreamQ(λ)+ObGD** (**90.47 ± 27.73**, Mann–Whitney $p < 0.0001$) and **Continual Backprop** (**18.64 ± 0.97**).
* **Theoretical Compute Efficiency:** Operates at **3,904 FLOPs/step** on CartPole-v1—**6.5× fewer** theoretical FLOPs than StreamQ(λ)+ObGD (**25,224**) and **5.0× fewer** than Continual Backprop (**19,524**).
* **Verified Surprise Contribution:** Ablating surprise gating drops Contextual XOR post-shift accuracy from **67.80%** to **59.67%** and increases variance on inverted CartPole-v1 (**±58.13 → ±79.06**).

### Known Limitations & Failure Modes
* **Abrupt Rule Flips & Distractor Noise (`XOR` Suite):** On periodic Contextual XOR and Feature-Drift XOR (67% uniform distractor noise + input permutations), fixed random projections recover slower after switches than gradient-based baselines (**70.61%** vs. **90.67%** and **81.18%** vs. **90.75%**, $p < 0.0001$).
* **Sparse-Reward Inversion Variance (`Acrobot-v1` Inverted):** Although SCDT reaches a higher mean return before and after inversion (**-382.34 ± 105.15** vs. **-431.99 ± 31.35** for StreamQ+ObGD), seed-to-seed variance is high and the post-inversion difference is not statistically significant ($p = 0.2398$).
* **FLOPs vs. Wall-Clock CPU Latency Paradox:** When all three agents are fairly compiled with Numba `@njit` and timed strictly on `select_action + update`, SCDT runs at **42.1 µs/step** vs. **27.4 µs/step** (StreamQ+ObGD) and **25.1 µs/step** (Continual Backprop). Top-k sorting (`argsort`) and indirect sparse memory indexing incur CPU cache overhead compared to contiguous dense loops.
* **Limited Dual-Timescale Gain on Current Tasks:** In 20-seed ablations, single-timescale SCDT performs on par with full dual-timescale arbitration (**67.65%** vs. **67.80%** on XOR; **253.44** vs. **249.55** on CartPole), suggesting dual-timescale benefits may require longer multi-context retention horizons.

---

## Benchmark Results (30 Blind Seeds)

All agents were calibrated on held-out tuning seeds (`0–2`) and evaluated strictly on 30 blind test seeds (`100–129`). Scores report post-shift accuracy (%) for XOR benchmarks and post-inversion mean episode return for Gymnasium control tasks.

| Benchmark | Regime / Shift | SCDT (Zero Backprop) | StreamQ(λ)+ObGD | Continual Backprop | $p$-value (vs. StreamQ) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Contextual XOR** | Periodic rule switch | 70.61 ± 5.98 | **90.67 ± 2.76** | 87.34 ± 3.71 | `< 0.0001` |
| **Feature-Drift XOR** | 67% noise + feature drift | 81.18 ± 5.19 | 89.51 ± 3.18 | **90.75 ± 2.04** | `< 0.0001` |
| **CartPole-v1** | Live control inversion (step 8k) | **274.01 ± 78.20** | 90.47 ± 27.73 | 18.64 ± 0.97 | `< 0.0001` |
| **Acrobot-v1** | Live control inversion (step 8k) | **-382.34 ± 105.15** | -431.99 ± 31.35 | -484.98 ± 14.07 | `0.2398` (n.s.) |

![Learning Curves across 30 Blind Seeds](results/figures/learning_curves.png)

### Compute Cost: Theoretical FLOPs vs. Fair Numba CPU Latency (`CartPole-v1`)

All three agents use `@njit`-compiled forward/update kernels; latency measures agent compute only (`select_action + update`, excluding Gymnasium environment step overhead).

| Agent | Implementation | Analytical FLOPs / Step | Measured CPU Latency (µs / step) |
| :--- | :--- | :---: | :---: |
| **SCDT** ($M=256, k=16, c=4$) | Numba `@njit` (sparse) | **3,904** | 42.1 |
| **StreamQ(λ)+ObGD** ($H=64 \to 32$) | Numba `@njit` (dense) | 25,224 | 27.4 |
| **Continual Backprop** ($H=64 \to 32$) | Numba `@njit` (dense) | 19,524 | **25.1** |

![Theoretical FLOPs vs Measured CPU Latency](results/figures/flops_vs_latency.png)

### Component Ablations (20 Blind Seeds)

| Variant | Contextual XOR (Post-Shift %) | CartPole-v1 (Post-Inversion Return) |
| :--- | :---: | :---: |
| **SCDT (Full)** | **67.80 ± 7.29** | 249.55 ± 58.13 |
| **No Surprise** | 59.67 ± 6.99 | 234.03 ± 79.06 |
| **Single Timescale** | 67.65 ± 7.31 | **253.44 ± 68.51** |
| **With Pruning** | 67.67 ± 8.42 | 242.84 ± 57.23 |

![SCDT Component Ablations](results/figures/ablations.png)

---

## Reproducibility & Quickstart

### 1. Installation
```bash
git clone [https://github.com/Juanwar89/scdt-continual-rl.git](https://github.com/Juanwar89/scdt-continual-rl.git)
cd scdt-continual-rl
pip install -r requirements.txt
```

### 2. Run Full Experimental Pipeline
```bash
python experiments/calibrate.py --seeds 3 --output results/tables/
python experiments/run_benchmarks.py --seeds 30 --output results/tables/
python experiments/run_ablations.py --seeds 20 --output results/tables/
python experiments/stats_analysis.py --input results/tables/ --figures results/figures/
```

Raw per-seed logs (`benchmarks_raw.json`, `ablations_raw.json`), statistical tests (`stats_report.csv`), and figures (`results/figures/*.png`) are regenerated automatically.

---

## Interactive Browser Demo

Open `demos/scdt_vs_streamq_arena.html` directly in any modern browser (zero dependencies) to watch SCDT's live 256-unit $k$-WTA grid (16 active units), surprise meter ($\bar{s}$), and dual arbiter ($g$) respond to live control inversions side-by-side against a dense baseline.

---

## Author & Transparency Note

This is an independent undergraduate research project conceived, directed, executed, and verified by **Juan Camilo Arias Perdomo** (Systems and Computer Engineering, Universidad del Quindío), who holds sole authorship and full responsibility for the experimental design, empirical data, and scientific claims. Generative AI tools (Google Gemini) were used strictly as an engineering and editorial assistant for code refactoring and English polishing; all experiments were executed and verified independently.

---

## Citation

If you reference this code, benchmark methodology, or empirical findings, please cite the archived Zenodo release:

```bibtex
@software{arias_perdomo_2026_scdt,
  author       = {Arias Perdomo, Juan Camilo},
  title        = {{SCDT: Sparse Conjunctive Dispersed Trait for Backpropagation-Free Continual Reinforcement Learning}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.XXXXXXX},
  url          = {[https://github.com/Juanwar89/scdt-continual-rl](https://github.com/Juanwar89/scdt-continual-rl)}
}
```

---

## License

Released under the [MIT License](LICENSE).
