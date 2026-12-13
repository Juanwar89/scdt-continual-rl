# SCDT: Sparse Conjunctive Dispersed Trait for Backpropagation-Free Continual RL

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25161182.svg)](https://doi.org/10.5281/zenodo.25161182)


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
  doi          = {10.5281/zenodo.25161182},
  url          = {https://github.com/Juanwar89/scdt-continual-rl}
}
```

---

## License

Released under the [MIT License](LICENSE).

## v1.1 Rigor Audit, C99 Embedded Benchmark & Industrial SiL Case Study

Following an external technical audit of `v1.0.0`, we addressed three methodological and engineering gaps: (1) runtime-audited FLOPs and active trace density, (2) native C99 latency/SRAM benchmarking removing Python/`np.argsort` overhead, and (3) a Software-in-the-Loop (SiL) industrial fault-tolerant control benchmark evaluated with paired non-parametric statistics (**Wilcoxon signed-rank + Holm–Bonferroni** across 30 paired seeds).

### 1. Runtime-Audited Operations (`v1.0` vs. `v1.1`)
Instrumentation of `v1.0` on `CartPole-v1` (clean post-inversion metric: only episodes *starting* at step $\ge 8000$) confirmed that eligibility traces averaged `51.3 / 512` non-zero entries (`5,060` FLOPs + `5,092` comparisons due to full-array `np.argsort` and dense trace scanning). Replacing `np.argsort` with zero-allocation Top-$k$ selection, caching `next_obs` projections, and maintaining a compact active-trace list (`thresh = 0.01`) yields `v1.1`:

| Implementation (Colab CPU, Numba `@njit`) | Active Traces (`nnz`) | Audited FLOPs/step | Comparisons/step | Total Ops | CPU Latency | CartPole Post-Inv (Clean, 5 seeds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCDT `v1.0`** (initial release) | 51.3 / 512 | 5,060 | 5,092 | 10,152 | 225.20 µs | 106.3 ± 17.9 |
| **SCDT `v1.1`** (`thresh=0.01`, no `argsort`) | 38.0 / 512 | **2,721** | **1,143** | **3,864** | **21.24 µs** | **114.3 ± 18.9** |
| **StreamQ(λ)+ObGD** (`4→64→32→2`) | 2,466 / 2,466 | 25,224 | 288 | 25,512 | 17.85 µs* | — |

*\*Measured in Python/Numba; `StreamQ` was timed as a single fused kernel whereas `SCDT` still paid two Python→Numba boundary crossings. True compute latency is isolated below in C99.*

---

### 2. Native C99 Embedded Benchmark (Zero `malloc`, `float32`, Static Memory)
All agents were ported to standalone C99 (`experiments/bench_c99_industrial.c`) with 100% static allocation and benchmarked over 100,000 steps under both scalar MCU-like compilation (`gcc -O2 -fno-tree-vectorize`) and SIMD (`gcc -O3 -march=native`):

| Agent (C99 Scalar Profile, `-O2 -fno-tree-vectorize`) | Static Footprint (`float32`) | Mean Latency | p50 | p99 | Max Control Freq. | Speedup vs. StreamQ | Speedup vs. CBP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SCDT `v1.1` (Block-WTA)** | **14.21 KB** (`8.21 KB` RAM + `6.00 KB` ROM*) | **1.169 µs** | 1.112 µs | **2.229 µs** | **855.4 kHz** | **12.25×** | **9.01×** |
| **SCDT `v1.1` (Exact Top-$k$)** | **14.21 KB** (`8.21 KB` RAM + `6.00 KB` ROM*) | **2.047 µs** | 1.908 µs | **3.921 µs** | **488.5 kHz** | **6.99×** | **5.15×** |
| **Continual Backprop** (`4→64→32→2`) | 10.88 KB | 10.534 µs | 10.049 µs | 17.008 µs | 94.9 kHz | 1.36× | 1.00× |
| **StreamQ(λ)+ObGD** (`4→64→32→2`) | 20.14 KB | 14.318 µs | 13.461 µs | 23.467 µs | 69.8 kHz | 1.00× | 0.74× |

*Under `-O3 -march=native` (SIMD), SCDT achieves **5.58×** (Exact) and **8.32×** (Block-WTA) speedup over `StreamQ(λ)+ObGD`, and **3.29× / 4.90×** over `Continual Backprop`.*
*\*SCDT's fixed conjunctive projections (`conn_idx`, `conn_w`, `bias`) are read-only (`6.00 KB`) and can reside in MCU Flash/ROM, leaving `8.21 KB` of mutable SRAM. Note: in this C99 microbenchmark, SCDT caches `next_obs` projections across consecutive steps while the dense baselines recompute both forward passes; adding forward-pass caching to baselines would reduce their latency by ~15–20%, still leaving SCDT >5×–10× faster.*

---

### 3. Industrial Software-in-the-Loop (SiL) Case Study: 24V DC Servomotor Fault-Tolerant Control
To evaluate practical applicability beyond classic toy tasks, we benchmarked residual online RL on top of an industrial PI velocity controller for a **24V DC servomotor** (RK4 integration at 100 Hz, 20 ms electrical actuator lag, sensor noise $\sigma = 0.03\text{ rad/s}$) undergoing two abrupt physical faults over 55 s without resets:
- **Fault 1 ($t = 15\text{ s}$):** $-65\%$ actuator efficiency, mechanical overload, increased inertia/damping, and $-4\text{ V}$ bias.
- **Fault 2 ($t = 35\text{ s}$):** sudden load shedding and $+10\text{ V}$ opposing bias (requiring full sign reversal of residual compensation).

![DC Servomotor Fault-Tolerant Control](results/figures/industrial_dc_motor_fault_v2.png)

**Mean Absolute Error (MAE in rad/s, lower is better — 30 paired seeds `100..129`):**

| Controller | Nominal (0–15 s) | Fault 1 (15–35 s) | Fault 2 (35–55 s) | **Combined Post-Fault MAE** | 3s Recovery MAE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fixed PI** (industrial baseline) | **0.264 ± 0.001** | 2.985 ± 0.000 | 3.042 ± 0.001 | 3.014 ± 0.000 | 3.924 ± 0.001 |
| **PI + SCDT `v1.1` (Exact Top-$k$)** | 0.712 ± 0.080 | **1.229 ± 0.251** | 1.103 ± 0.255 | **1.166 ± 0.217** | 3.100 ± 0.230 |
| **PI + SCDT `v1.1` (Block-WTA)** | 0.696 ± 0.058 | 1.281 ± 0.227 | 1.097 ± 0.177 | **1.189 ± 0.147** | 3.123 ± 0.220 |
| **PI + Continual Backprop** | 0.552 ± 0.086 | 1.605 ± 0.448 | **0.877 ± 0.260** | 1.241 ± 0.256 | **2.850 ± 0.589** |
| **PI + StreamQ(λ)+ObGD** | 0.596 ± 0.094 | 1.550 ± 0.421 | 1.274 ± 0.640 | 1.412 ± 0.378 | 3.248 ± 0.512 |

**Paired Statistical Analysis (Wilcoxon signed-rank + Holm–Bonferroni correction, $n = 30$):**

| Pairwise Comparison (Post-Fault MAE) | MAE Reduction | Paired $d$ | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Result |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SCDT Exact vs. Fixed PI | **-61.3%** | +8.38 | `1.86e-09` | `1.30e-08` | `***` |
| SCDT Block-WTA vs. Fixed PI | **-60.6%** | +12.19 | `1.86e-09` | `1.30e-08` | `***` |
| SCDT Exact vs. StreamQ(λ)+ObGD | **-17.4%** | +0.58 | `3.22e-03` | `1.61e-02` | `*` |
| SCDT Block-WTA vs. StreamQ(λ)+ObGD | **-15.8%** | +0.56 | `1.06e-02` | `4.24e-02` | `*` |
| SCDT Exact vs. Continual Backprop | -6.1% | +0.21 | `2.37e-01` | `7.10e-01` | `n.s.` (parity at 5.1× lower C99 latency) |
| SCDT Block-WTA vs. Continual Backprop | -4.2% | +0.17 | `4.28e-01` | `8.56e-01` | `n.s.` (parity at 9.0× lower C99 latency) |
| SCDT Exact vs. SCDT Block-WTA | -1.9% | +0.13 | `5.43e-01` | `8.56e-01` | `n.s.` (Block-WTA preserves accuracy) |

**Scope & Limitations of SiL Validation:** (i) Cold-start exploration in the nominal phase (`0–15 s`) adds transient error over the fixed PI; in production, residual output should remain gated off while surprise $\bar{s}$ is below threshold. (ii) Validation is currently Software-in-the-Loop (RK4 physics + C99 host timing); Hardware-in-the-Loop (HiL) validation on an MCU/physical motor bench remains future work.

