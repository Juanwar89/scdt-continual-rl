| Benchmark | SCDT (Zero Backprop) | StreamQ(λ)+ObGD | Continual Backprop | p-value (vs StreamQ) |
| :--- | :---: | :---: | :---: | :---: |
| **contextual_xor** | 70.61 ± 5.98 | 90.67 ± 2.76 | 87.34 ± 3.71 | 0.0000 |
| **feature_drift_xor** | 81.18 ± 5.19 | 89.51 ± 3.18 | 90.75 ± 2.04 | 0.0000 |
| **cartpole_inverted** | 274.01 ± 78.2 | 90.47 ± 27.73 | 18.64 ± 0.97 | 0.0000 |
| **acrobot_inverted** | -382.34 ± 105.15 | -431.99 ± 31.35 | -484.98 ± 14.07 | 0.2398 |
