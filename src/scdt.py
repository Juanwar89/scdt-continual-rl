import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(func):
        return func


@njit
def _project_kwta(x, conn_idx, conn_w, bias, k):
    M, c = conn_idx.shape
    z = np.empty(M, dtype=np.float64)
    for m in range(M):
        acc = bias[m]
        for j in range(c):
            acc += conn_w[m, j] * x[conn_idx[m, j]]
        z[m] = acc

    order = np.argsort(z)
    top_idx = order[M - k : M]
    cutoff = z[order[M - k - 1]] if M > k else 0.0

    phi = np.empty(k, dtype=np.float64)
    norm_sq = 0.0
    for i in range(k):
        v = z[top_idx[i]] - cutoff
        if v < 1e-6:
            v = 1e-6
        phi[i] = v
        norm_sq += v * v

    inv_norm = 1.0 / np.sqrt(norm_sq)
    for i in range(k):
        phi[i] *= inv_norm

    return top_idx, phi


@njit
def _compute_q_values(top_idx, phi, w_fast, w_slow, g, use_dual):
    n_actions = w_fast.shape[0]
    k = top_idx.shape[0]
    q_vals = np.zeros(n_actions, dtype=np.float64)
    for a in range(n_actions):
        qf = 0.0
        qs = 0.0
        for i in range(k):
            idx = top_idx[i]
            p = phi[i]
            qf += w_fast[a, idx] * p
            if use_dual:
                qs += w_slow[a, idx] * p
        if use_dual:
            q_vals[a] = g * qf + (1.0 - g) * qs
        else:
            q_vals[a] = qf
    return q_vals


@njit
def _sparse_update(
    w_fast, w_slow, traces, action, top_idx, phi,
    delta, gamma_lam, lr_fast, lr_slow, consolid_rate, g, use_dual
):
    n_actions, M = traces.shape
    k = top_idx.shape[0]

    for a in range(n_actions):
        for m in range(M):
            t = traces[a, m]
            if t != 0.0:
                t *= gamma_lam
                if abs(t) < 1e-5:
                    t = 0.0
                traces[a, m] = t

    for i in range(k):
        idx = top_idx[i]
        val = traces[action, idx] + phi[i]
        if val > 2.0:
            val = 2.0
        elif val < -2.0:
            val = -2.0
        traces[action, idx] = val

    for a in range(n_actions):
        for m in range(M):
            t = traces[a, m]
            if t != 0.0:
                wf = w_fast[a, m] + lr_fast * delta * t
                w_fast[a, m] = wf
                if use_dual:
                    ws = w_slow[a, m] + lr_slow * delta * t
                    ws += consolid_rate * (1.0 - g) * (wf - ws)
                    w_slow[a, m] = ws


class SCDTAgent:
    """Sparse Conjunctive Dispersed Trait (backpropagation-free continual RL)."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        M: int = 256,
        k: int = 16,
        c: int = 4,
        alpha_fast: float = 0.18,
        alpha_slow: float = 0.03,
        gamma: float = 0.99,
        lam: float = 0.75,
        epsilon: float = 0.05,
        beta_fast: float = 0.15,
        beta_slow: float = 0.01,
        surprise_tau: float = 1.35,
        surprise_kappa: float = 3.0,
        consolid_rate: float = 0.08,
        use_surprise: bool = True,
        use_dual_timescale: bool = True,
        use_pruning: bool = False,
        prune_interval: int = 500,
        seed: int = 0,
    ):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.M = M
        self.k = min(k, M - 1)
        self.c = c
        self.alpha_fast = alpha_fast
        self.alpha_slow = alpha_slow
        self.gamma = gamma
        self.lam = lam
        self.epsilon = epsilon
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.surprise_tau = surprise_tau
        self.surprise_kappa = surprise_kappa
        self.consolid_rate = consolid_rate
        self.use_surprise = use_surprise
        self.use_dual_timescale = use_dual_timescale
        self.use_pruning = use_pruning
        self.prune_interval = prune_interval

        self.rng = np.random.default_rng(seed)

        self.conn_idx = self.rng.integers(0, obs_dim, size=(M, c), dtype=np.int64)
        self.conn_w = self.rng.normal(0.0, 1.0 / np.sqrt(c), size=(M, c)).astype(np.float64)
        self.bias = self.rng.uniform(-0.8, 0.8, size=M).astype(np.float64)

        self.w_fast = np.zeros((n_actions, M), dtype=np.float64)
        self.w_slow = np.zeros((n_actions, M), dtype=np.float64)
        self.traces = np.zeros((n_actions, M), dtype=np.float64)

        self.err_fast = 0.1
        self.err_slow = 0.1
        self.surprise_bar = 1.0
        self.g = 0.5

        self.usage = np.zeros(M, dtype=np.int64)
        self.steps = 0

    def reset_traces(self):
        self.traces.fill(0.0)

    def _encode(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        return _project_kwta(x, self.conn_idx, self.conn_w, self.bias, self.k)

    def select_action(self, obs, greedy: bool = False):
        top_idx, phi = self._encode(obs)
        if not greedy and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, self.n_actions))
        else:
            q_vals = _compute_q_values(
                top_idx, phi, self.w_fast, self.w_slow, self.g, self.use_dual_timescale
            )
            action = int(np.argmax(q_vals))
        return action, (top_idx, phi)

    def update(self, obs, action, reward, next_obs, done, cache=None):
        if cache is None:
            top_idx, phi = self._encode(obs)
        else:
            top_idx, phi = cache

        q_vals = _compute_q_values(
            top_idx, phi, self.w_fast, self.w_slow, self.g, self.use_dual_timescale
        )
        q_sa = q_vals[action]

        if done:
            target = float(reward)
        else:
            next_idx, next_phi = self._encode(next_obs)
            next_q = _compute_q_values(
                next_idx, next_phi, self.w_fast, self.w_slow, self.g, self.use_dual_timescale
            )
            target = float(reward) + self.gamma * float(np.max(next_q))

        delta = float(np.clip(target - q_sa, -10.0, 10.0))

        if self.use_surprise:
            abs_err = abs(delta)
            self.err_fast = (1.0 - self.beta_fast) * self.err_fast + self.beta_fast * abs_err
            self.err_slow = (1.0 - self.beta_slow) * self.err_slow + self.beta_slow * abs_err
            self.surprise_bar = self.err_fast / (self.err_slow + 1e-6)
            logit = np.clip(
                self.surprise_kappa * (self.surprise_bar - self.surprise_tau), -15.0, 15.0
            )
            self.g = float(0.1 + 0.85 / (1.0 + np.exp(-logit)))
            lr_fast = self.alpha_fast * (0.6 + 1.4 * self.g)
            lr_slow = self.alpha_slow * (1.1 - 0.8 * self.g)
            if self.surprise_bar > self.surprise_tau * 1.3:
                self.traces *= 0.5
                self.w_slow[:, top_idx] *= 0.85
        else:
            self.g = 0.5
            lr_fast = self.alpha_fast
            lr_slow = self.alpha_slow

        _sparse_update(
            self.w_fast,
            self.w_slow,
            self.traces,
            action,
            top_idx,
            phi,
            delta,
            self.gamma * self.lam,
            lr_fast,
            lr_slow,
            self.consolid_rate,
            self.g,
            self.use_dual_timescale,
        )

        self.steps += 1
        if self.use_pruning:
            self.usage[top_idx] += 1
            if self.steps % self.prune_interval == 0:
                dead = int(np.argmin(self.usage))
                self.conn_idx[dead] = self.rng.integers(0, self.obs_dim, size=self.c)
                self.conn_w[dead] = self.rng.normal(0.0, 1.0 / np.sqrt(self.c), size=self.c)
                self.bias[dead] = self.rng.uniform(-0.8, 0.8)
                self.w_fast[:, dead] = 0.0
                self.w_slow[:, dead] = 0.0
                self.traces[:, dead] = 0.0
                self.usage[dead] = 0

        if done:
            self.reset_traces()

        return abs(delta)

    def flops_per_step(self) -> int:
        proj_flops = self.M * (2 * self.c + 1)
        kwta_flops = int(self.M * np.log2(max(self.k, 2))) + 4 * self.k
        readout_flops = 2 * (self.k * self.n_actions * (4 if self.use_dual_timescale else 2))
        update_flops = self.k * self.n_actions * (8 if self.use_dual_timescale else 4)
        return int(proj_flops + kwta_flops + readout_flops + update_flops)

# === FIN DE scdt.py ===
