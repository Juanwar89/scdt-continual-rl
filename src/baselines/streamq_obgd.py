import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(func):
        return func


@njit
def _sq_forward(x, W1, b1, W2, b2, W3, b3, leaky):
    h1_dim, obs_dim = W1.shape
    h2_dim = W2.shape[0]
    n_actions = W3.shape[0]

    # Layer 1 + LayerNorm + LeakyReLU
    u1 = np.empty(h1_dim, dtype=np.float64)
    mean1 = 0.0
    for i in range(h1_dim):
        acc = b1[i]
        for j in range(obs_dim):
            acc += W1[i, j] * x[j]
        u1[i] = acc
        mean1 += acc
    mean1 /= h1_dim

    var1 = 0.0
    for i in range(h1_dim):
        d = u1[i] - mean1
        var1 += d * d
    inv1 = 1.0 / np.sqrt(var1 / h1_dim + 1e-5)

    n1 = np.empty(h1_dim, dtype=np.float64)
    h1 = np.empty(h1_dim, dtype=np.float64)
    for i in range(h1_dim):
        v = (u1[i] - mean1) * inv1
        n1[i] = v
        h1[i] = v if v > 0.0 else leaky * v

    # Layer 2 + LayerNorm + LeakyReLU
    u2 = np.empty(h2_dim, dtype=np.float64)
    mean2 = 0.0
    for i in range(h2_dim):
        acc = b2[i]
        for j in range(h1_dim):
            acc += W2[i, j] * h1[j]
        u2[i] = acc
        mean2 += acc
    mean2 /= h2_dim

    var2 = 0.0
    for i in range(h2_dim):
        d = u2[i] - mean2
        var2 += d * d
    inv2 = 1.0 / np.sqrt(var2 / h2_dim + 1e-5)

    n2 = np.empty(h2_dim, dtype=np.float64)
    h2 = np.empty(h2_dim, dtype=np.float64)
    for i in range(h2_dim):
        v = (u2[i] - mean2) * inv2
        n2[i] = v
        h2[i] = v if v > 0.0 else leaky * v

    # Readout layer
    q = np.empty(n_actions, dtype=np.float64)
    for a in range(n_actions):
        acc = b3[a]
        for j in range(h2_dim):
            acc += W3[a, j] * h2[j]
        q[a] = acc

    return q, n1, inv1, h1, n2, inv2, h2


@njit
def _zero_traces(zW1, zb1, zW2, zb2, zW3, zb3):
    zW1.fill(0.0)
    zb1.fill(0.0)
    zW2.fill(0.0)
    zb2.fill(0.0)
    zW3.fill(0.0)
    zb3.fill(0.0)


@njit
def _sq_update(
    x, n1, inv1, h1, n2, inv2, h2,
    W1, b1, W2, b2, W3, b3,
    zW1, zb1, zW2, zb2, zW3, zb3,
    action, is_exploratory, delta, decay, lr, kappa, leaky, done
):
    h1_dim, obs_dim = W1.shape
    h2_dim = W2.shape[0]
    n_actions = W3.shape[0]

    # Backprop through readout -> layer 2
    dn2 = np.empty(h2_dim, dtype=np.float64)
    mean_dn2 = 0.0
    mean_dn2_n2 = 0.0
    for i in range(h2_dim):
        d = W3[action, i] * (1.0 if n2[i] > 0.0 else leaky)
        dn2[i] = d
        mean_dn2 += d
        mean_dn2_n2 += d * n2[i]
    mean_dn2 /= h2_dim
    mean_dn2_n2 /= h2_dim

    du2 = np.empty(h2_dim, dtype=np.float64)
    for i in range(h2_dim):
        du2[i] = inv2 * (dn2[i] - mean_dn2 - n2[i] * mean_dn2_n2)

    # Backprop through layer 2 -> layer 1
    dn1 = np.empty(h1_dim, dtype=np.float64)
    mean_dn1 = 0.0
    mean_dn1_n1 = 0.0
    for j in range(h1_dim):
        dh1 = 0.0
        for i in range(h2_dim):
            dh1 += W2[i, j] * du2[i]
        d = dh1 * (1.0 if n1[j] > 0.0 else leaky)
        dn1[j] = d
        mean_dn1 += d
        mean_dn1_n1 += d * n1[j]
    mean_dn1 /= h1_dim
    mean_dn1_n1 /= h1_dim

    du1 = np.empty(h1_dim, dtype=np.float64)
    for j in range(h1_dim):
        du1[j] = inv1 * (dn1[j] - mean_dn1 - n1[j] * mean_dn1_n1)

    # Watkins's Q(lambda): reset traces on exploratory actions
    if is_exploratory:
        _zero_traces(zW1, zb1, zW2, zb2, zW3, zb3)

    delta_bar = abs(delta) if abs(delta) > 1.0 else 1.0
    bound_coef = lr * kappa * delta_bar

    # Per-layer ObGD: W3
    z_l1 = 0.0
    for a in range(n_actions):
        for j in range(h2_dim):
            val = zW3[a, j] * decay + (h2[j] if a == action else 0.0)
            zW3[a, j] = val
            z_l1 += abs(val)
    M_b = bound_coef * z_l1
    scale = (lr / (M_b if M_b > 1.0 else 1.0)) * delta
    for a in range(n_actions):
        for j in range(h2_dim):
            W3[a, j] += scale * zW3[a, j]

    # Per-layer ObGD: b3
    z_l1 = 0.0
    for a in range(n_actions):
        val = zb3[a] * decay + (1.0 if a == action else 0.0)
        zb3[a] = val
        z_l1 += abs(val)
    M_b = bound_coef * z_l1
    scale = (lr / (M_b if M_b > 1.0 else 1.0)) * delta
    for a in range(n_actions):
        b3[a] += scale * zb3[a]

    # Per-layer ObGD: W2
    z_l1 = 0.0
    for i in range(h2_dim):
        g_i = du2[i]
        for j in range(h1_dim):
            val = zW2[i, j] * decay + g_i * h1[j]
            zW2[i, j] = val
            z_l1 += abs(val)
    M_b = bound_coef * z_l1
    scale = (lr / (M_b if M_b > 1.0 else 1.0)) * delta
    for i in range(h2_dim):
        for j in range(h1_dim):
            W2[i, j] += scale * zW2[i, j]

    # Per-layer ObGD: b2
    z_l1 = 0.0
    for i in range(h2_dim):
        val = zb2[i] * decay + du2[i]
        zb2[i] = val
        z_l1 += abs(val)
    M_b = bound_coef * z_l1
    scale = (lr / (M_b if M_b > 1.0 else 1.0)) * delta
    for i in range(h2_dim):
        b2[i] += scale * zb2[i]

    # Per-layer ObGD: W1
    z_l1 = 0.0
    for i in range(h1_dim):
        g_i = du1[i]
        for j in range(obs_dim):
            val = zW1[i, j] * decay + g_i * x[j]
            zW1[i, j] = val
            z_l1 += abs(val)
    M_b = bound_coef * z_l1
    scale = (lr / (M_b if M_b > 1.0 else 1.0)) * delta
    for i in range(h1_dim):
        for j in range(obs_dim):
            W1[i, j] += scale * zW1[i, j]

    # Per-layer ObGD: b1
    z_l1 = 0.0
    for i in range(h1_dim):
        val = zb1[i] * decay + du1[i]
        zb1[i] = val
        z_l1 += abs(val)
    M_b = bound_coef * z_l1
    scale = (lr / (M_b if M_b > 1.0 else 1.0)) * delta
    for i in range(h1_dim):
        b1[i] += scale * zb1[i]

    if done:
        _zero_traces(zW1, zb1, zW2, zb2, zW3, zb3)


class StreamQObGDAgent:
    """Numba-accelerated StreamQ(lambda) with Overshooting-bounded Gradient Descent (ObGD)."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 64,
        lr: float = 0.5,
        gamma: float = 0.99,
        lam: float = 0.8,
        kappa: float = 1.0,
        epsilon: float = 0.05,
        seed: int = 0,
    ):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.lam = lam
        self.kappa = kappa
        self.epsilon = epsilon
        self.leaky = 0.01
        self.rng = np.random.default_rng(seed)

        self.h1 = hidden_dim
        self.h2 = max(16, hidden_dim // 2)

        self.W1 = self._sparse_init(self.h1, obs_dim)
        self.b1 = np.zeros(self.h1, dtype=np.float64)
        self.W2 = self._sparse_init(self.h2, self.h1)
        self.b2 = np.zeros(self.h2, dtype=np.float64)
        self.W3 = self.rng.uniform(-0.1, 0.1, size=(n_actions, self.h2)).astype(np.float64)
        self.b3 = np.zeros(n_actions, dtype=np.float64)

        self.zW1 = np.zeros_like(self.W1)
        self.zb1 = np.zeros_like(self.b1)
        self.zW2 = np.zeros_like(self.W2)
        self.zb2 = np.zeros_like(self.b2)
        self.zW3 = np.zeros_like(self.W3)
        self.zb3 = np.zeros_like(self.b3)

    def _sparse_init(self, out_dim, in_dim, sparsity=0.5):
        bound = 1.0 / np.sqrt(max(in_dim, 1))
        W = self.rng.uniform(-bound, bound, size=(out_dim, in_dim))
        mask = self.rng.random((out_dim, in_dim)) >= sparsity
        return np.ascontiguousarray(W * mask, dtype=np.float64)

    def reset_traces(self):
        _zero_traces(self.zW1, self.zb1, self.zW2, self.zb2, self.zW3, self.zb3)

    def _forward(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        q, n1, inv1, h1, n2, inv2, h2 = _sq_forward(
            x, self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.leaky
        )
        return q, (x, n1, inv1, h1, n2, inv2, h2)

    def select_action(self, obs, greedy: bool = False):
        q, fwd = self._forward(obs)
        if not greedy and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, self.n_actions))
        else:
            action = int(np.argmax(q))
        return action, (q, fwd)

    def update(self, obs, action, reward, next_obs, done, cache=None):
        if cache is None:
            q, fwd = self._forward(obs)
        else:
            q, fwd = cache

        q_sa = q[action]
        if done:
            target = float(reward)
        else:
            next_q, _ = self._forward(next_obs)
            target = float(reward) + self.gamma * float(np.max(next_q))

        delta = float(np.clip(target - q_sa, -10.0, 10.0))
        x, n1, inv1, h1, n2, inv2, h2 = fwd
        is_exploratory = action != int(np.argmax(q))

        _sq_update(
            x, n1, inv1, h1, n2, inv2, h2,
            self.W1, self.b1, self.W2, self.b2, self.W3, self.b3,
            self.zW1, self.zb1, self.zW2, self.zb2, self.zW3, self.zb3,
            action, is_exploratory, delta, self.gamma * self.lam,
            self.lr, self.kappa, self.leaky, done,
        )
        return abs(delta)

    def flops_per_step(self) -> int:
        fwd_macs = self.obs_dim * self.h1 + self.h1 * self.h2 + self.h2 * self.n_actions
        norm_ops = 6 * (self.h1 + self.h2)
        n_params = (
            self.W1.size + self.b1.size + self.W2.size + self.b2.size + self.W3.size + self.b3.size
        )
        return int(2 * (2 * fwd_macs + norm_ops) + 2 * fwd_macs + 4 * n_params)
