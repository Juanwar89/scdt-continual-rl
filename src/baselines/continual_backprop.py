import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(func):
        return func


@njit
def _cbp_forward(x, W1, b1, W2, b2, W3, b3, leaky):
    h1_dim, obs_dim = W1.shape
    h2_dim = W2.shape[0]
    n_actions = W3.shape[0]

    z1 = np.empty(h1_dim, dtype=np.float64)
    h1 = np.empty(h1_dim, dtype=np.float64)
    for i in range(h1_dim):
        acc = b1[i]
        for j in range(obs_dim):
            acc += W1[i, j] * x[j]
        z1[i] = acc
        h1[i] = acc if acc > 0.0 else leaky * acc

    z2 = np.empty(h2_dim, dtype=np.float64)
    h2 = np.empty(h2_dim, dtype=np.float64)
    for i in range(h2_dim):
        acc = b2[i]
        for j in range(h1_dim):
            acc += W2[i, j] * h1[j]
        z2[i] = acc
        h2[i] = acc if acc > 0.0 else leaky * acc

    q = np.empty(n_actions, dtype=np.float64)
    for a in range(n_actions):
        acc = b3[a]
        for j in range(h2_dim):
            acc += W3[a, j] * h2[j]
        q[a] = acc

    return q, z1, h1, z2, h2


@njit
def _clip5(v):
    if v > 5.0:
        return 5.0
    if v < -5.0:
        return -5.0
    return v


@njit
def _cbp_update(
    x, z1, h1, z2, h2,
    W1, b1, W2, b2, W3, b3,
    age1, age2, util1, util2,
    action, delta, lr, leaky, utility_decay,
    maturity_threshold, replacement_rate, acc_rep1, acc_rep2
):
    h1_dim, obs_dim = W1.shape
    h2_dim = W2.shape[0]
    n_actions = W3.shape[0]

    # Compute gradients using pre-update weights
    dz2 = np.empty(h2_dim, dtype=np.float64)
    for i in range(h2_dim):
        dh2 = W3[action, i] * delta
        dz2[i] = dh2 * (1.0 if z2[i] > 0.0 else leaky)

    dz1 = np.empty(h1_dim, dtype=np.float64)
    for j in range(h1_dim):
        dh1 = 0.0
        for i in range(h2_dim):
            dh1 += W2[i, j] * dz2[i]
        dz1[j] = dh1 * (1.0 if z1[j] > 0.0 else leaky)

    # Apply clipped SGD updates
    b3[action] += lr * _clip5(delta)
    for j in range(h2_dim):
        W3[action, j] += lr * _clip5(delta * h2[j])

    for i in range(h2_dim):
        g_i = dz2[i]
        b2[i] += lr * _clip5(g_i)
        for j in range(h1_dim):
            W2[i, j] += lr * _clip5(g_i * h1[j])

    for i in range(h1_dim):
        g_i = dz1[i]
        b1[i] += lr * _clip5(g_i)
        for j in range(obs_dim):
            W1[i, j] += lr * _clip5(g_i * x[j])

    # Update ages, contribution utilities, and mature unit counts
    one_minus = 1.0 - utility_decay
    n_mature1 = 0
    for j in range(h1_dim):
        age1[j] += 1
        if age1[j] >= maturity_threshold:
            n_mature1 += 1
        out_mag = 0.0
        for i in range(h2_dim):
            out_mag += abs(W2[i, j])
        util1[j] = utility_decay * util1[j] + one_minus * abs(h1[j]) * out_mag

    n_mature2 = 0
    for j in range(h2_dim):
        age2[j] += 1
        if age2[j] >= maturity_threshold:
            n_mature2 += 1
        out_mag = 0.0
        for a in range(n_actions):
            out_mag += abs(W3[a, j])
        util2[j] = utility_decay * util2[j] + one_minus * abs(h2[j]) * out_mag

    acc_rep1 += replacement_rate * n_mature1
    acc_rep2 += replacement_rate * n_mature2
    return acc_rep1, acc_rep2


class ContinualBackpropAgent:
    """Numba-accelerated online Q-learning MLP with Continual Backprop unit replacement."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 64,
        lr: float = 0.01,
        gamma: float = 0.99,
        epsilon: float = 0.05,
        replacement_rate: float = 1e-3,
        maturity_threshold: int = 200,
        utility_decay: float = 0.99,
        seed: int = 0,
    ):
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.h1 = hidden_dim
        self.h2 = max(16, hidden_dim // 2)
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.replacement_rate = replacement_rate
        self.maturity_threshold = maturity_threshold
        self.utility_decay = utility_decay
        self.leaky = 0.01
        self.rng = np.random.default_rng(seed)

        self.W1 = np.ascontiguousarray(
            self.rng.normal(0.0, np.sqrt(2.0 / obs_dim), size=(self.h1, obs_dim)), dtype=np.float64
        )
        self.b1 = np.zeros(self.h1, dtype=np.float64)
        self.W2 = np.ascontiguousarray(
            self.rng.normal(0.0, np.sqrt(2.0 / self.h1), size=(self.h2, self.h1)), dtype=np.float64
        )
        self.b2 = np.zeros(self.h2, dtype=np.float64)
        self.W3 = np.zeros((n_actions, self.h2), dtype=np.float64)
        self.b3 = np.zeros(n_actions, dtype=np.float64)

        self.age1 = np.zeros(self.h1, dtype=np.int64)
        self.age2 = np.zeros(self.h2, dtype=np.int64)
        self.util1 = np.zeros(self.h1, dtype=np.float64)
        self.util2 = np.zeros(self.h2, dtype=np.float64)
        self.acc_rep1 = 0.0
        self.acc_rep2 = 0.0

    def reset_traces(self):
        pass

    def _forward(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        q, z1, h1, z2, h2 = _cbp_forward(
            x, self.W1, self.b1, self.W2, self.b2, self.W3, self.b3, self.leaky
        )
        return q, (x, z1, h1, z2, h2)

    def select_action(self, obs, greedy: bool = False):
        q, fwd = self._forward(obs)
        if not greedy and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, self.n_actions))
        else:
            action = int(np.argmax(q))
        return action, (q, fwd)

    def _replace_low_utility(self, W_in, b_in, W_out, ages, utils, acc_rep, in_dim):
        mature = np.where(ages >= self.maturity_threshold)[0]
        while acc_rep >= 1.0 and mature.size > 0:
            worst = mature[int(np.argmin(utils[mature]))]
            W_in[worst] = self.rng.normal(0.0, np.sqrt(2.0 / in_dim), size=in_dim)
            b_in[worst] = 0.0
            W_out[:, worst] = 0.0
            ages[worst] = 0
            utils[worst] = 0.0
            acc_rep -= 1.0
            mature = np.where(ages >= self.maturity_threshold)[0]
        return acc_rep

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
        x, z1, h1, z2, h2 = fwd

        self.acc_rep1, self.acc_rep2 = _cbp_update(
            x, z1, h1, z2, h2,
            self.W1, self.b1, self.W2, self.b2, self.W3, self.b3,
            self.age1, self.age2, self.util1, self.util2,
            action, delta, self.lr, self.leaky, self.utility_decay,
            self.maturity_threshold, self.replacement_rate, self.acc_rep1, self.acc_rep2,
        )

        if self.acc_rep1 >= 1.0:
            self.acc_rep1 = self._replace_low_utility(
                self.W1, self.b1, self.W2, self.age1, self.util1, self.acc_rep1, self.obs_dim
            )
        if self.acc_rep2 >= 1.0:
            self.acc_rep2 = self._replace_low_utility(
                self.W2, self.b2, self.W3, self.age2, self.util2, self.acc_rep2, self.h1
            )

        return abs(delta)

    def flops_per_step(self) -> int:
        fwd_macs = self.obs_dim * self.h1 + self.h1 * self.h2 + self.h2 * self.n_actions
        n_params = (
            self.W1.size + self.b1.size + self.W2.size + self.b2.size + self.W3.size + self.b3.size
        )
        util_ops = 4 * (self.h1 + self.h2)
        return int(2 * (2 * fwd_macs) + 2 * fwd_macs + 2 * n_params + util_ops)
