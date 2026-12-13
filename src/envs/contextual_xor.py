import numpy as np


class ContextualXOREnv:
    """Non-stationary Contextual XOR with periodic rule switches."""

    def __init__(
        self,
        rule_switch_interval: int = 1000,
        episode_len: int = 100,
        noise_std: float = 0.05,
        seed: int = 0,
    ):
        self.obs_dim = 4
        self.n_actions = 2
        self.rule_switch_interval = rule_switch_interval
        self.episode_len = episode_len
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)
        self.total_steps = 0
        self.ep_steps = 0
        self.flipped = False
        self._current_bits = (0, 0)

    def _sample_obs(self):
        b1 = int(self.rng.integers(0, 2))
        b2 = int(self.rng.integers(0, 2))
        ctx = int(self.rng.integers(0, 2))
        self._current_bits = (b1, b2)

        x1 = 1.0 if b1 == 1 else -1.0
        x2 = 1.0 if b2 == 1 else -1.0
        c1 = 1.0 if ctx == 1 else -1.0
        c2 = -c1
        obs = np.array([x1, x2, c1, c2], dtype=np.float64)
        obs += self.rng.normal(0.0, self.noise_std, size=self.obs_dim)
        return obs

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.total_steps = 0
            self.flipped = False
        self.ep_steps = 0
        return self._sample_obs(), {"flipped": self.flipped}

    def step(self, action: int):
        b1, b2 = self._current_bits
        target = b1 ^ b2
        if self.flipped:
            target = 1 - target

        reward = 1.0 if int(action) == target else -1.0
        self.total_steps += 1
        self.ep_steps += 1

        if self.total_steps % self.rule_switch_interval == 0:
            self.flipped = not self.flipped

        done = self.ep_steps >= self.episode_len
        next_obs = self._sample_obs()
        return next_obs, reward, done, False, {"flipped": self.flipped, "correct": int(action) == target}


class FeatureDriftXOREnv:
    """XOR with 67% uniform distractor noise (2 signal + 4 distractor dims) and feature drift."""

    def __init__(
        self,
        rule_switch_interval: int = 1000,
        drift_interval: int = 1500,
        episode_len: int = 100,
        n_distractors: int = 4,
        seed: int = 0,
    ):
        self.n_distractors = n_distractors
        self.obs_dim = 2 + n_distractors
        self.n_actions = 2
        self.rule_switch_interval = rule_switch_interval
        self.drift_interval = drift_interval
        self.episode_len = episode_len
        self.rng = np.random.default_rng(seed)
        self.total_steps = 0
        self.ep_steps = 0
        self.flipped = False
        self.perm = np.arange(self.obs_dim)
        self._current_bits = (0, 0)

    def _sample_obs(self):
        b1 = int(self.rng.integers(0, 2))
        b2 = int(self.rng.integers(0, 2))
        self._current_bits = (b1, b2)

        raw = np.empty(self.obs_dim, dtype=np.float64)
        raw[0] = 1.0 if b1 == 1 else -1.0
        raw[1] = 1.0 if b2 == 1 else -1.0
        raw[2:] = self.rng.uniform(-1.0, 1.0, size=self.n_distractors)
        return raw[self.perm]

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.total_steps = 0
            self.flipped = False
            self.perm = np.arange(self.obs_dim)
        self.ep_steps = 0
        return self._sample_obs(), {"flipped": self.flipped}

    def step(self, action: int):
        b1, b2 = self._current_bits
        target = b1 ^ b2
        if self.flipped:
            target = 1 - target

        reward = 1.0 if int(action) == target else -1.0
        self.total_steps += 1
        self.ep_steps += 1

        if self.total_steps % self.rule_switch_interval == 0:
            self.flipped = not self.flipped
        if self.total_steps % self.drift_interval == 0:
            self.perm = self.rng.permutation(self.obs_dim)

        done = self.ep_steps >= self.episode_len
        next_obs = self._sample_obs()
        return next_obs, reward, done, False, {"flipped": self.flipped, "correct": int(action) == target}
