import numpy as np
import gymnasium as gym


class InvertedControlEnv:
    """Gymnasium wrapper that flips discrete control actions after `invert_step`."""

    def __init__(self, env_name: str = "CartPole-v1", invert_step: int = 15000, seed: int = 0):
        self.env_name = env_name
        self.invert_step = invert_step
        self.env = gym.make(env_name)
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.n_actions = int(self.env.action_space.n)
        self.total_steps = 0
        self.inverted = False
        self._seed = seed

        if env_name == "CartPole-v1":
            self._scale = np.array([2.4, 3.0, 0.21, 3.0], dtype=np.float64)
        else:
            self._scale = np.ones(self.obs_dim, dtype=np.float64)

    def _normalize(self, obs):
        return np.clip(np.asarray(obs, dtype=np.float64) / self._scale, -3.0, 3.0)

    def reset(self, seed=None):
        if seed is not None:
            self._seed = seed
            self.total_steps = 0
            self.inverted = False
            obs, info = self.env.reset(seed=int(seed))
        else:
            obs, info = self.env.reset()
        info["inverted"] = self.inverted
        return self._normalize(obs), info

    def step(self, action: int):
        self.total_steps += 1
        if self.total_steps >= self.invert_step:
            self.inverted = True

        exec_action = (self.n_actions - 1) - int(action) if self.inverted else int(action)
        obs, reward, terminated, truncated, info = self.env.step(exec_action)
        done = bool(terminated or truncated)
        info["inverted"] = self.inverted
        return self._normalize(obs), float(reward), done, truncated, info

    def close(self):
        self.env.close()
