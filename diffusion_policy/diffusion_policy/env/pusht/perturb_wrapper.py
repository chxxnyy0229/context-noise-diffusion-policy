import gym
import numpy as np


class PerturbWrapper(gym.Wrapper):
    def __init__(self, env, obs_sigma=0.0, act_sigma=0.0, seed_offset=7_000_000,
                 occ_rate=0.0, occ_len_min=3, occ_len_max=7, n_block_dims=18):
        super().__init__(env)
        self.obs_sigma, self.act_sigma, self.seed_offset = obs_sigma, act_sigma, seed_offset
        self.occ_rate, self.occ_len_min, self.occ_len_max = occ_rate, occ_len_min, occ_len_max
        self.n_block_dims = n_block_dims
        self.rng = np.random.default_rng(seed_offset)
        self.occ_rng = np.random.default_rng(seed_offset + 50_000_000)
        self.occ_remaining, self.occ_cooldown = 0, False

    def seed(self, seed=None):
        s = 0 if seed is None else seed
        self.rng = np.random.default_rng(self.seed_offset + s)
        self.occ_rng = np.random.default_rng(self.seed_offset + 50_000_000 + s)
        return self.env.seed(seed)

    def _noisy(self, obs):
        Do = obs.shape[-1] // 2
        if self.obs_sigma > 0:
            eps = self.rng.standard_normal(obs.shape)
            obs = obs.copy()
            obs[:Do] = obs[:Do] + self.obs_sigma * eps[:Do]
        if self.occ_rate > 0:
            if self.occ_remaining == 0 and not self.occ_cooldown and self.occ_rng.random() < self.occ_rate:
                self.occ_remaining = int(self.occ_rng.integers(self.occ_len_min, self.occ_len_max + 1))
            self.occ_cooldown = False
            if self.occ_remaining > 0:
                obs = obs.copy()
                obs[:self.n_block_dims] = 0
                obs[Do:Do + self.n_block_dims] = 0
                self.occ_remaining -= 1
                self.occ_cooldown = self.occ_remaining == 0
        return obs

    def reset(self, **kwargs):
        self.occ_remaining, self.occ_cooldown = 0, False
        return self._noisy(self.env.reset(**kwargs))

    def step(self, action):
        if self.act_sigma > 0:
            action = action + self.act_sigma * self.rng.standard_normal(np.shape(action))
        obs, reward, done, info = self.env.step(action)
        return self._noisy(obs), reward, done, info
