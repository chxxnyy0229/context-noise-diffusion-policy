import torch
import torch.nn.functional as F
from einops import reduce

from diffusion_policy.policy.diffusion_unet_lowdim_policy import DiffusionUnetLowdimPolicy


class DiffusionUnetLowdimContextNoisePolicy(DiffusionUnetLowdimPolicy):
    def __init__(self, *args, tau_max=0.1, condition_on_tau=True, eval_tau=0.0,
                 noise_latest_obs=True, eval_obs_noise=0.0, eval_noise_latest_obs=True, **kwargs):
        super().__init__(*args, **kwargs)
        assert not self.obs_as_local_cond, 'local-cond mode not supported'
        self.tau_max = tau_max
        self.condition_on_tau = condition_on_tau
        self.eval_tau = eval_tau
        self.noise_latest_obs = noise_latest_obs
        self.eval_obs_noise = eval_obs_noise
        self.eval_noise_latest_obs = eval_noise_latest_obs
        self._noise_gen = None

    def _tau_cond(self, B, value, device, dtype):
        return torch.full((B, 1), float(value), device=device, dtype=dtype)

    def conditional_sample(self, condition_data, condition_mask, local_cond=None, global_cond=None,
                           generator=None, **kwargs):
        if self.condition_on_tau:
            B = condition_data.shape[0]
            tau = self._tau_cond(B, self.eval_tau, condition_data.device, condition_data.dtype)
            global_cond = tau if global_cond is None else torch.cat([global_cond, tau], dim=-1)
        return super().conditional_sample(condition_data, condition_mask, local_cond=local_cond,
                                          global_cond=global_cond, generator=generator, **kwargs)

    def predict_action(self, obs_dict):
        if getattr(self, 'eval_obs_noise', 0.0) > 0:
            norm = self.normalizer['obs']
            nobs = norm.normalize(obs_dict['obs'])
            eps = torch.randn_like(nobs)
            if not getattr(self, 'eval_noise_latest_obs', True):
                eps[:, -1] = 0
            nobs = nobs + self.eval_obs_noise * eps
            obs_dict = dict(obs_dict, obs=norm.unnormalize(nobs))
        return super().predict_action(obs_dict)

    def compute_loss(self, batch):
        assert 'valid_mask' not in batch
        nbatch = self.normalizer.normalize(batch)
        obs, action = nbatch['obs'], nbatch['action']
        B, To = obs.shape[0], self.n_obs_steps

        g = self._noise_gen
        if g is None or g.device != obs.device:
            g = self._noise_gen = torch.Generator(device=obs.device)
            g.manual_seed(torch.initial_seed() + 1_000_003)
        tau = torch.rand(B, 1, 1, device=obs.device, dtype=obs.dtype, generator=g) * self.tau_max
        noise_obs = torch.randn(obs[:, :To].shape, device=obs.device, dtype=obs.dtype, generator=g)
        if not self.noise_latest_obs:
            noise_obs[:, -1] = 0
        obs = obs.clone()
        obs[:, :To] = obs[:, :To] + tau * noise_obs

        global_cond = None
        trajectory = action
        if self.obs_as_global_cond:
            global_cond = obs[:, :To].reshape(B, -1)
            if self.pred_action_steps_only:
                start = To - 1 if self.oa_step_convention else To
                trajectory = action[:, start:start + self.n_action_steps]
        else:
            trajectory = torch.cat([action, obs], dim=-1)
        if self.condition_on_tau:
            tau_c = tau.view(B, 1)
            global_cond = tau_c if global_cond is None else torch.cat([global_cond, tau_c], dim=-1)

        if self.pred_action_steps_only:
            condition_mask = torch.zeros_like(trajectory, dtype=torch.bool)
        else:
            condition_mask = self.mask_generator(trajectory.shape)

        noise = torch.randn(trajectory.shape, device=trajectory.device)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,),
                                  device=trajectory.device).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = trajectory[condition_mask]
        pred = self.model(noisy_trajectory, timesteps, local_cond=None, global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type
        target = noise if pred_type == 'epsilon' else trajectory
        loss = F.mse_loss(pred, target, reduction='none') * loss_mask.type(pred.dtype)
        return reduce(loss, 'b ... -> b (...)', 'mean').mean()
