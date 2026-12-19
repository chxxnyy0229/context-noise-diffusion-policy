import torch
import torch.nn.functional as F
from einops import reduce

from diffusion_policy.policy.diffusion_unet_lowdim_context_noise_policy import DiffusionUnetLowdimContextNoisePolicy


class DiffusionUnetLowdimOcclusionPolicy(DiffusionUnetLowdimContextNoisePolicy):
    def __init__(self, *args, obs_dim, occ_rate=0.085, occ_len_min=3, occ_len_max=7, occ_burn_in=32,
                 n_block_dims=18, blind_tau=False, **kwargs):
        super().__init__(*args, obs_dim=obs_dim + 1, **kwargs)
        assert not self.obs_as_global_cond, 'occlusion policy implements the inpainting mode only'
        self.raw_obs_dim = obs_dim
        self.occ_rate, self.occ_len_min, self.occ_len_max = occ_rate, occ_len_min, occ_len_max
        self.occ_burn_in = occ_burn_in
        self.n_block_dims = n_block_dims
        self.blind_tau = blind_tau

    def _sample_visibility(self, B, To, device, g):
        remaining = torch.zeros(B, dtype=torch.long, device=device)
        cooldown = torch.zeros(B, dtype=torch.bool, device=device)
        vis = []
        for t in range(self.occ_burn_in + To):
            start = (remaining == 0) & ~cooldown & (torch.rand(B, device=device, generator=g) < self.occ_rate)
            L = torch.randint(self.occ_len_min, self.occ_len_max + 1, (B,), device=device, generator=g)
            remaining = torch.where(start, L, remaining)
            occluded = remaining > 0
            if t >= self.occ_burn_in:
                vis.append(~occluded)
            remaining = remaining - occluded.long()
            cooldown = occluded & (remaining == 0)
        return torch.stack(vis, dim=1)

    def _encode_obs(self, nobs, vis):
        nobs = nobs.clone()
        Db = self.n_block_dims
        nobs[..., :Db] = torch.where(vis[..., None], nobs[..., :Db], torch.zeros_like(nobs[..., :Db]))
        flag = vis[..., None].to(nobs.dtype) * 2 - 1
        return torch.cat([nobs, flag], dim=-1)

    def predict_action(self, obs_dict):
        assert 'past_action' not in obs_dict
        To, T, Da, Do = self.n_obs_steps, self.horizon, self.action_dim, self.raw_obs_dim
        obs = obs_dict['obs'][:, :To]
        B = obs.shape[0]
        if 'obs_mask' in obs_dict:
            vis = obs_dict['obs_mask'][:, :To, 0].bool()
        else:
            vis = torch.ones(B, To, dtype=torch.bool, device=obs.device)
        nobs = self.normalizer['obs'].normalize(obs)
        if getattr(self, 'eval_obs_noise', 0.0) > 0:
            eps = torch.randn_like(nobs)
            if not getattr(self, 'eval_noise_latest_obs', True):
                eps[:, -1] = 0
            nobs = nobs + self.eval_obs_noise * eps
        cond_obs = self._encode_obs(nobs, vis)

        cond_data = torch.zeros((B, T, Da + Do + 1), device=self.device, dtype=self.dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        cond_data[:, :To, Da:] = cond_obs
        cond_mask[:, :To, Da:] = True
        nsample = self.conditional_sample(cond_data, cond_mask, **self.kwargs)

        action_pred = self.normalizer['action'].unnormalize(nsample[..., :Da])
        start = To - 1 if self.oa_step_convention else To
        action = action_pred[:, start:start + self.n_action_steps]
        return {'action': action, 'action_pred': action_pred}

    def compute_loss(self, batch):
        assert 'valid_mask' not in batch
        nbatch = self.normalizer.normalize(batch)
        obs, action = nbatch['obs'], nbatch['action']
        B, T, _ = obs.shape
        To = self.n_obs_steps

        g = self._noise_gen
        if g is None or g.device != obs.device:
            g = self._noise_gen = torch.Generator(device=obs.device)
            g.manual_seed(torch.initial_seed() + 1_000_003)
        tau = torch.rand(B, 1, 1, device=obs.device, dtype=obs.dtype, generator=g) * self.tau_max
        noise_obs = torch.randn(obs[:, :To].shape, device=obs.device, dtype=obs.dtype, generator=g)
        if not self.noise_latest_obs:
            noise_obs[:, -1] = 0
        vis = self._sample_visibility(B, To, obs.device, g)

        cond = self._encode_obs(obs[:, :To] + tau * noise_obs, vis)
        future = torch.cat([obs[:, To:], torch.ones_like(obs[:, To:, :1])], dim=-1)
        trajectory = torch.cat([action, torch.cat([cond, future], dim=1)], dim=-1)

        global_cond = tau.view(B, 1) if self.condition_on_tau else None
        if self.blind_tau and global_cond is not None:
            global_cond = torch.zeros_like(global_cond)
        condition_mask = self.mask_generator(trajectory.shape)

        noise = torch.randn(trajectory.shape, device=trajectory.device)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (B,),
                                  device=trajectory.device).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = trajectory[condition_mask]
        pred = self.model(noisy_trajectory, timesteps, local_cond=None, global_cond=global_cond)

        target = noise if self.noise_scheduler.config.prediction_type == 'epsilon' else trajectory
        loss = F.mse_loss(pred, target, reduction='none') * loss_mask.type(pred.dtype)
        return reduce(loss, 'b ... -> b (...)', 'mean').mean()
