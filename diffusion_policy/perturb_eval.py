import json
import os
import pathlib
import time

import click
import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

RUNNER = 'diffusion_policy.env_runner.pusht_keypoints_perturb_runner.PushTKeypointsPerturbRunner'


def load_policy(checkpoint, device, tau=None, eval_obs_noise=0.0, noise_latest=True):
    payload = torch.load(open(checkpoint, 'rb'), pickle_module=dill)
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=None)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    if tau is not None and hasattr(policy, 'eval_tau'):
        policy.eval_tau = tau
    if eval_obs_noise > 0:
        assert hasattr(policy, 'eval_obs_noise'), 'HINT eval needs the context-noise policy class'
        policy.eval_obs_noise = eval_obs_noise
        policy.eval_noise_latest_obs = noise_latest
    return cfg, policy.to(device).eval()


@click.command()
@click.option('-c', '--checkpoint', required=True)
@click.option('-o', '--output_dir', required=True)
@click.option('-d', '--device', default='cuda:0')
@click.option('--obs_sigma', type=float, multiple=True, default=[0.0])
@click.option('--act_sigma', type=float, multiple=True, default=[0.0])
@click.option('--n_test', type=int, default=50)
@click.option('--test_start_seed', type=int, default=100000)
@click.option('--n_envs', type=int, default=50)
@click.option('--eval_obs_noise', type=float, default=0.0, help='HINT: policy-side obs noise std (normalized)')
@click.option('--eval_tau', type=float, default=None, help='tau fed to a tau-conditioned policy (default: its eval_tau=0)')
@click.option('--past_only', is_flag=True, help='apply eval_obs_noise to past obs only, latest obs clean')
@click.option('--occ_rate', type=float, default=0.0, help='block occlusion start prob per step (0 = off)')
@click.option('--occ_len_min', type=int, default=3)
@click.option('--occ_len_max', type=int, default=7)
@click.option('--tag', default='', help='suffix for result keys, e.g. _hint0.05_tau0.05')
@click.option('--n_test_vis', type=int, default=0,
              help='record videos of the first n test episodes (rendering does not touch the torch RNG)')
def main(checkpoint, output_dir, device, obs_sigma, act_sigma, n_test, test_start_seed, n_envs, eval_obs_noise,
         eval_tau, past_only, occ_rate, occ_len_min, occ_len_max, tag, n_test_vis):
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    cfg, policy = load_policy(checkpoint, torch.device(device), tau=eval_tau, eval_obs_noise=eval_obs_noise,
                              noise_latest=not past_only)
    runner_cfg = OmegaConf.to_container(cfg.task.env_runner, resolve=True)
    runner_cfg.update(_target_=RUNNER, n_train=0, n_train_vis=0, n_test=n_test, n_test_vis=n_test_vis,
                      test_start_seed=test_start_seed, n_envs=min(n_envs, n_test))

    out_path = os.path.join(output_dir, 'results.json')
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for os_ in obs_sigma:
        for as_ in act_sigma:
            key = f'obs{os_:g}_act{as_:g}' + (f'_occ{occ_rate:g}' if occ_rate > 0 else '') + tag
            if key in results:
                continue
            runner = hydra.utils.instantiate(runner_cfg, output_dir=output_dir,
                                             obs_sigma=os_, act_sigma=as_,
                                             occ_rate=occ_rate, occ_len_min=occ_len_min, occ_len_max=occ_len_max)
            torch.manual_seed(0)
            t0 = time.time()
            log = runner.run(policy)
            seeds = sorted(k for k in log if k.startswith('test/sim_max_reward_'))
            scores = [float(log[k]) for k in seeds]
            results[key] = dict(obs_sigma=os_, act_sigma=as_, mean_score=float(np.mean(scores)),
                                std=float(np.std(scores)), n=len(scores), seconds=time.time() - t0,
                                per_seed={k.rsplit('_', 1)[1]: v for k, v in zip(seeds, scores)})
            print(f'{key}: mean_score={results[key]["mean_score"]:.3f} '
                  f'(std {results[key]["std"]:.3f}, n={len(scores)}, {results[key]["seconds"]:.0f}s)', flush=True)
            json.dump(results, open(out_path, 'w'), indent=1)
            videos = {k.rsplit('_', 1)[1]: os.path.relpath(v._path, output_dir)
                      for k, v in log.items() if k.startswith('test/sim_video_')}
            if videos:
                json.dump(videos, open(os.path.join(output_dir, f'videos{key}.json'), 'w'), indent=1)
            runner.env.close()


if __name__ == '__main__':
    main()
