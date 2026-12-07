"""FD-only 1+1 post-training, using the unmodified official FD train step.

Run with torchrun; use --check-assets for a CPU-only preflight.
"""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import distributed as dist
from omegaconf import OmegaConf

from ldm.official_fd import enable_upstream, UPSTREAM
from ldm.fd_generation import JointIMFGenerator
from ldm.train_utils import setup_distributed, seed_everything, rng_state, restore_rng

MANIFEST = enable_upstream()
from train_step import get_fd_train_step
from frechet_distance.losses import load_mu_and_sigma_reference, precompute_sigma_ref_sqrt
from frechet_distance.queue import FeatureQueue
from frechet_distance.repr_models import load_repr_model, model_short_name
from frechet_distance.judges import fill_all_queues, save_fd_queue_states, load_fd_queue_states
from utils.ema_util import EMAModel
from utils.schedule_util import adjust_learning_rate


def load_config(path, overrides=()):
    path = Path(path).resolve()
    cfg = OmegaConf.load(path)
    parent = cfg.pop('base_config', None)
    if parent:
        cfg = OmegaConf.merge(load_config(path.parent / parent), cfg)
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))


def preflight(cfg):
    if not cfg.stats_dir:
        raise ValueError('stats_dir must point to the extracted official reference statistics.')
    paths = [Path(cfg.stats_dir) / name for name in cfg.fd_stats_files]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    n = len(cfg.fd_repr_models)
    for key in ('fd_repr_pool_types', 'fd_target_sizes', 'fd_repr_weights', 'fd_stats_files'):
        if len(cfg[key]) != n:
            raise ValueError(f'{key} must have {n} entries.')
    if cfg.total_steps <= 0 or not 0 <= cfg.warmup_steps < cfg.total_steps:
        raise ValueError('Require 0 <= warmup_steps < total_steps.')
    if cfg.global_batch_size < 1 or cfg.queue_size < 2 or cfg.fd_queue_fill_bsz < 1:
        raise ValueError('Invalid batch size or initialization population size.')
    if not 0 < cfg.fd_ema_beta < 1:
        raise ValueError('This official iMF FD-SIM preset requires EMA feature statistics.')
    if min(cfg.log_every, cfg.save_every, cfg.sample_every, cfg.sample_count) < 1:
        raise ValueError('Logging, saving, and sampling settings must be positive.')
    for path in paths:
        with np.load(path) as arrays:
            mu, sigma = arrays['mu'], arrays['sigma']
            if mu.ndim != 1 or sigma.shape != (len(mu), len(mu)):
                raise ValueError(f'Invalid reference shapes in {path}.')
            if not np.isfinite(mu).all() or not np.isfinite(sigma).all():
                raise ValueError(f'Non-finite reference statistics in {path}.')
            reference = json.loads((UPSTREAM / 'REFERENCE_STATS.json').read_text())['arrays']
            if path.name not in reference:
                raise ValueError(f'Unverified official reference statistics: {path.name}')
            for key in ('mu', 'sigma'):
                actual = dict(shape=list(arrays[key].shape), dtype=str(arrays[key].dtype),
                              sha256=hashlib.sha256(np.ascontiguousarray(arrays[key]).tobytes()).hexdigest())
                if actual != reference[path.name][key]:
                    raise ValueError(f'Statistics differ from the official release: {path.name}:{key}')
            print(f'Reference: {path} (dimension={len(mu)})', flush=True)
    source = Path(cfg.resume or cfg.checkpoint)
    if not source.is_file():
        raise FileNotFoundError(source)
    checkpoint = torch.load(source, map_location='cpu', weights_only=False, mmap=True)
    if cfg.resume:
        if checkpoint.get('fd_upstream_commit') != MANIFEST['commit']:
            raise ValueError('Resume FD source revision differs.')
    elif checkpoint.get('global_step') != cfg.expected_step:
        raise ValueError('Source checkpoint step does not match expected_step.')
    print(f'Checkpoint: {source}; step={checkpoint["global_step"]}', flush=True)
    print(f'Official FD source: {MANIFEST["commit"]}', flush=True)
    return paths


def build_judges(cfg, paths):
    judges = []
    for name, pool, size, weight, path in zip(cfg.fd_repr_models, cfg.fd_repr_pool_types,
                                             cfg.fd_target_sizes, cfg.fd_repr_weights, paths):
        model, dim, _, _ = load_repr_model(name, target_size=size)
        mu, sigma = load_mu_and_sigma_reference(str(path), pool_type=pool)
        if mu.shape != (dim,) or sigma.shape != (dim, dim):
            raise ValueError(f'Reference dimension does not match {name}.')
        judges.append(dict(name=model_short_name(name), model=model, feat_dim=dim,
                           pool_type=pool, weight=weight, mu_ref=mu, sigma_ref=sigma,
                           sigma_ref_sqrt=precompute_sigma_ref_sqrt(sigma) if cfg.fd_eigvalsh else None,
                           queue=FeatureQueue(size=cfg.queue_size, feat_dim=dim,
                                              online_accum=cfg.fd_online_accum,
                                              ema_beta=cfg.fd_ema_beta).cuda()))
    return judges


def save(path, model, optimizer, ema, judges, cfg, step, world):
    states = [rng_state()]
    if dist.is_initialized():
        states = [None] * world
        dist.all_gather_object(states, rng_state())
    if not dist.is_initialized() or dist.get_rank() == 0:
        payload = dict(state_dict=model.state_dict(), hyper_parameters=model.hyper_parameters,
                       optimizer=optimizer.state_dict(), ema=ema.state_dict(),
                       fd_queue_states=save_fd_queue_states(judges), rng_states=states,
                       global_step=step, config=OmegaConf.to_container(cfg, resolve=True),
                       fd_upstream_commit=MANIFEST['commit'], format_version=1)
        temporary = path.with_suffix('.tmp')
        torch.save(payload, temporary)
        temporary.replace(path)
    if dist.is_initialized():
        dist.barrier()


@torch.no_grad()
def sample_panel(model, path, seed, count, device):
    from torchvision.utils import save_image
    # Sampling diagnostics must not perturb the training RNG or mode.
    state, training = rng_state(), model.training
    try:
        seed_everything(seed)
        model.eval()
        labels = torch.arange(count, device=device) % model.num_classes
        images = model.generate(count, labels)
        save_image((images * 0.5 + 0.5).clamp(0, 1), path, nrow=4)
    finally:
        restore_rng(state)
        model.train(training)


def train(cfg, paths):
    started = time.monotonic()
    if not cfg.output_dir:
        raise ValueError('Set output_dir explicitly for this new FD post-training run.')
    device, rank, world = setup_distributed()
    if device.type != 'cuda':
        raise RuntimeError('Official FD training requires CUDA. Use --check-assets on login nodes.')
    if cfg.global_batch_size % world:
        raise ValueError('global_batch_size must be divisible by world size; no implicit accumulation.')
    if cfg.weight_decay != 0:
        raise ValueError('This preset retains official weight_decay=0.')
    out = Path(cfg.output_dir)
    if not cfg.resume and out.exists() and any(out.iterdir()):
        raise ValueError(f'Output directory is not empty: {out}; choose a new directory or resume.')
    seed_everything(cfg.seed + rank)
    # Match the official main_fd.py numerical backend settings.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    saved = None
    if cfg.resume:
        saved = torch.load(cfg.resume, map_location='cpu', weights_only=False, mmap=True)
        # A changed loss, schedule, batch size or seed is not an exact resume.
        current = OmegaConf.to_container(cfg, resolve=True)
        for key, value in saved['config'].items():
            if key not in ('resume', 'output_dir', 'checkpoint', 'stats_dir') and current[key] != value:
                raise ValueError(f'Resume configuration mismatch: {key}')
        if len(saved['rng_states']) != world:
            raise ValueError('Exact resume requires the original world size.')
        model = JointIMFGenerator(**saved['hyper_parameters'])
        model.load_state_dict(saved['state_dict'], strict=True)
    else:
        model = JointIMFGenerator.from_stage2_checkpoint(cfg.checkpoint, cfg.expected_step)
    model.to(device).train()
    # Official AdamW defaults: wd=0, betas=(.9,.95), eps=1e-8.
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)
    ema = EMAModel(model, ema_type='edm', values=list(cfg.ema_halflife_kimg),
                   batch_size=cfg.global_batch_size)
    judges = build_judges(cfg, paths)
    args = SimpleNamespace(**OmegaConf.to_container(cfg, resolve=True))
    args.batch_size = cfg.global_batch_size // world
    args.num_classes = model.num_classes
    args.input_channels, args.input_size = model.in_channels, model.input_size
    args.noise_scale, args.cfg, args.num_sampling_steps, args.compile = 1.0, 1.0, 1, False
    step = 0
    if saved is not None:
        optimizer.load_state_dict(saved['optimizer'])
        ema.load_state_dict(saved['ema'])
        if not load_fd_queue_states(judges, saved['fd_queue_states']):
            raise ValueError('Incomplete FD statistics in resume checkpoint.')
        step = saved['global_step']
        restored_rng = saved['rng_states'][rank]
    else:
        fill_all_queues(judges, model, args, tokenizer=None)
    model.train()
    # This closure contains the official loss, backward, manual gradient AVG,
    # and post-backward EMA-statistics update. Never wrap it in DDP as well.
    fd_step = get_fd_train_step(model, judges, dict(cfg=1.0, num_steps=1), args, tokenizer=None)
    if saved is not None:
        restore_rng(restored_rng)
        del saved
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, out / 'config.yaml')
        sample_panel(model, out / f'samples-{step:06d}.png', cfg.seed, cfg.sample_count, device)
    if dist.is_initialized():
        dist.barrier()
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True
    for signum in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(signum, request_stop)
    optimizer.zero_grad(set_to_none=True)
    while step < cfg.total_steps:
        lr = adjust_learning_rate(optimizer, step, args)
        loss, metrics = fd_step()
        parameters = [p for p in model.parameters() if p.requires_grad]
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip or float('inf'))
        finite = bool(torch.isfinite(grad_norm))
        if finite:
            optimizer.step()
            ema.step(model)
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if rank == 0 and (step % cfg.log_every == 0 or not finite):
            values = dict(step=step, loss=float(loss.detach()), lr=lr,
                          grad_norm=float(grad_norm), optimizer_applied=finite, **metrics)
            print(json.dumps(values), flush=True)
            with (out / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(values) + '\n')
        if rank == 0 and step % cfg.sample_every == 0:
            sample_panel(model, out / f'samples-{step:06d}.png', cfg.seed, cfg.sample_count, device)
        if cfg.get('max_time_seconds') and time.monotonic() - started >= cfg.max_time_seconds:
            stop = True
        flag = torch.tensor(int(stop), device=device)
        if dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        stop = bool(flag.item())
        if step % cfg.save_every == 0 or step == cfg.total_steps or stop:
            save(out / 'last.ckpt', model, optimizer, ema, judges, cfg, step, world)
        if stop:
            break
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/fd_imf_sim.yaml'))
    parser.add_argument('--check-assets', action='store_true')
    parser.add_argument('overrides', nargs='*', help='OmegaConf key=value overrides')
    cli = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    cfg = load_config(cli.config, cli.overrides)
    paths = preflight(cfg)
    if not cli.check_assets:
        train(cfg, paths)
