"""Unmodified get_fd_train_step from upstream main_fd.py; imports only are scoped."""
import logging
import time
import torch
from frechet_distance.losses import compute_frechet_distance_loss, diff_all_gather
from frechet_distance.judges import extract_judge_features
logger = logging.getLogger("FD_loss")

def get_fd_train_step(model_wo_ddp, judges, sampling_args, args, tokenizer=None):
    fid_norm_eps = args.fd_fid_norm_eps
    batch_size = args.batch_size
    num_classes = args.num_classes
    input_shape = (args.input_channels, args.input_size, args.input_size)

    def fd_train_step():
        z = torch.randn(batch_size, *input_shape, device="cuda") * args.noise_scale
        y = torch.randint(0, num_classes, (batch_size,), device="cuda")
        sampled = model_wo_ddp.sample_images_with_grad(z, y, sampling_args=sampling_args)

        if tokenizer is not None:
            sampled = tokenizer.decode(tokenizer.denormalize_z(sampled))
        sampled = sampled * 0.5 + 0.5  # [-1,1] -> [0,1]

        loss = torch.tensor(0.0, device="cuda")
        loss_dict = {}

        all_new_feats = []
        for judge in judges:
            feats = extract_judge_features(judge, sampled)
            new_feats = diff_all_gather(feats)
            all_new_feats.append(new_feats)

        for i, judge in enumerate(judges):
            new_feats = all_new_feats[i]

            _ns_kwargs = dict(sigma_ref_sqrt=judge.get("sigma_ref_sqrt"))
            if judge["queue"].online_accum or judge["queue"].ema_stats:
                mu, sigma = judge["queue"].build_feats_stats(new_feats)
                fid = compute_frechet_distance_loss(judge["mu_ref"], judge["sigma_ref"],
                                                    mu=mu, sigma=sigma,
                                                    **_ns_kwargs)
            else:
                all_feats = judge["queue"].build_feats_snapshot(new_feats)
                fid = compute_frechet_distance_loss(judge["mu_ref"], judge["sigma_ref"],
                                                    all_feats=all_feats,
                                                    **_ns_kwargs)
            fid_loss = fid / (fid.detach() + fid_norm_eps)
            loss = loss + judge["weight"] * fid_loss
            loss_dict[f"fid_{judge['name']}"] = float(fid.detach())

        loss.backward(create_graph=False)

        if torch.distributed.is_initialized():
            for p in model_wo_ddp.parameters():
                if p.grad is not None:
                    torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.AVG)

        for i, judge in enumerate(judges):
            judge["queue"].enqueue(all_new_feats[i].detach())

        return loss, loss_dict

    if args.compile:
        from utils.runtime_util import _warmup
        logger.info("[Compilation] Compiling fd_train_step ...")
        t0 = time.perf_counter()
        fd_train_step = torch.compile(fd_train_step)
        _warmup(lambda: fd_train_step(), n=2)
        logger.info(f"[Compilation] fd_train_step compiled in {time.perf_counter() - t0:.2f}s")

    return fd_train_step
