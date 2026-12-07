"""Encoder paths and reconstruction gradients around the unchanged official FD step."""
import math
import statistics

import torch
from torch import nn, distributed as dist
from jutils import instantiate_from_config

from ldm.codec import plain
from ldm.fd_generation import JointIMFGenerator


class EncoderJointIMF(JointIMFGenerator):
    def __init__(self, token_flow_cfg, image_flow_cfg, first_stage_cfg, tokenizer_cfg):
        super().__init__(token_flow_cfg, image_flow_cfg, first_stage_cfg)
        tokenizer_cfg = plain(tokenizer_cfg)
        tokenizer_cfg['params']['encoder']['params']['trainable_layers'] = 'all'
        self.tokenizer = instantiate_from_config(tokenizer_cfg)
        self.tokenizer.requires_grad_(True)
        # DINO's mask token is never used by the unmasked image forward.
        encoder = self.tokenizer.encoder
        if hasattr(encoder, 'model') and hasattr(encoder.model.embeddings, 'mask_token'):
            encoder.model.embeddings.mask_token.requires_grad_(False)
        self.hyper_parameters['tokenizer_cfg'] = tokenizer_cfg

    def encode(self, images):
        return self.tokenizer(images)['proj_token']

    def reconstruct(self, images, image_noise=None):
        return self.decode_tokens(self.encode(images), image_noise)

    def partial_generate(self, images, labels, token_noise, start, image_noise=None):
        if start.shape != (len(images),) or not bool(((start >= 0) & (start <= 1)).all()):
            raise ValueError('Expected one s in [0,1] per image.')
        encoded = self.encode(images)  # intentionally no detach
        noise = token_noise.reshape_as(encoded)
        s = start.reshape(-1, 1, 1)
        state = (1 - s) * noise + s * encoded
        return self.decode_tokens(self.predict_tokens(state, labels, start), image_noise)

    @classmethod
    def from_stage2_checkpoint(cls, path, expected_step=100000):
        # Base loader performs all checkpoint step/sampler/CFG checks.
        base = JointIMFGenerator.from_stage2_checkpoint(path, expected_step)
        saved = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        cfg = saved['hyper_parameters']['codec_config']['tokenizer_cfg']
        # Construct only the new encoder, retaining the already loaded G/D/VAE.
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.token_flow, model.image_flow, model.vae = base.token_flow, base.image_flow, base.vae
        for name in ('token_shape', 'image_shape', 'num_classes', 'in_channels', 'input_size'):
            setattr(model, name, getattr(base, name))
        model.hyper_parameters = plain(base.hyper_parameters)
        cfg = plain(cfg)
        cfg['params']['encoder']['params']['trainable_layers'] = 'all'
        model.tokenizer = instantiate_from_config(cfg).requires_grad_(True)
        encoder = model.tokenizer.encoder
        if hasattr(encoder, 'model') and hasattr(encoder.model.embeddings, 'mask_token'):
            encoder.model.embeddings.mask_token.requires_grad_(False)
        prefix = 'codec.tokenizer.'
        model.tokenizer.load_state_dict({k[len(prefix):]: v for k, v in saved['state_dict'].items()
                                         if k.startswith(prefix)}, strict=True)
        model.hyper_parameters['tokenizer_cfg'] = cfg
        return model


def sample_start(batch_size, device, pure_noise_probability, generator=None):
    if pure_noise_probability is None or not 0 <= pure_noise_probability <= 1:
        raise ValueError('Choose an explicit pure_noise_probability in [0,1].')
    s = torch.rand(batch_size, device=device, generator=generator)
    if pure_noise_probability:
        pure = torch.rand(batch_size, device=device, generator=generator) < pure_noise_probability
        s = torch.where(pure, torch.zeros_like(s), s)
    return s


class PartialTrainingPath(nn.Module):
    """Generator adapter for the unmodified official FD closure/queue fill.

    That closure draws independent class labels. For encoded-image training the
    correct labels must instead come from the SAME real-image batch. The unused
    labels are discarded explicitly here; pure-noise deployment uses model.generate.
    """
    def __init__(self, model, batch_stream, pure_noise_probability):
        super().__init__()
        self.model, self.batch_stream = model, batch_stream
        self.pure_noise_probability = pure_noise_probability
        self.last_sampling_metrics = {}

    def sample_images_with_grad(self, z, y, sampling_args=None):
        batch = self.batch_stream.take(len(z))
        s = sample_start(len(z), z.device, self.pure_noise_probability)
        self.last_sampling_metrics = {'s_mean': float(s.mean()), 's_zero_fraction': float((s == 0).float().mean())}
        return self.model.partial_generate(batch['image'], batch['label'].long(), z, s)

    @torch.no_grad()
    def generate(self, n_samples, labels, cfg=1.0, args=None, verbose=False):
        if cfg != 1.0:
            raise ValueError('Only CFG=1 is supported.')
        z = torch.randn(n_samples, *self.model.token_shape, device=labels.device)
        return self.sample_images_with_grad(z, labels)


class ReconstructionLoss(nn.Module):
    def __init__(self, kind='l1', lpips_weight=0.1):
        super().__init__()
        if kind not in ('l1', 'mse') or lpips_weight < 0:
            raise ValueError('Invalid reconstruction definition.')
        self.kind, self.lpips_weight = kind, lpips_weight
        self.perceptual = None
        if lpips_weight:
            import lpips
            self.perceptual = lpips.LPIPS(net='vgg', verbose=False).eval().requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    def forward(self, prediction, target):
        error = prediction.float() - target.detach().float()
        pixel = error.abs().mean() if self.kind == 'l1' else error.square().mean()
        perceptual = (self.perceptual(prediction.float(), target.detach().float()).mean()
                      if self.perceptual is not None else pixel.new_zeros(()))
        # Full RGB images in [-1,1], no extra crop/clamp or adaptive normalization.
        return pixel + self.lpips_weight * perceptual, {
            'recon_pixel': float(pixel.detach()), 'recon_lpips': float(perceptual.detach())}


def average_gradients(parameters):
    if dist.is_available() and dist.is_initialized():
        for p in parameters:
            if p.grad is not None:
                # SUM/world is mathematically the official AVG and also permits
                # CPU/Gloo tests of the added reconstruction branch.
                dist.all_reduce(p.grad)
                p.grad.div_(dist.get_world_size())


def gradient_norm(grads):
    values = [g.detach().float().norm() for g in grads if g is not None]
    return float(torch.stack(values).norm()) if values else 0.0


class ReconstructionStep:
    def __init__(self, model, official_fd_step, batch_stream, criterion, batch_size,
                 recon_lambda=None):
        self.model, self.fd_step, self.batch_stream = model, official_fd_step, batch_stream
        self.criterion, self.batch_size, self.recon_lambda = criterion, batch_size, recon_lambda
        self.decoder_params = [p for p in model.image_flow.parameters() if p.requires_grad]
        self.encoder_params = [p for p in model.tokenizer.parameters() if p.requires_grad]
        self.calibration = []
        self.calibration_source = None

    def components(self):
        self.model.zero_grad(set_to_none=True)
        fd_loss, metrics = self.fd_step()  # FD gradients already globally AVG-reduced
        fd_grads = [p.grad for p in self.decoder_params]
        for p in self.decoder_params:
            p.grad = None
        # G's FD gradients remain untouched. Recon has no path through G.
        batch = self.batch_stream.take(self.batch_size)
        recon_loss, rec_metrics = self.criterion(self.model.reconstruct(batch['image']), batch['image'])
        recon_loss.backward()
        average_gradients(self.encoder_params + self.decoder_params)
        fd_norm = gradient_norm(fd_grads)
        rec_norm = gradient_norm([p.grad for p in self.decoder_params])
        return fd_loss, recon_loss, {**metrics, **rec_metrics,
                'decoder_fd_grad_norm': fd_norm, 'decoder_recon_grad_norm': rec_norm}, fd_grads

    def calibrate(self, judges, batches=8, target_ratio=0.25):
        if self.recon_lambda is not None:
            raise RuntimeError('Lambda is already fixed; refusing recalibration.')
        if batches < 1 or target_ratio <= 0:
            raise ValueError('Invalid calibration settings.')
        history = [{k: v.detach().clone() for k, v in j['queue'].state_dict().items()} for j in judges]
        try:
            ratios = []
            for i in range(batches):
                _, _, metrics, _ = self.components()
                a, b = metrics['decoder_fd_grad_norm'], metrics['decoder_recon_grad_norm']
                if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
                    raise RuntimeError(f'Cannot calibrate lambda with gradient norms FD={a}, recon={b}.')
                ratios.append(a / b)
                self.calibration.append(dict(batch=i, fd_norm=a, recon_norm=b, ratio=a / b))
            self.recon_lambda = target_ratio * statistics.median(ratios)
        finally:
            for j, state in zip(judges, history):
                j['queue'].load_state_dict(state)
            self.model.zero_grad(set_to_none=True)
        return self.recon_lambda

    def __call__(self):
        if self.recon_lambda is None or not math.isfinite(self.recon_lambda) or self.recon_lambda <= 0:
            raise RuntimeError('A positive fixed reconstruction lambda is required.')
        fd_loss, recon_loss, metrics, fd_grads = self.components()
        weight = self.recon_lambda
        for p in self.encoder_params:
            if p.grad is not None:
                p.grad.mul_(weight)
        for p, fd_grad in zip(self.decoder_params, fd_grads):
            if p.grad is not None:
                p.grad.mul_(weight)
                if fd_grad is not None:
                    p.grad.add_(fd_grad)
            elif fd_grad is not None:
                p.grad = fd_grad
        metrics.update(recon_lambda=weight, recon_loss=float(recon_loss.detach()),
                       weighted_recon=float(weight * recon_loss.detach()),
                       decoder_recon_to_fd=weight * metrics['decoder_recon_grad_norm'] /
                       max(metrics['decoder_fd_grad_norm'], 1e-30))
        return fd_loss.detach() + weight * recon_loss.detach(), metrics

    def state_dict(self):
        return dict(recon_lambda=self.recon_lambda, calibration=self.calibration,
                    calibration_source=self.calibration_source)

    def load_state_dict(self, state):
        value = state['recon_lambda']
        if value is None or not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid saved reconstruction lambda.')
        self.recon_lambda, self.calibration = value, state['calibration']
        self.calibration_source = state.get('calibration_source')
