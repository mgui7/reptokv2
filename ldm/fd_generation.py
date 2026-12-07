"""Differentiable 1+1 iMF generator for image-distribution post-training."""
import inspect
import math

import torch
from torch import nn
from jutils import instantiate_from_config

from ldm.codec import plain
from ldm.generation import TokenImprovedMeanFlow
from ldm.imf import ImprovedMeanFlow


class JointIMFGenerator(nn.Module):
    def __init__(self, token_flow_cfg, image_flow_cfg, first_stage_cfg):
        super().__init__()
        self.hyper_parameters = plain(dict(token_flow_cfg=token_flow_cfg,
                                           image_flow_cfg=image_flow_cfg,
                                           first_stage_cfg=first_stage_cfg))
        self.token_flow = instantiate_from_config(token_flow_cfg)
        self.image_flow = instantiate_from_config(image_flow_cfg)
        if not isinstance(self.token_flow, TokenImprovedMeanFlow):
            raise TypeError('FD 1+1 requires TokenImprovedMeanFlow.')
        if type(self.image_flow) is not ImprovedMeanFlow:
            raise TypeError('FD 1+1 requires ImprovedMeanFlow image decoding.')
        if first_stage_cfg is None:
            raise ValueError('This adapter requires the checkpoint SD VAE.')
        self.vae = instantiate_from_config(first_stage_cfg).eval().requires_grad_(False)
        net = self.token_flow.net
        self.token_shape = (net.num_channels, net.in_channels)
        if self.token_shape[0] != 1:
            raise ValueError('Expected a one-token generator.')
        image_net = image_flow_cfg['params']['net_cfg']['params']
        self.image_shape = (image_net['in_channels'], image_net['input_size'], image_net['input_size'])
        self.num_classes = net.y_embedder.num_classes
        # Official train step samples NCHW noise; reshape these same iid scalars
        # into the one-token input. Image noise is sampled independently below.
        self.in_channels = math.prod(self.token_shape)
        self.input_size = 1

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        return self

    def forward(self, token_noise, labels, image_noise=None):
        b = len(labels)
        z = token_noise.reshape(b, *self.token_shape)
        t = torch.zeros(b, device=z.device, dtype=z.dtype)
        tokens = self.predict_tokens(z, labels, t)
        return self.decode_tokens(tokens, image_noise)

    def predict_tokens(self, state, labels, start):
        """One native-time interval from a supplied token state to data."""
        end = torch.ones_like(start)
        return state + (1 - start).reshape(-1, 1, 1) * self.token_flow(
            state, start, end, y=labels, cfg_scale=1.0,
            force_drop_ids=torch.zeros_like(labels))

    def decode_tokens(self, tokens, image_noise=None):
        b = len(tokens)
        if image_noise is None:
            image_noise = torch.randn((b, *self.image_shape), device=tokens.device, dtype=tokens.dtype)
        if tuple(image_noise.shape) != (b, *self.image_shape):
            raise ValueError('Incorrect image-noise shape.')
        t = torch.zeros(b, device=tokens.device, dtype=tokens.dtype)
        s = torch.ones_like(t)
        latent = image_noise + self.image_flow(image_noise, t, s, concat_tokens=tokens)
        # jutils SD VAE decode is decorated with no_grad. Call its original
        # implementation, retaining scale/shift and all frozen VAE operations.
        decode = inspect.unwrap(type(self.vae).decode)
        return decode(self.vae, latent)

    def sample_images_with_grad(self, z, y, sampling_args=None):
        opts = sampling_args or {}
        if opts.get('cfg', 1.0) != 1.0 or opts.get('num_steps', 1) != 1:
            raise ValueError('This adapter preserves checkpoint CFG=1 and 1+1 sampling.')
        return self(z, y)

    @torch.no_grad()
    def generate(self, n_samples, labels, cfg=1.0, args=None, verbose=False):
        if n_samples != len(labels) or cfg != 1.0:
            raise ValueError('Expected matching labels and CFG=1.')
        z = torch.randn(n_samples, *self.token_shape, device=labels.device)
        return self(z, labels)

    @classmethod
    def from_stage2_checkpoint(cls, path, expected_step=100000):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        if checkpoint.get('global_step') != expected_step:
            raise ValueError(f'Expected stage-2 step {expected_step}, got {checkpoint.get("global_step")}.')
        hp = checkpoint['hyper_parameters']
        if hp['ema_rate'] != 0:
            raise ValueError('Source has generator EMA; explicit weight selection is required.')
        if hp['decoder_steps'] != 1 or hp['sample_kwargs'].get('num_steps') != 1:
            raise ValueError('Source checkpoint is not configured for 1+1 generation.')
        if hp['sample_kwargs'].get('cfg_scale', 1.0) != 1.0:
            raise ValueError('Source checkpoint does not use CFG=1.')
        codec = hp['codec_config']
        model = cls(hp['flow_cfg'], codec['flow_cfg'], codec['first_stage_cfg'])
        state = checkpoint['state_dict']
        for module, prefix in ((model.token_flow, 'model.'),
                               (model.image_flow, 'codec.flow.'),
                               (model.vae, 'codec.first_stage.')):
            module.load_state_dict({k[len(prefix):]: v for k, v in state.items()
                                    if k.startswith(prefix)}, strict=True)
        return model

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        checkpoint = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        model = cls(**checkpoint['hyper_parameters'])
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        return model.to(device).eval()
