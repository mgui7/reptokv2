"""Frozen image LPIPS for MeanFlow's generalized denoised prediction."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.transforms import RandomResizedCrop, InterpolationMode
from torchvision.transforms.functional import resized_crop


def differentiable_decode(autoencoder, latents):
    """Use the standard SD decoder without jutils' inference-only decorator."""
    from jutils.nn.kl_autoencoder import AutoencoderKL
    if isinstance(autoencoder, AutoencoderKL):
        # Exactly AutoencoderKL.decode, including its scale/shift convention.
        # Parameters stay frozen; autograd is needed for the latent input only.
        z = latents / autoencoder.scale + autoencoder.shift
        return autoencoder.decoder(autoencoder.post_quant_conv(z))
    return autoencoder.decode(latents)


class MeanFlowLPIPS(nn.Module):
    def __init__(self, weight=0.4, max_noise=0.8, crop_size=224,
                 chunk_size=4, norm_eps=0.01, norm_p=1.0):
        super().__init__()
        import lpips

        # Loading the frozen loss must not alter model/data RNG initialization.
        with torch.random.fork_rng(devices=[]):
            self.metric = lpips.LPIPS(net='vgg', verbose=False)
        self.requires_grad_(False)
        self.eval()
        self.weight, self.max_noise = weight, max_noise
        self.crop_size, self.chunk_size = crop_size, chunk_size
        self.norm_eps, self.norm_p = norm_eps, norm_p

    def train(self, mode=True):
        return super().train(False)

    def forward(self, denoised, images, t, decoder=None):
        # Paper t=noise, whereas this repository uses t=1 at clean data.
        mask = (1 - t) < self.max_noise
        selected = denoised[mask]
        targets = images.detach()[mask]
        if len(selected) == 0:
            zero = denoised.sum() * 0
            return zero, {'train/lpips': zero.detach(),
                          'train/lpips_loss': zero.detach(),
                          'train/lpips_fraction': mask.float().mean()}
        # Apply the same spatial crop to prediction and target. Draw outside
        # checkpoint recomputation so it cannot change the augmentation.
        crop = RandomResizedCrop.get_params(images, scale=(0.8, 1.0), ratio=(0.75, 4 / 3))

        def distance(latents, target):
            # Frozen decoder parameters still allow gradients to its input.
            pred = decoder(latents) if decoder is not None else latents
            pred = resized_crop(pred, *crop, [self.crop_size] * 2,
                                interpolation=InterpolationMode.BILINEAR, antialias=True)
            target = resized_crop(target, *crop, [self.crop_size] * 2,
                                  interpolation=InterpolationMode.BILINEAR, antialias=True)
            # LPIPS expects [-1,1]; do not clamp predictions and kill gradients.
            with torch.autocast(pred.device.type, enabled=False):
                return self.metric(pred.float(), target.float()).flatten()

        values = torch.cat([
            checkpoint(distance, x, y, use_reentrant=False)
            for x, y in zip(selected.split(self.chunk_size), targets.split(self.chunk_size))
        ])
        # Official pMF applies detached adaptive weighting to LPIPS as well,
        # and averages masked-out zeros over the original batch size.
        weighted = values / (values.detach() + self.norm_eps).pow(self.norm_p)
        loss = self.weight * weighted.sum() / len(images)
        return loss, {'train/lpips': values.detach().sum() / len(images),
                      'train/lpips_loss': loss.detach(),
                      'train/lpips_fraction': mask.float().mean()}
