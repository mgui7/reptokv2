"""Real-image batches and fixed-batch diagnostics for encoder FD variants."""
import torch
from pathlib import Path


class ImageBatchStream:
    def __init__(self, loader, device):
        self.iterator, self.device = iter(loader), device
        self.pending = None
        self.samples_seen = 0

    def take(self, count):
        images, labels, remaining = [], [], count
        while remaining:
            if self.pending is None:
                batch = next(self.iterator)
                self.pending = dict(image=torch.as_tensor(batch['image']),
                                    label=torch.as_tensor(batch['label']).long())
                if len(self.pending['image']) != len(self.pending['label']):
                    raise ValueError('Real image/label lengths differ.')
            n = min(remaining, len(self.pending['image']))
            if not n:
                raise ValueError('Empty image batch.')
            images.append(self.pending['image'][:n])
            labels.append(self.pending['label'][:n])
            self.pending = {k: v[n:] for k, v in self.pending.items()} if n < len(self.pending['image']) else None
            remaining -= n
        self.samples_seen += count
        return dict(image=torch.cat(images).to(self.device), label=torch.cat(labels).to(self.device))


@torch.no_grad()
def encoder_diagnostics(model, batch, seed=123):
    """Fixed real validation batch; never updates training FD history."""
    from ldm.train_utils import rng_state, restore_rng, seed_everything
    previous, training = rng_state(), model.training
    try:
        seed_everything(seed)
        model.eval()
        x, labels = batch['image'], batch['label']
        tokens = model.encode(x)
        noise = torch.randn(len(x), *model.image_shape, device=x.device)
        recon = model.decode_tokens(tokens, noise)
        shuffled = model.decode_tokens(tokens.roll(1, 0), noise)
        z = torch.randn(len(x), *model.token_shape, device=x.device)
        generated = model(z, labels, noise)
        metrics = dict(recon_l1=float((recon-x).abs().mean()),
                       recon_mse=float((recon-x).square().mean()),
                       encoded_token_rms=float(tokens.square().mean().sqrt()),
                       shuffled_token_output_l1=float((recon-shuffled).abs().mean()))
        panels = dict(real=x, reconstruction=recon, pure_noise=generated)
        for value in (0.25, 0.5, 0.75):
            start = torch.full((len(x),), value, device=x.device)
            partial = model.partial_generate(x, labels, z, start, noise)
            panels[f'partial_s{value}'] = partial
            metrics[f'partial_s{value}_paired_l1'] = float((partial-x).abs().mean())
        # Training FD is deliberately not relabeled as s=0 generation quality.
        return metrics, panels
    finally:
        model.train(training)
        restore_rng(previous)


def save_encoder_panels(panels, output_dir, step):
    """Keep paired reconstruction, pure generation and partial outputs separate."""
    from torchvision.utils import save_image
    output_dir = Path(output_dir)
    paired = torch.stack((panels['real'], panels['reconstruction']), dim=1).flatten(0, 1)
    groups = {'reconstruction': (paired, 4), 'generation': (panels['pure_noise'], 4)}
    groups.update({f'partial/{name}': (images, 4) for name, images in panels.items()
                   if name.startswith('partial_s')})
    for name, (images, columns) in groups.items():
        directory = output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        save_image((images * 0.5 + 0.5).clamp(0, 1), directory / f'{step:06d}.png', nrow=columns)
