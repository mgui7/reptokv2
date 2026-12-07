# Pinned official FD-Loss

Source: https://github.com/Jiawei-Yang/FD-Loss

Commit: `5c03b8112fec8b9432631e4ce053c0d918cc24bc` (MIT; see LICENSE).

The files listed in `UPSTREAM.json` are byte-for-byte copies. `train_step.py`
contains the unchanged `get_fd_train_step` function from `main_fd.py`, with only
its module imports scoped to its dependencies. The complete original
`main_fd.py` is retained for comparison, not used as this project's CLI.
`ldm.official_fd.verify_upstream()` checks file hashes and exact function-source
identity before training. Do not edit the vendored numerics.

`REFERENCE_STATS.json` records SHA256 fingerprints of the `mu` and `sigma`
arrays from the official Hugging Face release. The downloaded bundle was
147,164,490 bytes, SHA256
`fe994d2be02d97b7494c393e0e4b283142746e18be48a5a34fc0a8f415748da3`.
The matching three ImageNet statistics already available in the sibling
`fd-ms/data/fid_stats` directory were compared element-for-element against this
bundle. Startup verifies the official array fingerprints, regardless of NPZ
compression or path. The model weights for the feature networks are loaded by
the unchanged upstream loader.

The parent project adapts the generator, checkpoint format, and outer training
loop. It uses the official FD-SIM representation names, pooling, preprocessing,
weights, feature-statistics EMA, initialization population, covariance arithmetic,
eigenvalue calculation, detached loss normalization, local-gradient all-gather,
manual gradient averaging, and enqueue ordering. There is no FM loss.

Differences from the upstream single-image-iMF experiment are explicit:

- Generator: a token-iMF followed by image-iMF and the checkpoint's frozen VAE;
  both iMF models train. Two independent Gaussian noises, one per stage.
- Sampling: checkpoint CFG=1, one interval per iMF in local time convention
  0=noise, 1=data. The official image-iMF CFG=8 does not describe this model.
- Eager execution. Upstream `--compile` warmup calls perform backward and mutate
  FD statistics; this first integration does not invoke that warmup.
- No outer autocast, matching the pinned official FD train closure. FP32 model
  arithmetic (official TF32 backend flags enabled); FP64 EMA moments/eigensolve.
- Separate synchronous, atomic checkpoint saves include architecture, generator,
  optimizer, official model EMAs, official FD statistics, and per-rank RNG.
- Periodic online-model image grids and raw training FD logs. Fresh-sample
  50K FID/FDr evaluation is not implemented in this entry point; the historical
  training statistics must not be reported as evaluation FID.

No additional regularization or conditional-distribution term is added.
