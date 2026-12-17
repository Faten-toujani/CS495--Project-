"""Bring it back: find the damage in a destroyed photo and rebuild what was lost.

Modules
- config   : seeds, sizes, device
- data     : download Places365, colourfulness filter, train/val/test splits, fixed evaluation settings
- color    : RGB <-> Lab on the GPU
- ageing   : whole-photo ageing (black-and-white, sepia, faded)
- damage   : local damage (water, stains, folds, scratches, burns, tears) + scanner artefacts
- dataset  : PyTorch Dataset, DataLoaders, training pairs
- model    : generator (U-Net with noise) and discriminator (PatchGAN)
- losses   : reconstruction, damage map, adversarial and diversity losses
- train    : training loop for the three models, with checkpoints and resume
- metrics  : PSNR, SSIM, LPIPS, FID, damage-map IoU, diversity
- infer    : restore any photo at its own resolution, several versions (used by the web interface)
- viz      : figures for the notebook and the report
- examples : example photos for the web interface
"""
__version__ = "1.0.0"
