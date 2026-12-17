Generators used by the interface (app/server.py loads the latest round of each model):
  div_cgan_r4_G.pt + div_cgan_r4_noise.pt  our model (cGAN + diversity), round 4, and its chosen noise vectors
  cgan_r3_G.pt                              GAN without diversity, round 3
  unet_l1_r2_G.pt                           baseline (U-Net, L1), round 2
Rebuild them with the notebooks in notebooks/ (one per round).
