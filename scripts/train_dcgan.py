"""Train the DCGAN on CIFAR-10 (25 epochs, batch 100, Adam lr 2e-4, betas (0.5, 0.999)).

Saves a sample grid from the same fixed noise every 2 epochs, the loss curves, and the weights.

    python scripts/train_dcgan.py
    python scripts/train_dcgan.py --epochs 2    # quick check
"""
import argparse
import os
import sys

import numpy as np
import torch
import torchvision
from torchvision.utils import save_image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from latent_atlas.dcgan import DCGAN  # noqa: E402


def load_cifar10(train=True):
    ds = torchvision.datasets.CIFAR10("data", train=train, download=True)
    return (ds.data.transpose(0, 3, 1, 2) / 255.0).astype(np.float32)  # (N, 3, 32, 32) in [0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    gan = DCGAN()

    def snapshot(epoch, model):
        if epoch % 2 == 0 or epoch == args.epochs - 1:
            save_image(model.sample(), f"{args.out}/dcgan_epoch{epoch:02d}.png", nrow=8, padding=1, normalize=True)

    d_hist, g_hist = gan.train_gan(load_cifar10(), epochs=args.epochs, on_epoch_end=snapshot)
    np.savez(f"{args.out}/dcgan_losses.npz", d=np.array(d_hist), g=np.array(g_hist))
    torch.save(gan.state_dict(), f"{args.out}/dcgan.pt")

    test = load_cifar10(train=False)[:64]
    mse, recon = gan.reconstruct(test)
    save_image(recon, f"{args.out}/dcgan_inversion.png", nrow=8, padding=1, normalize=True)
    save_image(gan.actmax(np.random.normal(size=(64, gan.code_size))), f"{args.out}/dcgan_actmax.png",
               nrow=8, padding=1, normalize=True)
    print(f"GAN inversion MSE on 64 test images: {mse:.4f}")


if __name__ == "__main__":
    main()
