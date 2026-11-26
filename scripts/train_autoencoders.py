"""Train the auto-encoder or a beta-VAE on MNIST and save reconstructions and prior samples.

    python scripts/train_autoencoders.py --model ae  --epochs 11
    python scripts/train_autoencoders.py --model vae --beta 0    --epochs 5
    python scripts/train_autoencoders.py --model vae --beta 10   --epochs 5
    python scripts/train_autoencoders.py --model vae --beta 0.1  --epochs 20   # tuned
"""
import argparse
import os
import sys

import torch
import torchvision
from torchvision.utils import make_grid, save_image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from latent_atlas.vae import VAE, AutoEncoder  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ae", "vae"], default="vae")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--nz", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tf = torchvision.transforms.ToTensor()
    train = torchvision.datasets.MNIST("data", train=True, download=True, transform=tf)
    test = torchvision.datasets.MNIST("data", train=False, download=True, transform=tf)
    loader = torch.utils.data.DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=2)

    model = (AutoEncoder(args.nz) if args.model == "ae" else VAE(args.nz, args.beta)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    mse = torch.nn.MSELoss()

    it = 0
    for ep in range(args.epochs):
        model.train()
        for x, _ in loader:
            x = x.to(device)
            opt.zero_grad()
            if args.model == "ae":
                loss = mse(model(x), x)
                parts = {}
            else:
                out = model(x)
                loss, parts = model.loss(x, out)
            loss.backward()
            opt.step()
            if it % 500 == 0:
                extra = "  ".join(f"{k} {v.item():.4f}" for k, v in parts.items())
                print(f"epoch {ep}  it {it}  loss {loss.item():.4f}  {extra}")
            it += 1

    tag = "ae" if args.model == "ae" else f"vae_beta{args.beta:g}"
    os.makedirs(args.out, exist_ok=True)
    model.eval()
    with torch.no_grad():
        x = torch.stack([test[i][0] for i in range(8)]).to(device)
        save_image(torch.cat([x, model.reconstruct(x)]), f"{args.out}/{tag}_reconstructions.png", nrow=8, pad_value=1)
        z = torch.randn(16, args.nz, generator=torch.Generator().manual_seed(42)).to(device)
        save_image(make_grid(model.decoder(z), nrow=4, pad_value=1), f"{args.out}/{tag}_samples.png")
    torch.save(model.state_dict(), f"{args.out}/{tag}.pt")
    print(f"saved {args.out}/{tag}.pt and sample grids")


if __name__ == "__main__":
    main()
