"""Convolutional auto-encoder and beta-VAE for 28x28 grayscale images (MNIST).

Encoder:  28x28 -> 13x13 -> 6x6 -> 2x2 -> 1x1 (48 -> 96 -> 192 -> 384 channels) -> Linear(nz)
Decoder:  mirror image built from transposed convolutions, ending in a sigmoid.
"""
import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, nz):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 48, kernel_size=4, stride=2, padding=0, bias=True),     # 28x28 -> 13x13
            nn.LeakyReLU(),
            nn.Conv2d(48, 96, kernel_size=4, stride=2, padding=1, bias=True),    # 13x13 -> 6x6
            nn.BatchNorm2d(96),
            nn.LeakyReLU(),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=0, bias=True),   # 6x6 -> 2x2
            nn.BatchNorm2d(192),
            nn.LeakyReLU(),
            nn.Conv2d(192, 384, kernel_size=3, stride=2, padding=1, bias=True),  # 2x2 -> 1x1
            nn.BatchNorm2d(384),
            nn.LeakyReLU(),
            nn.Flatten(),
            nn.Linear(384, nz),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, nz):
        super().__init__()
        # nn.Sequential cannot reshape, so the first linear map is kept separate
        self.map = nn.Linear(nz, 384)
        self.net = nn.Sequential(
            nn.BatchNorm2d(384),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(384, 192, kernel_size=3, stride=2, padding=1, output_padding=1, bias=True),  # 1x1 -> 2x2
            nn.BatchNorm2d(192),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(192, 96, kernel_size=4, stride=2, padding=0, output_padding=0, bias=True),   # 2x2 -> 6x6
            nn.BatchNorm2d(96),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(96, 48, kernel_size=4, stride=2, padding=1, output_padding=1, bias=True),    # 6x6 -> 13x13
            nn.BatchNorm2d(48),
            nn.LeakyReLU(),
            nn.ConvTranspose2d(48, 1, kernel_size=4, stride=2, padding=0, output_padding=0, bias=True),     # 13x13 -> 28x28
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(self.map(z).reshape(-1, 384, 1, 1))


class AutoEncoder(nn.Module):
    """Deterministic baseline: x -> z -> x_hat, trained with MSE only."""

    def __init__(self, nz):
        super().__init__()
        self.nz = nz
        self.encoder = Encoder(nz)
        self.decoder = Decoder(nz)

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def reconstruct(self, x):
        return self.forward(x)

    def encode_mean(self, x):
        return self.encoder(x)


def kl_divergence(mu1, log_sigma1, mu2, log_sigma2):
    """KL[p || q] between two diagonal Gaussians given as (mu, log_sigma), elementwise."""
    return (log_sigma2 - log_sigma1) + (torch.exp(log_sigma1) ** 2 + (mu1 - mu2) ** 2) \
        / (2 * torch.exp(log_sigma2) ** 2) - 0.5


class VAE(nn.Module):
    """beta-VAE: loss = MSE(x, x_hat) + beta * KL(q(z|x) || N(0, I))."""

    def __init__(self, nz, beta=1.0):
        super().__init__()
        self.nz = nz
        self.beta = beta
        self.encoder = Encoder(2 * nz)  # outputs [mu, log_sigma]
        self.decoder = Decoder(nz)

    def forward(self, x):
        q = self.encoder(x)
        mu, log_sigma = q[:, :self.nz], q[:, self.nz:]
        # reparametrization trick: sampling stays differentiable w.r.t. mu and sigma
        z = mu + torch.exp(log_sigma) * torch.randn_like(mu)
        return {"q": q, "rec": self.decoder(z)}

    def loss(self, x, outputs):
        rec_loss = nn.functional.mse_loss(outputs["rec"], x)
        q = outputs["q"]
        mu, log_sigma = q[:, :self.nz], q[:, self.nz:]
        kl_loss = kl_divergence(mu, log_sigma, torch.zeros_like(mu), torch.zeros_like(log_sigma)).mean()
        return rec_loss + self.beta * kl_loss, {"rec_loss": rec_loss, "kl_loss": kl_loss}

    def reconstruct(self, x):
        """Decode the posterior mean instead of a sample, for clean visualizations."""
        return self.decoder(self.encode_mean(x))

    def encode_mean(self, x):
        return self.encoder(x)[:, :self.nz]


@torch.no_grad()
def interpolate(model, x_start, x_end, steps=5):
    """Linearly interpolate between two images in latent space and decode every step."""
    model.eval()
    z0, z1 = model.encode_mean(x_start[None]), model.encode_mean(x_end[None])
    zs = torch.cat([z0 + i / steps * (z1 - z0) for i in range(steps)])
    return torch.cat([x_start[None], model.decoder(zs), x_end[None]])
