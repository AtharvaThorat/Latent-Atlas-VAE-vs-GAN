"""DCGAN for 32x32 RGB images (CIFAR-10), plus two latent-space probes:

* actmax:      optimize z so the discriminator is maximally convinced G(z) is real
* reconstruct: optimize z so G(z) matches a given image (GAN inversion)
"""
import numpy as np
import torch
import torch.nn as nn

NEGATIVE_SLOPE = 0.2


class Generator(nn.Module):
    """z (code_size) -> Linear -> 192x4x4 -> 8x8 -> 16x16 -> 3x32x32, sigmoid output."""

    def __init__(self, code_size):
        super().__init__()
        self.fc = nn.Linear(code_size, 4 * 4 * 192)
        self.upsample_and_generate = nn.Sequential(
            nn.BatchNorm2d(192),
            nn.LeakyReLU(negative_slope=NEGATIVE_SLOPE),
            nn.ConvTranspose2d(192, 96, kernel_size=3, stride=2, padding=1, output_padding=1, bias=True),
            nn.BatchNorm2d(96),
            nn.LeakyReLU(negative_slope=NEGATIVE_SLOPE),
            nn.ConvTranspose2d(96, 48, kernel_size=5, stride=2, padding=2, output_padding=1, bias=True),
            nn.BatchNorm2d(48),
            nn.LeakyReLU(negative_slope=NEGATIVE_SLOPE),
            nn.ConvTranspose2d(48, 3, kernel_size=3, stride=2, padding=1, output_padding=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, z):
        return self.upsample_and_generate(self.fc(z).reshape(-1, 192, 4, 4))


class Discriminator(nn.Module):
    """3x32x32 -> 16x16 -> 8x8 -> 4x4 (48 -> 96 -> 192 channels) -> one real/fake logit.

    There is intentionally no BatchNorm after the first convolution: with separate real
    and fake batches, a BatchNorm there would normalize away any difference that is just
    a shift and scale in colour space.
    """

    def __init__(self):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=True),
            nn.LeakyReLU(negative_slope=NEGATIVE_SLOPE),
            nn.Conv2d(48, 96, kernel_size=5, stride=2, padding=2, bias=True),
            nn.BatchNorm2d(96),
            nn.LeakyReLU(negative_slope=NEGATIVE_SLOPE),
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(192),
            nn.LeakyReLU(negative_slope=NEGATIVE_SLOPE),
        )
        self.fc = nn.Linear(4 * 4 * 192, 1)

    def forward(self, x):
        return self.fc(self.downsample(x).reshape(-1, 4 * 4 * 192))


class DCGAN(nn.Module):
    def __init__(self, code_size=64, lr=2e-4, vis_lr=1e-2, device=None):
        super().__init__()
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.code_size = code_size
        self.vis_lr = vis_lr

        self.discriminator = Discriminator().to(self.device)
        self.generator = Generator(code_size).to(self.device)
        self.discriminator.apply(self._weight_init)
        self.generator.apply(self._weight_init)

        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()
        betas = (0.5, 0.999)
        self.g_opt = torch.optim.Adam(self.generator.parameters(), lr=lr, betas=betas)
        self.d_opt = torch.optim.Adam(self.discriminator.parameters(), lr=lr, betas=betas)

        # a fixed batch of noise, so snapshots across epochs are directly comparable
        self.tracked_noise = torch.randn([64, code_size], device=self.device)

    @staticmethod
    def _weight_init(m):
        """DCGAN init: conv weights ~ N(0, 0.02), BatchNorm gamma ~ N(1, 0.02), beta = 0."""
        name = m.__class__.__name__
        if "Conv" in name:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif "BatchNorm" in name:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)

    def train_gan(self, samples, epochs=25, batch_size=100, log_every=100, on_epoch_end=None):
        """Alternating updates: D on a real batch, then on a fake batch (separately, because
        of BatchNorm), then G with the non-saturating loss (fake samples labelled real).

        samples: float array (N, 3, 32, 32) in [0, 1].
        on_epoch_end(epoch, dcgan) is called after every epoch, e.g. to save a sample grid.
        Returns exponentially smoothed (d_losses, g_losses), one value per step.
        """
        n = samples.shape[0]
        steps_per_epoch = n // batch_size
        real = torch.ones([batch_size, 1], device=self.device)
        fake = torch.zeros([batch_size, 1], device=self.device)
        smooth, d_s, g_s, w = 0.95, 0.0, 0.0, 0.0
        d_hist, g_hist = [], []
        self.generator.train()
        self.discriminator.train()

        step = 0
        for epoch in range(epochs):
            np.random.shuffle(samples)
            for i in range(steps_per_epoch):
                step += 1
                batch = torch.as_tensor(samples[i * batch_size:(i + 1) * batch_size], dtype=torch.float32, device=self.device)

                # discriminator: all-real batch, then all-fake batch
                self.d_opt.zero_grad()
                d_real = self.bce(self.discriminator(batch), real)
                d_real.backward()
                fake_imgs = self.generator(torch.randn(batch_size, self.code_size, device=self.device))
                d_fake = self.bce(self.discriminator(fake_imgs.detach()), fake)
                d_fake.backward()
                self.d_opt.step()

                # generator: make the updated discriminator call the fakes real
                self.g_opt.zero_grad()
                g_loss = self.bce(self.discriminator(fake_imgs), real)
                g_loss.backward()
                self.g_opt.step()

                d_loss = (d_real + d_fake).item()
                d_s = d_s * smooth + d_loss * (1 - smooth)
                g_s = g_s * smooth + g_loss.item() * (1 - smooth)
                w = w * smooth + (1 - smooth)
                d_hist.append(d_s / w)
                g_hist.append(g_s / w)
                if log_every and step % log_every == 0:
                    print(f"step {step}/{epochs * steps_per_epoch}  D loss {d_loss:.4f}  G loss {g_loss.item():.4f}")
            if on_epoch_end is not None:
                on_epoch_end(epoch, self)
        return d_hist, g_hist

    @torch.no_grad()
    def sample(self, z=None):
        """Decode z (default: the fixed tracked noise) in the generator's current mode."""
        z = self.tracked_noise if z is None else z
        return self.generator(z).cpu()

    def actmax(self, codes, steps=500):
        """Gradient-descend on z (weights frozen) to minimize BCE(D(G(z)), real)."""
        self.generator.eval()
        self.discriminator.eval()
        z = torch.tensor(codes, device=self.device, dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([z], lr=self.vis_lr)
        target = torch.ones([z.shape[0], 1], device=self.device)
        for _ in range(steps):
            opt.zero_grad()
            loss = self.bce(self.discriminator(self.generator(z)), target)
            loss.backward()
            opt.step()
        return self.generator(z).detach().cpu()

    def reconstruct(self, images, steps=1000):
        """GAN inversion: start from z = 0 and minimize ||G(z) - x||^2. Returns (final MSE, images)."""
        self.generator.eval()
        target = torch.as_tensor(images, dtype=torch.float32, device=self.device)
        z = torch.zeros([target.shape[0], self.code_size], device=self.device, requires_grad=True)
        opt = torch.optim.Adam([z], lr=self.vis_lr)
        for _ in range(steps):
            opt.zero_grad()
            recon = self.generator(z)
            loss = self.mse(recon, target)
            loss.backward()
            opt.step()
        return loss.item(), recon.detach().cpu()
