"""Shape and objective sanity checks. Runs on CPU in a few seconds, no datasets needed."""
import numpy as np
import torch

from latent_atlas.dcgan import DCGAN, Discriminator, Generator
from latent_atlas.vae import VAE, AutoEncoder, Decoder, Encoder, interpolate, kl_divergence

torch.manual_seed(0)


def test_encoder_decoder_shapes():
    x = torch.rand(8, 1, 28, 28)
    z = Encoder(64)(x)
    assert z.shape == (8, 64)
    assert Decoder(64)(z).shape == (8, 1, 28, 28)
    assert AutoEncoder(16)(x).shape == x.shape


def test_kl_is_zero_for_standard_normal_and_positive_otherwise():
    zeros = torch.zeros(4, 8)
    assert torch.allclose(kl_divergence(zeros, zeros, zeros, zeros), zeros)
    mu, ls = torch.randn(4, 8), torch.randn(4, 8)
    assert (kl_divergence(mu, ls, zeros, zeros) >= 0).all()


def test_vae_beta_zero_is_pure_reconstruction():
    x = torch.rand(8, 1, 28, 28)
    vae = VAE(nz=10, beta=0.0)
    out = vae(x)
    total, parts = vae.loss(x, out)
    assert out["q"].shape == (8, 20)          # mean and log-sigma
    assert torch.isclose(total, parts["rec_loss"])
    vae.beta = 10.0
    total, parts = vae.loss(x, out)
    assert torch.isclose(total, parts["rec_loss"] + 10.0 * parts["kl_loss"])


def test_vae_reconstruct_is_deterministic_and_interpolation_shape():
    vae = VAE(nz=10).eval()
    x = torch.rand(2, 1, 28, 28)
    assert torch.equal(vae.reconstruct(x), vae.reconstruct(x))
    assert interpolate(vae, x[0], x[1], steps=5).shape == (7, 1, 28, 28)


def test_gan_shapes():
    z = torch.randn(5, 64)
    img = Generator(64)(z)
    assert img.shape == (5, 3, 32, 32) and img.min() >= 0 and img.max() <= 1
    assert Discriminator()(img).shape == (5, 1)


def test_dcgan_trains_and_probes_run():
    gan = DCGAN(device=torch.device("cpu"))
    data = np.random.rand(40, 3, 32, 32).astype(np.float32)
    seen = []
    d, g = gan.train_gan(data, epochs=2, batch_size=20, log_every=0, on_epoch_end=lambda e, m: seen.append(e))
    assert len(d) == len(g) == 4 and seen == [0, 1]
    assert gan.sample().shape == (64, 3, 32, 32)
    mse, rec = gan.reconstruct(data[:4], steps=5)
    assert rec.shape == (4, 3, 32, 32) and mse > 0
    assert gan.actmax(np.random.normal(size=(3, 64)), steps=3).shape == (3, 3, 32, 32)
