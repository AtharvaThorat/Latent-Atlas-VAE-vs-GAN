<p align="center">
  <img src="assets/banner.svg" alt="latent-atlas: a point moves through a VAE latent space while the decoded digit morphs from 3 to 9" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img src="https://img.shields.io/badge/models-AE%20·%20β--VAE%20·%20DCGAN-00a888">
  <img src="https://img.shields.io/badge/data-MNIST%20·%20CIFAR--10-9887ef">
  <img src="https://img.shields.io/badge/tests-6%20passing-00a888">
</p>

<p align="center">
  <a href="#the-question">Question</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#results">Results</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#repository-structure">Structure</a> ·
  <a href="#limitations">Limitations</a>
</p>

# latent-atlas

> An experiment in how three generative models organize their latent spaces. A plain auto-encoder, a β-VAE and a DCGAN are trained from scratch in PyTorch, then probed by sampling, interpolating, and optimizing directly in latent space.

All three models compress images into a short vector `z`. What differs is what that space *looks like*. Can you pick a random point and decode a real-looking image? Does walking from a 3 to a 9 pass through sensible digits? Can you find the `z` behind a photo the model has never seen? This repo answers those questions side by side, with every figure below taken from real training runs.

---

## The question

An auto-encoder that reconstructs MNIST almost perfectly is still **useless as a generator**. Decode a random vector and you get noise. A VAE fixes this with one extra loss term, but that term competes with reconstruction quality, and its weight β decides who wins. A GAN takes a different route: no encoder at all, just a generator trained against a critic.

| | Auto-encoder | β-VAE | DCGAN |
|---|---|---|---|
| Encoder | deterministic `x → z` | Gaussian `x → (μ, σ)` | none |
| Objective | MSE | MSE + β · KL(q(z\|x) ‖ N(0, I)) | adversarial (BCE) |
| Can sample from N(0, I)? | ✗ | ✓ if β is tuned | ✓ |
| Getting `z` for a real image | encoder | encoder | optimization (inversion) |

## Architecture

<p align="center">
  <img src="assets/architecture.svg" alt="β-VAE pipeline on MNIST and DCGAN pipeline on CIFAR-10" width="100%">
</p>

**Auto-encoder and β-VAE (MNIST, 28×28).** Both use the same convolutional encoder (four strided convs, 48 → 96 → 192 → 384 channels, down to 1×1) and a mirrored transposed-conv decoder with a sigmoid output. The VAE's encoder outputs twice as many values (`μ` and `log σ` for a 64-d code), and sampling uses the **reparametrization trick**, `z = μ + σ ⊙ ε`, so gradients flow through the random draw.

**DCGAN (CIFAR-10, 32×32×3).** The generator lifts a 64-d noise vector to 192×4×4 and upsamples with three transposed convolutions. The discriminator mirrors it with three strided convolutions and outputs a single logit.

### Design decisions worth calling out

| Decision | Why |
|---|---|
| Encoder predicts `log σ`, not `σ` | Keeps σ positive without a constraint and makes the KL term numerically stable |
| VAE reconstructions decode the **posterior mean** | Removes sampling noise from visualizations. Training still uses sampled `z` |
| Closed-form Gaussian KL | `KL(N(μ,σ²) ‖ N(0,1))` has an exact expression, so no Monte Carlo estimate is needed |
| Discriminator sees **separate** real and fake batches | BatchNorm uses batch statistics. Mixed batches would normalize fakes differently in the D and G updates |
| **No BatchNorm** after the discriminator's first conv | With separate batches it would erase any real/fake difference that's just a colour shift and scale |
| Non-saturating generator loss (fakes labelled "real") | Gives the generator strong gradients early, when the discriminator easily rejects its samples |
| Adam with β₁ = 0.5, conv weights ~ N(0, 0.02) | Standard DCGAN recipe for stable adversarial training |

## Results

### 1. Only a well-tuned VAE can generate

Sixteen codes drawn from N(0, I), decoded by each model:

<p align="center">
  <img src="assets/prior_samples.png" alt="Prior samples from the auto-encoder and VAEs with beta 0, 10 and 0.1" width="100%">
</p>

- **Auto-encoder and β = 0** produce the same garbled blob for every draw. Nothing forces the codes of real digits to live where N(0, I) puts its mass, so random codes land in regions the decoder never saw.
- **β = 10** over-regularizes. Every input maps to essentially the prior, so every output is the same average "digit". This is **posterior collapse**.
- **β = 0.1** gives distinct, legible digits (6, 0, 8, 7, 9, 2, 4, 1) from pure noise.

### 2. The β trade-off, in numbers

<p align="center">
  <img src="assets/vae_losses.png" alt="Reconstruction loss and KL divergence over training for three values of beta" width="100%">
</p>

| Model | Epochs | Final reconstruction MSE | Final KL | Reconstructions | Prior samples |
|---|---|---|---|---|---|
| Auto-encoder | 11 | ≈ 0.0045 | n/a | sharp | noise |
| VAE, β = 0 | 5 | 0.0067 | 16.0 (still rising) | sharp | noise |
| VAE, β = 10 | 5 | 0.0674 | 2 × 10⁻⁵ | **collapsed** | one blurry shape |
| **VAE, β = 0.1** | 20 | 0.0211 | 0.155 | slightly soft | **diverse digits** |

With β = 0 the KL term isn't penalized, so it drifts upward (to 16 by the end) as the encoder spreads codes wherever it likes. At β = 10 the KL drops to almost exactly zero within a few hundred steps, and reconstruction stalls 10× higher. β = 0.1, picked from a coarse log-scale search, trades about 3× the β = 0 reconstruction error for a latent space you can actually sample from.

<p align="center">
  <img src="assets/reconstructions.png" alt="Test-set reconstructions for each model" width="100%">
</p>

### 3. Walking through latent space

Encode two real digits, then decode evenly spaced points on the line between their codes:

<p align="center">
  <img src="assets/interpolations.png" alt="Latent interpolations 4 to 8, 1 to 7 and 3 to 9 for the auto-encoder and the VAE" width="100%">
</p>

The auto-encoder's path tends to hold one digit and then **switch abruptly**, with broken, unrealistic strokes in between. The VAE morphs more gradually (a 1 tilts into a 7, a 3 closes into an 8 and then a 9), because the KL term pulls codes into one connected region. The trade-off is that its midpoints are blurrier. For downstream use, the VAE's smoother geometry is the more useful one, since nearby codes mean similar images.

### 4. A DCGAN learning CIFAR-10

<table>
<tr>
<td width="45%" align="center">
  <img src="assets/dcgan_training.gif" alt="Generator samples from a fixed noise batch, every two epochs over 25 epochs" width="100%"><br>
  <sub>Same 64 noise vectors, decoded every 2 epochs</sub>
</td>
<td width="55%">

25 epochs, batch 100, <b>12,500 steps</b>. Because the noise batch is fixed, the animation shows the <i>same</i> codes sharpening from coloured smudges into recognizable scenes: skies over water, horses, cars and boats.

The losses never converge, which is expected for a two-player game. The discriminator loss slowly declines from about 1.0 to about 0.6, and the generator loss drifts upward from about 1.3 to between 2 and 2.5, with a brief instability spike around step 11,200 that recovers on its own.

</td>
</tr>
</table>

<p align="center">
  <img src="assets/dcgan_losses.png" alt="Discriminator and generator loss over 12,500 training steps" width="90%">
</p>

### 5. Probing the GAN's latent space

With the weights frozen, the input `z` itself becomes the thing to optimize:

<p align="center">
  <img src="assets/dcgan_probes.png" alt="Real test images, their GAN inversions, and activation-maximization samples" width="100%">
</p>

- **GAN inversion** (`min ‖G(z) − x‖²`, 1,000 Adam steps from `z = 0`) reconstructs 64 unseen test images with an **MSE of 0.0117**. Layout and colour come back reliably (the black jet on white is nearly exact), and fine detail is smoothed away. That's a measure of what the generator *can* express: it never trained on these images.
- **Activation maximization** (`min BCE(D(G(z)), real)`, 500 steps from random `z`) produces the images the discriminator finds most convincing: saturated, high-contrast vehicles and animals, with less variety than random samples.

## Quickstart

```bash
git clone https://github.com/AtharvaThorat/Latent-Atlas-VAE-vs-GAN.git
cd Latent-Atlas-VAE-vs-GAN
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q           # shape and objective checks, CPU, a few seconds
```

**Train the MNIST models** (MNIST downloads automatically):

```bash
python scripts/train_autoencoders.py --model ae  --epochs 11
python scripts/train_autoencoders.py --model vae --beta 0    --epochs 5
python scripts/train_autoencoders.py --model vae --beta 10   --epochs 5
python scripts/train_autoencoders.py --model vae --beta 0.1  --epochs 20
```

**Train the DCGAN** (CIFAR-10 downloads automatically, a GPU is strongly recommended):

```bash
python scripts/train_dcgan.py                # 25 epochs, seed 42
```

Each script writes weights, reconstructions, sample grids, a sample grid every 2 epochs (GAN), and the inversion and activation-maximization grids to `outputs/`.

**Use the models directly:**

```python
import torch
from latent_atlas import VAE
from latent_atlas.vae import interpolate

vae = VAE(nz=64, beta=0.1)
x = torch.rand(8, 1, 28, 28)

out = vae(x)                                  # {'q': [μ, log σ], 'rec': x̂}
loss, parts = vae.loss(x, out)                # parts: rec_loss, kl_loss
samples = vae.decoder(torch.randn(16, 64))    # generate from the prior
path = interpolate(vae, x[0], x[1], steps=5)  # 7 frames: start, 5 steps, end
```

The original experiments, with every output, are in [`notebooks/`](notebooks). Both ran on a Colab GPU.

## Repository structure

```
Latent-Atlas-VAE-vs-GAN/
├── latent_atlas/
│   ├── vae.py          # Encoder, Decoder, AutoEncoder, VAE, kl_divergence, interpolate
│   └── dcgan.py        # Generator, Discriminator, DCGAN (train_gan, actmax, reconstruct)
├── scripts/
│   ├── train_autoencoders.py   # AE / β-VAE on MNIST
│   └── train_dcgan.py          # DCGAN on CIFAR-10 + latent probes
├── notebooks/
│   ├── 01_autoencoders_vs_vaes.ipynb
│   └── 02_dcgan_cifar10.ipynb
├── tests/
│   └── test_models.py  # shapes, KL properties, β = 0 objective, a short GAN run
└── assets/             # banner, diagrams, figures, training GIF
```

## Limitations

- **Evaluated by eye.** There's no FID or Inception Score, so sample quality comparisons are qualitative. Adding FID for the DCGAN is the obvious next step.
- **Coarse β search.** β moved in factors of 10, so the best value likely sits somewhere between 0.01 and 1 rather than exactly at 0.1.
- **MSE means blur.** Both the VAE decoder and the GAN inversion use pixel-wise L2, which favours smooth averages over sharp detail. A Bernoulli likelihood or a perceptual loss would give crisper results.
- **Uneven training budgets.** The β = 0 and β = 10 runs trained for 5 epochs and β = 0.1 for 20, so their final losses aren't strictly comparable. The qualitative gap is large enough that it doesn't change the conclusion.
- **One seed per run.** The GAN's late loss spike shows how sensitive adversarial training is. Different seeds would give different curves.

## Tech stack

`PyTorch` · `torchvision` · `NumPy` · `matplotlib` · `pytest` · trained on Google Colab GPUs

## Acknowledgements

Built while studying deep learning at USC. The DCGAN design follows [Radford et al. (2015)](https://arxiv.org/abs/1511.06434), the training tricks follow [ganhacks](https://github.com/soumith/ganhacks), and the activation-maximization probe is inspired by [Nguyen et al. (2016)](https://arxiv.org/abs/1605.09304).

---

<sub>Built by **Atharva Thorat** · [@AtharvaThorat](https://github.com/AtharvaThorat) · MS Computer Science @ USC</sub>
