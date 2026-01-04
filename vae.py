"""
Variational Autoencoder (VAE) in PyTorch — from scratch (Conv encoder/decoder)
- Dataset: MNIST (28x28 grayscale)
- Loss: BCE reconstruction + KL divergence
- Optional: beta-VAE via --beta

Usage (CPU or CUDA):
    python vae.py --epochs 10 --batch-size 128 --latent-dim 32 --lr 2e-3 --beta 1.0

Outputs:
    - /mnt/data/vae_samples/      : sampled images per epoch
    - best.pt                     : best validation loss checkpoint

Notes:
    - Decoder outputs logits; we use BCEWithLogitsLoss.
    - Images are in [0, 1].
"""

import os
import argparse
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, utils


# ----------------------------
# Model
# ----------------------------
class VAE(nn.Module):
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim

        # Encoder: 1x28x28 -> 32x14x14 -> 64x7x7 -> 128x7x7
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.enc_out_dim = 128 * 7 * 7
        self.fc_mu = nn.Linear(self.enc_out_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.enc_out_dim, latent_dim)

        # Decoder: latent -> 128x7x7 -> 64x7x7 -> 32x14x14 -> 1x28x28
        self.fc_dec = nn.Linear(latent_dim, self.enc_out_dim)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            # output are logits; do NOT put sigmoid here
        )

    def encode(self, x):
        h = self.enc(x)
        h = h.view(x.size(0), -1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    @staticmethod
    def reparameterize(mu, logvar):
        # logvar is log(variance)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.fc_dec(z)
        h = h.view(z.size(0), 128, 7, 7)
        logits = self.dec(h)
        return logits  # logits in R

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar


# ----------------------------
# Loss (BCE + KL)
# ----------------------------
@dataclass
class VAELoss:
    recon: float
    kl: float
    total: float


def vae_loss(logits, x, mu, logvar, beta=1.0) -> Tuple[VAELoss, torch.Tensor]:
    # Reconstruction loss with BCE over pixels
    # BCEWithLogits does sigmoid internally; we expect x in [0,1]
    bce = F.binary_cross_entropy_with_logits(logits, x, reduction="sum")
    # KL divergence between N(mu, sigma^2) and N(0, I)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    # Average over batch
    B = x.size(0)
    recon = bce / B
    kl = kl / B
    total = recon + beta * kl
    return VAELoss(recon.item(), kl.item(), total.item()), total


# ----------------------------
# Training / Evaluation
# ----------------------------
@torch.no_grad()
def sample_and_save(
    decoder_fn,
    epoch,
    out_dir,
    nrow=8,
    num_samples=64,
    device: torch.device = torch.device("cpu"),
):
    z = torch.randn(num_samples, decoder_fn.__self__.latent_dim, device=device)
    logits = decoder_fn(z)
    x = torch.sigmoid(logits)
    os.makedirs(out_dir, exist_ok=True)
    utils.save_image(
        x, os.path.join(out_dir, f"sample_epoch_{epoch:03d}.png"), nrow=nrow
    )


def train(args):
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print(f"Using device: {device}")

    # Data
    tfm = transforms.ToTensor()  # maps to [0,1]
    dataset = datasets.MNIST(root=args.data, train=True, download=True, transform=tfm)
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = VAE(latent_dim=args.latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, _ in train_loader:
            x = x.to(device)
            logits, mu, logvar = model(x)
            loss_vals, total = vae_loss(logits, x, mu, logvar, beta=args.beta)
            opt.zero_grad(set_to_none=True)
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
            running += loss_vals.total

        # Validation
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for x, _ in val_loader:
                x = x.to(device)
                logits, mu, logvar = model(x)
                loss_vals, total = vae_loss(logits, x, mu, logvar, beta=args.beta)
                val_total += loss_vals.total

        train_loss = running / len(train_loader)
        val_loss = val_total / len(val_loader)
        print(f"Epoch {epoch:02d} | train {train_loss:.2f} | val {val_loss:.2f}")

        # save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "val_loss": val_loss,
                },
                "best.pt",
            )

        # sample
        sample_and_save(model.decode, epoch, out_dir=args.out, device=device)

    print("Training finished. Best val loss:", best_val)


# ----------------------------
# CLI
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--beta", type=float, default=1.0, help="beta-VAE coefficient")
    parser.add_argument("--data", type=str, default="/mnt/data")
    parser.add_argument("--out", type=str, default="/mnt/data/vae_samples")
    parser.add_argument(
        "--cpu", action="store_true", help="force CPU even if CUDA is available"
    )
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    train(args)
