import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.utils
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# Configs
IMG_SIZE = 28
BATCH_SIZE = 128
EPOCHS = 10
T = 300  # total diffusion steps

device = "cuda" if torch.cuda.is_available() else "cpu"

# Prepare data
transform = transforms.Compose(
    [
        transforms.ToTensor(),  # scale to [0, 1]
        transforms.Lambda(lambda x: x * 2.0 - 1.0),  # scale to [-1, 1]
    ]
)
dataloader = DataLoader(
    datasets.MNIST(root="./data", train=True, download=True, transform=transform),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

# 1. Forward process: define beta schedule and compute alphas
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1.0 - betas
alpha_hat = torch.cumprod(alphas, dim=0)


# Helper to sample q(x_t | x_0)
# t is in shape of (B, 1) or (B)
def q_sample(x_0, t, noise=None):
    if noise is None:
        noise = torch.randn_like(x_0)

    sqrt_alpha_hat = alpha_hat[t].sqrt().view(-1, 1, 1, 1)
    sqrt_one_minus_hat = (1 - alpha_hat[t]).sqrt().view(-1, 1, 1, 1)
    return sqrt_alpha_hat * x_0 + sqrt_one_minus_hat * noise


# 2. Model: basic UNet-like structure
class SimpleUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = nn.Conv2d(1, 32, 3, 2, padding=1)
        self.down2 = nn.Conv2d(32, 64, 3, 2, padding=1)
        self.up1 = nn.ConvTranspose2d(64, 32, 3, 2, padding=1)
        self.up2 = nn.ConvTranspose2d(32, 1, 2, 1)

        self.time_embed = nn.Linear(1, 64)

    def forward(self, x, t):
        t_embed = self.time_embed(t.unsqueeze(1).float() / T)  # (B, 64)
        t_embed = t_embed.view(-1, 64, 1, 1)

        d1 = F.relu(self.down1(x))
        d2 = F.relu(self.down2(d1))
        d_t = d2 + t_embed  # simple conditioning
        u1 = F.relu(self.up1(d_t)) + d1
        u2 = F.relu(self.up2(u1)) + x
        return u2


# Instantiate model
model = SimpleUNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=2e-4)


# 3. Training loop
def train():
    model.train()
    for epoch in range(EPOCHS):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")
        for x, _ in pbar:
            x = x.to(device)
            t = torch.randint(0, T, (x.size(0),), device=device).long()
            noise = torch.randn_like(x)
            x_t = q_sample(x, t, noise)  # x with noise
            predicted_noise = model(x_t, t)

            optimizer.zero_grad()
            loss = F.mse_loss(predicted_noise, noise)
            loss.backward()
            optimizer.step()
            pbar.set_postfix(loss=loss.item())


# 4. Sampling loop
@torch.no_grad()
def sample(model, n_samples=16):
    model.eval()
    x = torch.randn(n_samples, 1, IMG_SIZE, IMG_SIZE).to(device)
    for t_ in reversed(range(T)):
        t = torch.full((n_samples,), t_, device=device, dtype=torch.long)
        predicted_noise = model(x, t)
        alpha = alphas[t_].to(device)
        alpha_hat_t = alpha_hat[t_].to(device)
        beta = betas[t_].to(device)

        if t_ > 0:
            noise = torch.randn_like(x)
        else:
            noise = torch.zeros_like(x)

        x = (1.0 / alpha.sqrt()) * (
            x - (beta / (1.0 - alpha_hat_t).sqrt()) * predicted_noise
        ) + beta.sqrt() * noise
    return x


# Run training and generate samples
train()
samples = sample(model)

# Plotting
samples = samples.cpu().clamp(-1, 1)
grid = torchvision.utils.make_grid((samples + 1) / 2, nrow=4)
plt.imshow(grid.permute(1, 2, 0))
plt.axis("off")
plt.show()
