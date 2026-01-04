import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import matplotlib.pyplot as plt


noise_dim = 100
image_dim = [1, 28, 28]


# generator model
class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(noise_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, math.prod(image_dim)),
            nn.Tanh(),  # output is normalized between -1 and 1
        )

    def forward(self, x):
        return self.model(x).view(-1, *image_dim)  # reshape to image format


# discriminator model
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(math.prod(image_dim), 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),  # output is probability for being real
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load MNIST dataset
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    train_dataset = datasets.MNIST(
        root="./data", train=True, transform=transform, download=True
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # initialize models
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)

    # loss functions and optimizer
    criterion = nn.BCELoss()
    optimizer_G = optim.AdamW(generator.parameters(), lr=0.0002)
    optimizer_D = optim.AdamW(discriminator.parameters(), lr=0.0002)

    # training
    epochs = 100
    best_g_loss = float("inf")
    best_d_loss = float("inf")
    d_losses = []
    g_losses = []
    generator_path = "./train/best_gan_generator.pth"
    discriminator_path = "./train/best_gan_discriminator.pth"

    for epoch in range(epochs):
        d_running_loss = 0
        g_running_loss = 0

        for i, (real, _) in enumerate(train_loader):
            real = real.to(device)
            batch_size = real.size(0)

            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            # train discriminator
            for p in discriminator.parameters():
                p.requires_grad = True

            for p in generator.parameters():
                p.requires_grad = False

            noise = torch.randn(batch_size, noise_dim).to(device)
            fake = generator(noise)

            real_logits = discriminator(real)
            fake_logits = discriminator(fake.detach())

            real_loss = criterion(real_logits, real_labels)
            fake_loss = criterion(fake_logits, fake_labels)
            d_loss = real_loss + fake_loss
            d_running_loss += d_loss.item()

            optimizer_D.zero_grad()
            d_loss.backward()
            optimizer_D.step()

            # train generator
            for p in discriminator.parameters():
                p.requires_grad = False

            for p in generator.parameters():
                p.requires_grad = True

            fake_logits = discriminator(fake)
            g_loss = criterion(fake_logits, real_labels)
            g_running_loss += g_loss.item()

            optimizer_G.zero_grad()
            g_loss.backward()
            optimizer_G.step()

        g_losses.append(g_running_loss)
        d_losses.append(d_running_loss)

        if g_running_loss < best_g_loss:
            best_g_loss = g_running_loss
            torch.save(generator.state_dict(), generator_path)

        if d_running_loss < best_d_loss:
            best_d_loss = d_running_loss
            torch.save(discriminator.state_dict(), discriminator_path)

        print(
            f"Epoch [{epoch + 1}/{epochs}],  D loss: {d_running_loss / len(train_loader):.4f}  G loss: {g_running_loss / len(train_loader):.4f}"
        )

    torch.save(generator.state_dict(), "./train/gan_generator.pth")
    torch.save(discriminator.state_dict(), "./train/best_gan_discriminator.pth")

    plt.figure(figsize=(10, 5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(g_losses, label="G Loss")
    plt.plot(d_losses, label="D Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()
