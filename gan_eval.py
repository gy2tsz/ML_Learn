from gan_train import Generator, noise_dim
import torch
import matplotlib.pyplot as plt


if __name__ == "__main__":
    generator_path = "./train/best_gan_generator.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load models
    generator = Generator()
    generator.load_state_dict(torch.load(generator_path, map_location=device))

    # generate synthetic data
    noise = torch.randn(16, noise_dim).to(device)
    fake_images = generator(noise).cpu().detach().numpy()

    # Plot results
    fig, axes = plt.subplots(4, 4, figsize=(6, 6))
    for i, ax in enumerate(axes.flatten()):
        ax.imshow(fake_images[i].squeeze(), cmap="gray")
        ax.axis("off")
    plt.show()
