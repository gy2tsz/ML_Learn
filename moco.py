import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch import no_grad
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def concat_all_gather(tensor: torch.Tensor):
    # for single GPU training, this just returns the tensor
    return tensor


class MoCo(nn.Module):
    def __init__(self, base_encoder, dim=128, K=4096, m=0.999, T=0.07):
        super().__init__()

        self.K = K
        self.m = m
        self.T = T

        # encoders
        self.encoder_q = base_encoder
        self.encoder_q.fc = nn.Linear(self.encoder_q.fc.in_features, dim)
        self.encoder_k = copy.deepcopy(self.encoder_q)

        # freeze key encoder parameters
        for param in self.encoder_k.parameters():
            param.requires_grad = False

        # queue
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_k.data = param_k.data * self.m + param_q.data * (1 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        keys = concat_all_gather(keys)  # needed if using DDP

        batch_size = keys.size(0)
        ptr = int(self.queue_ptr)
        if ptr + batch_size > self.K:
            overflow = (ptr + batch_size) - self.K
            self.queue[:, ptr:] = keys[: batch_size - overflow].T
            self.queue[:, :overflow] = keys[batch_size - overflow :].T
        else:
            self.queue[:, ptr : ptr + batch_size] = keys.T
        self.queue_ptr = (ptr + batch_size) % self.K

    def forward(self, im_q, im_k):
        # compute query features
        q = self.encoder_q(im_q)
        q = F.normalize(q, dim=1)

        # compute key features
        with no_grad():
            self._momentum_update_key_encoder()
            k = self.encoder_k(im_k)
            k = F.normalize(k, dim=1)

        # positive logits: Nx1
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        # negative logits: NxK
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])

        # logits: Nx(1+K)
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T

        # labels: positives are the 0-th
        labels = torch.zeros(logits.size(0), dtype=torch.long).to(device)

        # dequeue and enqueue
        self._dequeue_and_enqueue(k)

        return logits, labels


class TwoCropsTransform:
    def __init__(self, base_transform):
        self.base_transform = base_transform

    def __call__(self, x):
        return self.base_transform(x), self.base_transform(x)


# Apply it to the CIFAR-10 dataset
transform = TwoCropsTransform(
    transforms.Compose(
        [
            transforms.RandomResizedCrop(32),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
)

train_data = datasets.CIFAR10(
    root="./data/", train=True, download=True, transform=transform
)
train_loader = DataLoader(train_data, batch_size=128, shuffle=True)

# Create MoCo with a ResNet18 base encoder
res18 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model = MoCo(res18).to(device)

optimizer = optim.AdamW(model.encoder_q.parameters(), lr=0.03)

epochs = 10
model.train()

for epoch in range(epochs):
    running_loss = 0
    for (im_q, im_k), _ in train_loader:
        im_q = im_q.to(device)
        im_k = im_k.to(device)

        logits, labels = model(im_q, im_k)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch}/{epochs}], loss = {(running_loss / len(train_loader)):.4f}")
