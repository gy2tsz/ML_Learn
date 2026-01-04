import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torchvision import models

# Load CIFAR-10 training dataset
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# Load CIFAR-10 validation dataset
val_dataset = datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)


# Question 1: Simple CNN for CIFAR-10 classification
# You're training a small CNN classifier on CIFAR-10.
# The model trains, but loss does not decrease at all, staying around ~2.30 (random-guess level) no matter how long you train.
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, 3)
        self.fc = nn.Linear(32 * 32 * 32, 10)

    def forward(self, x):
        x = self.conv(x)
        x = torch.relu(x)
        x = x.view(-1, 32 * 32 * 32)


net = Net().cuda()
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.1)

# Training loop
for epoch in range(10):
    for imgs, labels in train_loader:  # CIFAR-10
        imgs = imgs.cuda()
        labels = labels.cuda()

        outputs = net(imgs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

# ❌ Bug #1 — optimizer.zero_grad() is missing

# In PyTorch, gradients accumulate by default.
# The loop should clear them each iteration:

# optimizer.zero_grad()

# Without this:

# gradients explode
# updates become nonsense
# loss stays high (~2.30 for CIFAR-10)

# This single bug alone can completely break training.

# ❌ Bug #2 — The fc layer input size is wrong

# You compute:

# Conv2d(3 → 32, kernel 3)
# Input: 32×32 → Output: 30×30

# So the flattened activation should be:
# 32 * 30 * 30 = 28,800

# But the code uses:
# self.fc = nn.Linear(32 * 32 * 32, 10)
# = 32 * 32 * 32 = 32,768 (incorrect)

# This causes:

# Silent incorrect flattening
# Implicit reshape destroying spatial structure
# Wrong feature alignment → poor training
# Sometimes runtime errors if dimensions mismatch

# ❌ Bug #3 — No activation or pooling between conv → fc

# The model is basically:
# Conv → ReLU → Flatten → Linear

# For CIFAR-10, this is too shallow:
# No pooling → huge flatten (30k dims)
# Linear layer dominates → model collapses, easily stuck
# Very unstable with SGD at lr=0.1
# This design leads to random-guess accuracy.

# ❌ Bug #4 — No model.train() call

# If the model has dropout/batchnorm in a different scenario,
# forgetting net.train() causes:

# BatchNorm frozen
# Dropout disabled
# Training fails silently

# Even though this simple model doesn’t have BN/Dropout, interviewers expect you to flag it.

# ❌ Bug #5 — Labels might not be long type

# CrossEntropyLoss requires:
# labels.dtype == torch.long

# If CIFAR loader returns int32 or int64, it's fine.
# If custom loader → fails silently.

# Interviewer expects you to mention dtype issues.

# ❌ Bug #6 — Large LR + no normalization = unstable gradients

# Raw CIFAR-10 images range [0, 255].
# Without normalization:

# Conv layer sees huge variance
# With lr=0.1, SGD explodes quickly
# Loss becomes stuck at ~2.3

# 🧠 Optional but Good to Mention (Interview Bonus Points)
# ⚠️ Missing with torch.no_grad() during evaluation

# (Irrelevant here but common)

# ⚠️ No shuffling in data loader

# Overfits weirdly.

# ⚠️ Flattening with x.view(-1, ...) silently flattens batch incorrectly if shape mismatches.


# Question 2: Loss Going Down, But Accuracy Stuck at ~10%
# You’re training a classifier on CIFAR-10. Training loss decreases nicely, but train and val accuracy stay at ~10% (random guessing).
num_classes = 10


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(64 * 8 * 8, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 64 * 8 * 8)
        return self.classifier(x)


model = SmallCNN().cuda()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(20):
    model.train()
    for images, labels in train_loader:
        images = images.cuda()
        labels = labels.cuda()  # CIFAR-10 labels from dataset

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # evaluation
    correct, total = 0, 0
    model.eval()
    for images, labels in val_loader:
        images = images.cuda()
        labels = labels.cuda()

        outputs = model(images)
        probs = torch.softmax(outputs, dim=0)
        _, predicted = torch.max(probs, 0)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    # print(f"Epoch {epoch} | Loss: {loss.item():.4f}, Acc: {100*correct/total:.2f}%")


# ❌ Bug #1 — Softmax along wrong dimension
# The code does:
# probs = torch.softmax(outputs, dim=0)
# This computes softmax across the batch dimension, mixing different samples together.
# It should be:
# probs = torch.softmax(outputs, dim=1)
# This computes softmax across classes for each sample.

# ❌ Bug #2 — Incorrect argmax dimension
# The code does:
# _, predicted = torch.max(probs, 0)
# This finds the max across the batch dimension,
# mixing different samples together.
# It should be:
# _, predicted = torch.max(probs, 1)
# This finds the predicted class for each sample.

# ❌ Bug #3 — No torch.no_grad() during evaluation
# During evaluation, gradients are not needed.
# Without torch.no_grad():
# Extra memory used for gradient tracking
# Slower evaluation

# ❌ Bug #4 — Broadcasted comparison gives meaningless accuracy
# # predicted: [C]
# # labels:    [B]
# correct += (predicted == labels).sum().item()
# PyTorch will broadcast [C] vs [B] to [B, C].
# You’re counting a bunch of random matches, not per-sample predictions. This can hover around some weird constant (e.g., ~10%) even if model is actually learning.


# Question 3: Loss Not Changing Because Gradients Are Accidentally Killed
# Theme: .detach(), with torch.no_grad(), wrong tensor reuse, missing requires_grad
base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for param in base_model.parameters():
    param.requires_grad = False

num_features = base_model.fc.in_features
base_model.fc = nn.Linear(num_features, 5)  # 5 classes
base_model = base_model.cuda()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(base_model.parameters(), lr=0.01, momentum=0.9)

for epoch in range(5):
    loss = torch.zeros(1).cuda()
    for images, labels in train_loader:
        images = images.cuda()
        labels = labels.cuda()

        with torch.no_grad():
            outputs = base_model(images)

        loss = criterion(outputs.detach(), labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("Epoch:", epoch, "Loss:", loss.item())

# ❌ Bug #1 with torch.no_grad() wraps the forward
# That block disables autograd:
# with torch.no_grad():
#     outputs = base_model(images)
# So outputs has no computation graph → no gradients can flow.

# ❌ Bug #2 - outputs.detach() kills the graph again
# Even if you removed no_grad, this line:
# loss = criterion(outputs.detach(), labels)
# detaches outputs from the graph, so loss.backward() cannot reach the model parameters.

# ❌ Bug #3 - Backbone freezing is fine, but only last layer should be optimized
# You wrote:
# for param in base_model.parameters():
#     param.requires_grad = False
# num_features = base_model.fc.in_features
# base_model.fc = nn.Linear(num_features, 5)  # new head, requires_grad=True
# base_model = base_model.cuda()
# optimizer = torch.optim.SGD(base_model.parameters(), lr=0.01, momentum=0.9)

# This is mostly okay (the new fc has requires_grad=True), but you’re still passing all parameters to the optimizer. Cleaner:
# optimizer = torch.optim.SGD(base_model.fc.parameters(), lr=0.01, momentum=0.9)
# (not a “no learning” bug, just style/perf.)


# Question 4: Exploding / NaN Loss After a Few Batches
# Theme: bad initialization, missing normalization, wrong loss scaling, learning rate too big, mixed precision misuse
# You’re training a transformer-like model for sequence classification. After a few hundred iterations:
# Loss becomes nan
# Gradients explode
# Model outputs saturate
class TinyTransformer(nn.Module):
    def __init__(self, vocab_size=30000, d_model=512, num_layers=4, num_heads=8):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 2)  # binary classification

    def forward(self, x):
        # x: (batch, seq_len)
        x = self.embed(x)  # (batch, seq_len, d_model)
        x = x.transpose(0, 1)  # (seq_len, batch, d_model)
        x = self.encoder(x)  # (seq_len, batch, d_model)
        x = x.mean(dim=0)  # (batch, d_model)
        return self.fc(x)


model = TinyTransformer().cuda()
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

scaler = torch.cuda.amp.GradScaler()

for epoch in range(3):
    model.train()
    loss = torch.zeros(1).cuda()
    for inputs, labels in train_loader:  # inputs: (batch, seq_len)
        inputs = inputs.cuda()
        labels = labels.cuda()

        with torch.cuda.amp.autocast():
            logits = model(inputs)
            loss = criterion(logits, labels) * 1000  # emphasis!

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    print("Epoch:", epoch, "Loss:", loss.item())

# ❌ Bug #1 - Multiplying loss by 1000 + GradScaler → insane effective scaling
# AMP GradScaler already scales the loss internally.
# You manually multiply by 1000, so the scaled loss becomes huge.
# This can push gradients outside floating-point range → inf or nan.
# ✅ Fix: remove the manual * 1000 and let GradScaler do its job:
# loss = criterion(logits, labels)

# ❌ Bug #2 - LR may be too high for this model (lr=1e-3 with deep transformer)
# For transformers with d_model=512, random init, no warmup, Adam 1e-3 can be too aggressive.
# Combined with mixed precision and no clipping → easy to blow up.
# ✅ Fix: lower LR and/or use warmup:
# optimizer = optim.Adam(model.parameters(), lr=5e-4)
# # and/or use a scheduler with warmup steps

# ❌ Bug #3 - No gradient clipping
# Transformers often need clipping:
# ✅ Fix:
# scaler.scale(loss).backward()
# scaler.unscale_(optimizer)            # unscale first
# torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# scaler.step(optimizer)
# scaler.update()

# ❌ Bug #4 - Long sequences or bad tokenization can amplify attention values
# Very long seqs + stacked self-attn → large activations, especially early in training.
# If token IDs aren’t preprocessed properly (e.g., random large IDs), embeddings can be huge.
# ✅ Fix:
# Cap sequence length (truncate).
# Make sure token IDs are in [0, vocab_size) and no garbage values.
# So 4 solid issues:
# Manual *1000 scaling with AMP.
# LR likely too big for this architecture.
# No gradient clipping.
# Potentially long / bad input sequences feeding unstable attention.


# Question 5: Multi-GPU DDP: Training is Correct But Very Slow / Overcounts Data
# Theme: DistributedDataParallel, samplers, batch_size, gradients, randomness
# You switch from single-GPU to DistributedDataParallel (DDP) on 4 GPUs, but:
# Training becomes slower than 1 GPU
# Metrics look suspicious (effective epochs go too fast or too slow)
# Loss curve is noisy and unstable
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def main(rank, world_size):
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

    dataset = MyDataset(...)
    train_loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    model = MyModel().cuda(rank)
    ddp_model = DDP(model, device_ids=[rank])

    optimizer = torch.optim.Adam(ddp_model.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(10):
        ddp_model.train()
        for images, labels in train_loader:
            images = images.cuda(rank, non_blocking=True)
            labels = labels.cuda(rank, non_blocking=True)

            outputs = ddp_model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if rank == 0:
            print(f"[Epoch {epoch}] Loss: {loss.item():.4f}")

    dist.destroy_process_group()


# ❌ Bug #1 - No DistributedSampler
# Each rank sees the entire dataset, independently shuffled:
# Effective batch per step = world_size * batch_size
# But also each epoch processes the dataset world_size times → slower & weird “epoch” semantics.
# ✅ Fix:
# from torch.utils.data.distributed import DistributedSampler
# sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
# train_loader = DataLoader(
#     dataset,
#     batch_size=128,    # per-GPU batch size
#     sampler=sampler,
#     num_workers=4,
#     pin_memory=True,
#     shuffle=False,     # IMPORTANT: sampler handles shuffling
# )

# ❌ Bug #2 - Not calling sampler.set_epoch(epoch)
# Without this, each epoch uses the same shuffling pattern per rank.
# ✅ Fix:
# for epoch in range(10):
#     sampler.set_epoch(epoch)
#     for images, labels in train_loader:
#         ...

# ❌ Bug #3 - Using shuffle=True with DDP
# When you have a DistributedSampler, shuffle=True in DataLoader must be False.
# Otherwise you get double shuffling and unclear sampling patterns.

# ❌ Bug #4 - Wrong expectations about effective batch size / LR
# Per-GPU batch = 128, world size = 4 → global batch = 512.
# If you copy LR from single-GPU training, behavior changes significantly.
# Often you want to scale LR with global batch size or adjust accordingly.


# Question 6: DataLoader / Device / Memory Bugs in Real Training Loop
# Theme: OOMs, CPU/GPU ping-pong, bad pinning, huge memory leak via logging, no grad clearing, etc.
# You’re debugging a production-ish PyTorch loop that slows down over time and eventually OOMs, even though the model and batch size are small.
model = MyModel().cuda()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

train_loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=8,
    pin_memory=False,
)

loss_history = []

for epoch in range(50):
    for batch_idx, batch in enumerate(train_loader):
        inputs = batch["inputs"].cuda()
        targets = batch["targets"].cuda()

        preds = model(inputs)
        loss = criterion(preds, targets)

        loss_history.append(loss)  # keep for plotting

        loss.backward()
        optimizer.step()
        # optimizer.zero_grad()  # accidentally commented out

        if batch_idx % 10 == 0:
            print(epoch, batch_idx, loss.item())

# A❌ Bug #1 - ppending full loss tensors (with graph) to loss_history
# loss_history.append(loss)

# loss is a tensor with attached computation graph.
# Storing it each iteration keeps every graph alive → huge memory growth.
# ✅ Fix:
# loss_history.append(loss.item())  # store plain Python float

# ❌ Bug #2 - Missing optimizer.zero_grad()
# Gradients accumulate every step.
# Gradients get bigger → more memory → possibly OOM and unstable training.
# ✅ Fix:
# optimizer.zero_grad()
# loss.backward()
# optimizer.step()

# ❌ Bug #3 - Performance / subtle issues
# pin_memory=False + .cuda() without non_blocking=True
# Not a correctness bug, but slower:
# ✅ Faster pattern:
# train_loader = DataLoader(
#     dataset,
#     batch_size=64,
#     shuffle=True,
#     num_workers=8,
#     pin_memory=True,
# )
# for ...:
#     inputs = batch["inputs"].cuda(non_blocking=True)
#     targets = batch["targets"].cuda(non_blocking=True)

# ❌ Bug #4 - Potential overkill num_workers=8
# On some systems, too many workers can hurt more than help (context switching, memory).
# Not a logical bug, but relevant if you’re debugging “slows down over time”.


# Question 7: MoCo Contrastive Learning Implementation
# While implementing MoCo for contrastive learning, you notice that the training loss decreases, but the learned representations are poor and do not improve downstream task performance.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MoCo(nn.Module):
    def __init__(self, base_encoder, dim=128, K=65536, m=0.999, T=0.07):
        super(MoCo, self).__init__()
        self.K = K
        self.m = m
        self.T = T

        # create the encoders
        self.encoder_q = base_encoder(num_classes=dim)
        self.encoder_k = base_encoder(num_classes=dim)

        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_k.data.copy_(param_q.data)  # initialize
            param_k.requires_grad = False  # not update by gradient

        # create the queue
        self.register_buffer("queue", torch.randn(dim, K))
        self.queue = F.normalize(self.queue, dim=0)

        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(
            self.encoder_q.parameters(), self.encoder_k.parameters()
        ):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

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
        q = self.encoder_q(im_q)  # queries: NxC
        q = F.normalize(q, dim=1)

        with torch.no_grad():
            self._momentum_update_key_encoder()  # update the key encoder

            k = self.encoder_k(im_k)  # keys: NxC
            k = F.normalize(k, dim=1)

        # compute logits
        # positive logits: Nx1
        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        # negative logits: NxK
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])

        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T

        labels = torch.zeros(logits.size(0), dtype=torch.long).to(device)

        self._dequeue_and_enqueue(k)

        return logits, labels


def concat_all_gather(tensor):
    tensors_gather = [
        torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output


# ❌ Bug #1 — Not normalizing embeddings
# Without normalization:
# Dot product is not cosine similarity
# Similarity scale varies wildly
# Training becomes unstable
# Normalization is crucial for contrastive learning.

# ❌ Bug #2 — Incorrect momentum update
# If the momentum update is incorrect:
# Key encoder drifts too far from query encoder
# Keys become stale, reducing positive pair quality
# Representations degrade over time
# Proper momentum update is essential.

# ❌ Bug #3 — Not detaching key encoder outputs
# If key encoder outputs are not detached:
# Gradients flow into key encoder
# Key encoder updates via backprop, breaking momentum mechanism
# Training becomes unstable
# Detaching is necessary to maintain correct updates.

# ❌ Bug #4 — Incorrect queue management
# If the queue is not updated correctly:
# Old keys remain in the queue too long
# Reduces diversity of negative samples
# Leads to poor representation learning
# Proper enqueue/dequeue logic is vital.

# ❌ Bug #5 — Using inappropriate base encoder
# Using a base encoder not suited for the data:
# Poor feature extraction
# Limits representation quality
# Choose architectures proven effective for the domain.


# Question 4: Implementing Multi-Task Losses for Vision-Language Models
# You are implementing a vision-language model that combines image and text modalities. You need to implement multi-task loss functions,
# including Image-Text Contrastive (ITC) loss, Image-Text Matching (ITM) loss, and Masked Language Modeling (MLM) loss.
# However, during training, you notice that the model is not converging well, and the losses are not behaving as expected.
"""Image-Text Contrastive (ITC) Loss (like CLIP)
"""
# Assume batch size = N
batch_size = 4
embed_dim = 512
# Fake embeddings from image and text encoders (normalized)
image_embeds = F.normalize(torch.randn(batch_size, embed_dim), dim=-1)
text_embeds = F.normalize(torch.randn(batch_size, embed_dim), dim=-1)
# Similarity matrix: [N, N]
logits_per_image = image_embeds @ text_embeds.T
logits_per_text = text_embeds @ image_embeds.T
# Ground truth: diagonal is the correct match
labels = torch.arange(batch_size).to(logits_per_image.device)
# Cross-entropy loss
loss_i2t = F.cross_entropy(logits_per_image, labels)
loss_t2i = F.cross_entropy(logits_per_text, labels)
contrastive_loss = (loss_i2t + loss_t2i) / 2
print("Image-Text Contrastive Loss:", contrastive_loss.item())

"""Image-Text Matching (ITM) Loss
"""
batch_size = 4
hidden_size = 768
# Fake [CLS] outputs from multimodal transformer
cls_output = torch.randn(batch_size, hidden_size)
# Binary classification head
itm_head = nn.Linear(hidden_size, 2)
logits = itm_head(cls_output)
# Labels: 1 for matched pairs, 0 for mismatches
labels = torch.tensor([1, 0, 1, 0])  # example ground truth
itm_loss = F.binary_cross_entropy_with_logits(logits, labels)
print("Image-Text Matching Loss:", itm_loss.item())

"""Masked Language Modeling (MLM) Loss
"""


class MLMLoss(nn.Module):
    def __init__(self, ignore_index=-100):
        """
        ignore_index: token ID to ignore in loss computation
                      (-100 is default in HuggingFace)
        """
        super().__init__()
        self.ignore_index = ignore_index
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, prediction_scores, target_ids):
        """
        prediction_scores: [batch_size, seq_len, vocab_size]
        target_ids: [batch_size, seq_len]
        """
        batch_size, seq_len, vocab_size = prediction_scores.size()
        loss = self.loss_fct(
            prediction_scores.view(-1, vocab_size), target_ids.view(-1)
        )
        return loss


# Example usage
vocab_size = 30522  # e.g., BERT vocab size
seq_len = 16
batch_size = 4
# Fake prediction scores and target ids
prediction_scores = torch.randn(batch_size, seq_len, vocab_size)
target_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
# Randomly mask some tokens
mask = torch.rand(batch_size, seq_len) < 0.15
target_ids = target_ids.masked_fill(~mask, -100)  # -100 is ignore_index
mlm_loss_fn = MLMLoss(ignore_index=-100)
mlm_loss = mlm_loss_fn(prediction_scores, target_ids)
print("Masked Language Modeling Loss:", mlm_loss.item())


# Question 5: Variational Autoencoder (VAE) Loss Implementation
# You are implementing a Variational Autoencoder (VAE) for image generation. During training, you notice that the reconstruction quality is poor,
# and the latent space does not seem to capture meaningful features. You suspect that there might be issues with the loss function implementation.
class VAE(nn.Module):
    def __init__(self, latent_dim=20):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),  # 28x28 -> 14x14
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 14x14 -> 7x7
            nn.ReLU(inplace=True),
        )
        self.enc_out_dim = 64 * 7 * 7
        self.fc_mu = nn.Linear(self.enc_out_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.enc_out_dim, latent_dim)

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


def vae_loss(recon_logits, input_imgs, mu, logvar):
    # Reconstruction loss (BCE)
    recon_loss = F.binary_cross_entropy_with_logits(
        recon_logits, input_imgs, reduction="sum"
    )
    # KL Divergence
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss


# Example usage
vae = VAE(latent_dim=20)
input_imgs = torch.randn(8, 1, 28, 28)  # batch of 8 grayscale images
recon_logits, mu, logvar = vae(input_imgs)
loss = vae_loss(recon_logits, input_imgs, mu, logvar)
print("VAE Loss:", loss.item())

# ❌ Bug #1 — Incorrect reconstruction loss reduction
# Using reduction='mean' instead of 'sum':
# Scales loss incorrectly
# KL term becomes negligible
# Leads to poor latent space learning
# Use reduction='sum' for proper scaling.

# ❌ Bug #2 — Missing KL divergence term
# Omitting KL term:
# Latent space collapses
# Model ignores latent variables
# Poor generative quality
# Always include KL divergence in VAE loss.

# ❌ Bug #3 — Incorrect KL divergence formula
# Using incorrect KL formula:
# Miscomputes divergence
# Leads to unstable training
# Use correct formula: -0.5 * sum(1 + logvar - mu^2 - exp(logvar)).

# ❌ Bug #4 — Not using logits for reconstruction loss
# Applying sigmoid before BCE:
# Loss becomes less stable
# Slows convergence
# Use binary_cross_entropy_with_logits directly on logits.

# ❌ Bug #5 — Not reparameterizing correctly
# Incorrect reparameterization:
# Latent variables not sampled properly
# Breaks backpropagation
# Use z = mu + eps * std with eps ~ N(0,1).

# ❌ Bug #6 — Ignoring batch size in loss computation
# Not averaging loss over batch:
# Loss scale varies with batch size
# Makes hyperparameter tuning difficult
# Average loss over batch for consistency.


# Question 6: Vision Transformer (ViT) Implementation Issues
# You are implementing a Vision Transformer (ViT) model for image classification. During training, you observe that the model is not learning effectively,
# and the training accuracy remains low. You suspect there might be issues with the ViT implementation.
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super(PatchEmbedding, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)  # [B, embed_dim, H/patch_size, W/patch_size]
        x = x.flatten(2)  # [B, embed_dim, num_patches]
        x = x.transpose(1, 2)  # [B, num_patches, embed_dim]
        return x


class ViT(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=1000,
        embed_dim=768,
        depth=12,
        num_heads=12,
    ):
        super(ViT, self).__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 1 + self.patch_embed.num_patches, embed_dim)
        )
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads),
            num_layers=depth,
        )
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.transformer(x)
        cls_output = x[:, 0]
        logits = self.head(cls_output)
        return logits


# Example usage
vit = ViT(img_size=224, patch_size=16, in_chans=3, num_classes=1000)
input_imgs = torch.randn(8, 3, 224, 224)  # batch of 8 RGB images
logits = vit(input_imgs)
print("ViT Logits Shape:", logits.shape)

# ❌ Bug #1 — Incorrect patch embedding
# If patch embedding is incorrect:
# Patches overlap or miss pixels
# Model fails to capture spatial structure
# Leads to poor learning
# Ensure correct kernel size and stride in Conv2d.

# ❌ Bug #2 — Missing cls token concatenation
# Without cls token:
# No global representation for classification
# Model struggles to aggregate patch info
# Results in low accuracy
# Always prepend cls token to patch embeddings.

# ❌ Bug #3 — Incorrect positional encoding addition
# If positional encodings are not added correctly:
# Model cannot learn spatial relationships
# Leads to poor feature extraction
# Always add pos_embed to patch embeddings.

# ❌ Bug #4 — Not using LayerNorm in Transformer layers
# Missing LayerNorm:
# Training becomes unstable
# Model fails to converge
# Always include LayerNorm in Transformer architecture.

# ❌ Bug #5 — Incorrect head dimension
# If head dimension does not match embed_dim:
# Mismatched dimensions cause runtime errors
# Model cannot learn effectively
# Ensure head input dimension matches Transformer output dimension.

# ❌ Bug #6 — Not using dropout in Transformer layers
# Without dropout:
# Model overfits quickly
# Generalization to validation set suffers
# Include dropout for regularization in Transformer layers.
