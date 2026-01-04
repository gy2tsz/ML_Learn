import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Image-Text Contrastive (ITC) Loss (like CLIP)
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

"""
Image-Text Matching (ITM) Loss
"""
from torch import nn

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

"""
Masked Language Modeling (MLM) Loss
"""


class MLMLoss(nn.Module):
    def __init__(self, ignore_index=-100):
        """
        ignore_index: token ID to ignore in loss computation
                      (-100 is default in HuggingFace)
        """
        super().__init__()
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits, labels):
        """
        logits: [batch_size, seq_len, vocab_size]
        labels: [batch_size, seq_len] with masked token IDs,
                and ignore_index for non-masked tokens
        """
        # Flatten: CrossEntropyLoss expects (N, C) and (N)
        loss = self.loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        return loss


# ---------------- Example usage ----------------
batch_size, seq_len, vocab_size = 2, 6, 30522
torch.manual_seed(0)

# Simulated model outputs
logits = torch.randn(batch_size, seq_len, vocab_size)

# Example labels: non-masked positions get ignore_index (-100)
labels = torch.tensor(
    [[-100, 2057, -100, -100, 1024, -100], [-100, -100, 2023, -100, -100, 4025]]
)

mlm_loss_fn = MLMLoss(ignore_index=-100)
loss = mlm_loss_fn(logits, labels)
print(f"MLM Loss: {loss.item():.4f}")
