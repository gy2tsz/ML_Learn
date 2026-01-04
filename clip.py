import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel, GPT2Model, GPT2Tokenizer


class CLIPModel(nn.Module):
    def __init__(
        self,
        image_model_name="google/vit-base-patch16-224",
        text_model_name="gpt2",
        embed_dim=512,
    ):
        super().__init__()

        self.image_encoder = ViTModel.from_pretrained(image_model_name)
        self.image_proj = nn.Linear(self.image_encoder.config.hidden_size, embed_dim)

        self.text_encoder = GPT2Model.from_pretrained(text_model_name)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, embed_dim)

        # freeze the base models
        for param in self.image_encoder.parameters():
            param.requires_grad = False

        for param in self.text_encoder.parameters():
            param.requires_grad = False

    def forward(self, image_inputs, text_inputs, attention_mask):
        image_outputs = self.image_encoder(pixel_values=image_inputs)
        image_cls = image_outputs.last_hidden_state[:, 0]  # use cls token
        image_embed = F.normalize(self.image_proj(image_cls), dim=-1)

        text_outputs = self.text_encoder(
            input_ids=text_inputs, attention_mask=attention_mask
        )
        with torch.no_grad():
            hidden_states = text_outputs.last_hidden_state  # [N, seq_len, hidden_dim]
        masked_hidden = hidden_states * attention_mask.unsqueeze(-1)
        text_cls = masked_hidden.sum(dim=1) / attention_mask.sum(
            dim=1, keepdim=True
        )  # mean pooling, [N, hidden_dim]
        text_embed = F.normalize(self.text_proj(text_cls), dim=-1)

        return image_embed, text_embed


def clip_loss(image_embed, text_embed, temp=0.07):  # ITC loss
    logits = image_embed @ text_embed.T  # dot product as cosine similarity
    logits = logits / temp
    labels = torch.arange(logits.size(0)).to(logits.device)
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    return (loss_i2t + loss_t2i) / 2


from transformers import ViTFeatureExtractor

# Initialize tokenizers and model
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # GPT2 has no pad token

feature_extractor = ViTFeatureExtractor.from_pretrained("google/vit-base-patch16-224")
model = CLIPModel().cuda()

# Dummy inputs
from PIL import Image
import requests
from io import BytesIO

# Load image
response = requests.get("https://picsum.photos/224", stream=True)
img = Image.open(BytesIO(response.content)).convert("RGB")
inputs_img = feature_extractor(images=img, return_tensors="pt")

# Tokenize text
texts = ["a random photo", "an example of contrastive learning"]
inputs_text = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)

# Forward pass
image_features, text_features = model(
    image_pixel_values=inputs_img["pixel_values"].cuda(),
    input_ids=inputs_text["input_ids"].cuda(),
    attention_mask=inputs_text["attention_mask"].cuda(),
)

# Compute loss
loss = clip_loss(image_features, text_features)
print("CLIP loss:", loss.item())
