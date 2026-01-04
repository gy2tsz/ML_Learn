import torch
from torch import nn
from torchvision.models import resnet50

"""
models.resnet50(pretrained=True).children()

[0] Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
[1] BatchNorm2d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
[2] ReLU(inplace=True)
[3] MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
[4] Sequential(  # layer1
    (0): Bottleneck(...)
    ...
)
[5] Sequential(  # layer2
    ...
)
[6] Sequential(  # layer3
    ...
)
[7] Sequential(  # layer4
    ...
)
[8] AdaptiveAvgPool2d(output_size=(1, 1))
[9] Linear(in_features=2048, out_features=1000, bias=True)

"""


class DETR(nn.Module):
    def __init__(
        self, num_classes, hidden_dim, nheads, num_encoder_layers, num_decoder_layers
    ):
        super().__init__()

        # take only convolutional layers from ResNet-50
        self.backbone = nn.Sequential(*list(resnet50(pretrained=True).children())[:-2])
        self.conv = nn.Conv2d(2048, hidden_dim, 1)
        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=nheads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
        )
        self.linear_class = nn.Linear(hidden_dim, num_classes + 1)
        self.linear_box = nn.Linear(hidden_dim, 4)
        self.query_pos = nn.Parameter(torch.rand(100, hidden_dim))
        self.row_embed = nn.Parameter(torch.rand(50, hidden_dim // 2))
        self.col_embed = nn.Parameter(torch.rand(50, hidden_dim // 2))

    def forward(self, x):
        x = self.backbone(x)
        h = self.conv(x)
        H, W = h[-2:]
        pos = (
            torch.cat(
                [
                    self.col_embed[:W].unsqueeze(0).repeat(H, 1, 1),
                    self.row_embed[:H].unsqueeze(1).repeat(1, W, 1),
                ],
                dim=-1,
            )
            .flatten(0, 1)
            .squeeze(1)
        )
        h = self.transformer(
            pos + h.flatten(2).permute(2, 0, 1), self.query_pos.unsqueeze(1)
        )
        return torch.softmax(self.linear_class(h), dim=1), self.linear_box(h).sigmoid()


"""
!!! transformer block expects the input in the order of (sequence_len, batch_size, embed_dim) in PyTorch !!!
loss = λ_cls * CE_loss + λ_box * L1_loss + λ_giou * GIoU_loss
"""

encoder_layer = nn.TransformerEncoderLayer(d_model=512, nhead=6)
encoder = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=4)

decoder_layer = nn.TransformerDecoderLayer(d_model=512, nhead=6)
decoder = nn.TransformerDecoder(decoder_layer=decoder_layer, num_layers=4)
