import torch
import torch.nn as nn
import torch.nn.functional as F


class Basic3DBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, stride, padding, pool, relu=False
    ):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride, padding, bias=False
        )
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()
        self.pool = pool

    def forward(self, x):
        return self.pool(self.relu(self.bn(self.conv(x))))


class BasicI3D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.blocks = nn.Sequential(
            Basic3DBlock(
                in_channels,
                64,
                (3, 7, 7),
                (1, 2, 2),
                (1, 3, 3),
                nn.MaxPool3d((1, 3, 3), (1, 2, 2), (0, 1, 1)),
                True,
            ),
            Basic3DBlock(64, 128, 3, 1, 1, nn.MaxPool3d(2, 2)),
            Basic3DBlock(128, 256, 3, 1, 1, nn.MaxPool3d(2, 2)),
            Basic3DBlock(256, 512, 3, 1, 1, nn.AdaptiveAvgPool3d((1, 1, 1))),
            nn.Flatten(),
            nn.Dropout(0.5),
        )

    def forward(self, x):
        return self.blocks(x)


class TwoStreamI3D(nn.Module):
    def __init__(self, num_classes=101, flow_channels=10, fused="avg"):
        super().__init__()
        self.rgb_stream = BasicI3D(3)
        self.flow_stream = BasicI3D(flow_channels)
        self.fused = fused

        if fused == "avg":
            self.classifier = nn.Linear(512, num_classes)
        elif fused == "concat":
            self.classifier = nn.Linear(512, num_classes)
        else:
            self.classifier = nn.Identity()

    def forward(self, rgb, flow):
        """
        rgb:  (B, 3, T, H, W)
        flow: (B, 2, T, H, W) — (u,v) flow fields stacked over T
        """
        rgb_feat = F.normalize(self.rgb_stream(rgb), dim=1, eps=1e-6)
        flow_feat = F.normalize(self.flow_stream(flow), dim=1, eps=1e-6)

        if self.fusion == "avg":
            fused_feat = (rgb_feat + flow_feat) / 2
        elif self.fusion == "concat":
            fused_feat = torch.cat((rgb_feat, flow_feat), dim=1)
        else:
            raise ValueError("Unsupported fusion method")

        return self.classifier(fused_feat)
