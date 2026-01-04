import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, input_channel, output_channel, stride=1, is_last=False):
        super().__init__()
        self.is_last = is_last
        self.conv1 = nn.Conv2d(
            input_channel,
            output_channel,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.batch_norm1 = nn.BatchNorm2d(output_channel)
        self.conv2 = nn.Conv2d(
            output_channel,
            output_channel,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.batch_norm2 = nn.BatchNorm2d(output_channel)

        if stride != 1 or input_channel != output_channel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    input_channel,
                    output_channel,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(output_channel),
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x):
        x = self.batch_norm1(self.conv1(x))
        x = F.relu(x)
        x = self.batch_norm2(self.conv2(x))
        x += self.shortcut(x)

        if self.is_last:
            return x
        else:
            return F.relu(x)


class BottleneckBlock(nn.Module):
    expansion = 4

    def __init__(self, input_channel, output_channel, stride=1, is_last=False):
        super().__init__()
        self.is_last = is_last
        self.conv1 = nn.Conv2d(input_channel, output_channel, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(
            output_channel,
            output_channel,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.conv3 = nn.Conv2d(
            output_channel, output_channel * self.expansion, kernel_size=1, bias=False
        )
        self.batch_norms = [nn.BatchNorm2d(output_channel) for _ in range(3)]

        if stride != 1 or input_channel != output_channel * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    input_channel,
                    output_channel,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(output_channel),
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x):
        x = self.batch_norms[0](self.conv1(x))
        x = F.relu(x)
        x = self.batch_norms[1](self.conv2(x))
        x = F.relu(x)
        x = self.batch_norms[2](self.conv3(x))
        x += self.shortcut(x)

        if self.is_last:
            return x
        else:
            return F.relu(x)


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, input_channel=3, zero_init_residual=False):
        super().__init__()

        self.input_channel = input_channel
        self.conv = nn.Conv2d(
            input_channel, input_channel, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.batch_norm = nn.BatchNorm2d(input_channel)
        self.layer1 = self.make_layer(block, num_blocks[0], 64, stride=1)
        self.layer2 = self.make_layer(block, num_blocks[1], 128, stride=2)
        self.layer3 = self.make_layer(block, num_blocks[2], 256, stride=2)
        self.layer4 = self.make_layer(block, num_blocks[3], 512, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BottleneckBlock):
                    nn.init.constant_(m.batch_norms[2].weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.batch_norm2.weight, 0)

    def forward(self, x):
        x = F.relu(self.batch_norm(self.conv(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
        return torch.flatten(x, 1)

    def make_layer(self, block, num_block, output_channel, stride):
        strides = stride + [1] * (num_block - 1)
        layers = nn.Sequential()
        for i in range(num_block):
            layers.append(block(self.input_channel, output_channel, strides[i]))
            self.input_channel *= block.expansion

        return layers
