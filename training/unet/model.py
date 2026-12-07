import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels=1, base=16):
        super().__init__()

        channels = [
            base,
            base * 2,
            base * 4,
            base * 8,
        ]

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.upsamplers = nn.ModuleList()

        self.pool = nn.MaxPool2d(2)

        current = in_channels

        for channel in channels:
            self.encoders.append(
                DoubleConv(current, channel)
            )
            current = channel

        self.bottleneck = DoubleConv(
            channels[-1],
            channels[-1] * 2,
        )

        current = channels[-1] * 2

        for channel in reversed(channels):
            self.upsamplers.append(
                nn.ConvTranspose2d(
                    current,
                    channel,
                    kernel_size=2,
                    stride=2,
                )
            )

            self.decoders.append(
                DoubleConv(channel * 2, channel)
            )

            current = channel

        self.output = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x):
        skips = []

        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for up, decoder, skip in zip(
            self.upsamplers,
            self.decoders,
            reversed(skips),
        ):
            x = up(x)

            # Skip Connection
            x = torch.cat([x, skip], dim=1)

            x = decoder(x)

        return self.output(x)