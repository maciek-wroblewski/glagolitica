import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Convolutional block:
    Conv2D -> BatchNorm -> ReLU -> MaxPooling
    """

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.MaxPool2d(kernel_size=2)
        )

    def forward(self, x):
        return self.block(x)


class GlagoliticaCNN(nn.Module):

    def __init__(self, num_classes=20):

        super().__init__()

        self.features = nn.Sequential(

            ConvBlock(1, 32),

            ConvBlock(32, 64),

            ConvBlock(64, 128)
        )

        self.classifier = nn.Sequential(

            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),

            nn.Dropout(p=0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x
