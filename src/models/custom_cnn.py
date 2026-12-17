from torch import nn


class CustomCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        layers = []
        channels = 3
        for width in (32, 64, 128, 256):
            layers.extend([
                nn.Conv2d(channels, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(0.5), nn.Linear(channels, num_classes))

    def forward(self, images):
        return self.head(self.features(images))
