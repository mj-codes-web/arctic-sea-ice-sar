import torch
import torch.nn as nn


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
        nn.MaxPool2d(2))


class IcebergCNN(nn.Module):
    """CNN on 3-channel SAR chips (HH, HV, HH-HV) plus incidence angle."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(128 + 1, 64), nn.ReLU(),
                                  nn.Dropout(0.4), nn.Linear(64, 1))

    def forward(self, x, angle):
        f = self.features(x)
        return self.head(torch.cat([f, angle.unsqueeze(1)], dim=1)).squeeze(1)
