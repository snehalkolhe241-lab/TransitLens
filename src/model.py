"""Two-view 1D CNN for Kepler TCE classification."""

import torch
from torch import nn


class TwoViewCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.glob = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(5),
            nn.Conv1d(8, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(5),
            nn.AdaptiveAvgPool1d(16),
        )
        self.loc = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(8, 16, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.head = nn.Sequential(
            nn.Linear(16 * 16 * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, glob, loc):
        g = self.glob(glob).flatten(1)
        l = self.loc(loc).flatten(1)
        return self.head(torch.cat([g, l], dim=1)).squeeze(1)
