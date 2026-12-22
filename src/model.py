"""1D CNNs for Kepler TCE classification."""

import torch
from torch import nn


def conv_block(c_in, c_out, pool):
    return [nn.Conv1d(c_in, c_out, 5, padding=2), nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(pool)]


def branch(width, pool):
    return nn.Sequential(
        *conv_block(1, width, pool),
        *conv_block(width, width * 2, pool),
        *conv_block(width * 2, width * 4, 1),
        nn.AdaptiveAvgPool1d(8),
        nn.Flatten(),
    )


class ViewCNN(nn.Module):
    """Global and/or local view branches into one planet logit. `views` selects the ablation."""

    def __init__(self, views=("glob", "loc"), width=12, dropout=0.4):
        super().__init__()
        self.views = views
        self.glob = branch(width, 5) if "glob" in views else None
        self.loc = branch(width, 2) if "loc" in views else None
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(len(views) * width * 4 * 8, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )

    def forward(self, glob, loc):
        feats = []
        if self.glob is not None:
            feats.append(self.glob(glob))
        if self.loc is not None:
            feats.append(self.loc(loc))
        return self.head(torch.cat(feats, dim=1)).squeeze(1)

