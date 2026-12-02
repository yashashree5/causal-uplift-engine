"""Binary-outcome KANITE-MMD adaptation for the randomized X5 campaign."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SplineLayer(nn.Module):
    """Sum learned univariate edge functions on a fixed, uniform cubic B-spline grid."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.register_buffer("centers", torch.arange(-4, 5, dtype=torch.float32))
        self.weights = nn.Parameter(torch.empty(outputs, inputs * len(self.centers)))
        nn.init.normal_(self.weights, std=0.35 / math.sqrt(inputs))

    def basis(self, x):
        # Seven interior grid points on [-1, 1], with one extra center at each end.
        # At the boundaries all other centers have zero cubic basis weight.
        distance = (3 * x.unsqueeze(-1) - self.centers).abs()
        inner = (4 - 6 * distance.square() + 3 * distance.pow(3)) / 6
        outer = (2 - distance).clamp_min(0).pow(3) / 6
        return torch.where(distance < 1, inner, outer).flatten(1)

    def forward(self, x):
        return F.linear(self.basis(x), self.weights)


class KaniteMMD(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.input_layer = SplineLayer(inputs, 16)
        self.representation = SplineLayer(16, 8)
        # Each row of this final KAN layer is an independent treatment head.
        self.heads = SplineLayer(8, 2)

    def forward(self, input_basis):
        hidden = F.linear(input_basis, self.input_layer.weights).tanh()
        representation = self.representation(hidden).tanh()
        return self.heads(representation).sigmoid(), representation


def mmd_squared(z, treatment):
    """Exact biased MMD squared for k(a,b) = (1 + a.b / dim)^2."""
    n1 = treatment.sum()
    n0 = len(treatment) - n1
    weight = treatment / n1.clamp_min(1) - (1 - treatment) / n0.clamp_min(1)
    weighted = z * weight[:, None]
    width = z.shape[1]
    distance = 2 * weighted.sum(0).square().sum() / width
    distance = distance + (z.T @ weighted).square().sum() / width**2
    return torch.where((n1 > 0) & (n0 > 0), distance, 0.0)


def objective(probabilities, representation, treatment, outcome):
    p0, p1 = probabilities.unbind(dim=1)
    factual = torch.lerp(p0, p1, treatment)
    return F.mse_loss(factual, outcome) + 0.1 * mmd_squared(representation, treatment)
