"""Within-customer cross-head attention with nominal inverse propensity weighting."""

import torch
from torch import nn
from torch.nn import functional as F


class CHAUNPaper(nn.Module):
    """Sections4.1.1--4.1.4; not author code or RA-IPS.

    All supplied columns are existing numeric encodings. Learned diagonal affine,
    one ReLU layer per branch, independent biased Q/K/V and output projections,
    unscaled attention as printed. Paper leaves projection biases unspecified.
    """

    def __init__(self, input_dim, width=64):
        super().__init__()
        self.norm = nn.BatchNorm1d(input_dim)
        self.affine_scale = nn.Parameter(torch.ones(input_dim))
        self.affine_bias = nn.Parameter(torch.zeros(input_dim))
        self.prop = nn.Sequential(nn.Linear(input_dim, width), nn.ReLU(), nn.Linear(width, 1))
        self.control = nn.Sequential(nn.Linear(input_dim, width), nn.ReLU())
        self.treated = nn.Sequential(nn.Linear(input_dim, width), nn.ReLU())
        self.q = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.k = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.v = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.out = nn.ModuleList([nn.Linear(width, 1) for _ in range(2)])

    def forward(self, x):
        shared = self.norm(x) * self.affine_scale + self.affine_bias
        h = (self.control(shared), self.treated(shared))
        q = torch.stack([self.q[i](h[i]) for i in range(2)], dim=1)
        k = torch.stack([self.k[i](h[i]) for i in range(2)], dim=1)
        v = torch.stack([self.v[i](h[i]) for i in range(2)], dim=1)
        attention = torch.softmax(q @ k.transpose(1, 2), dim=-1)
        fused = attention @ v
        logits = torch.cat([self.out[i](fused[:, i]) for i in range(2)], dim=1)
        prop_logit = self.prop(shared).squeeze(-1)
        return logits, prop_logit, attention

    @staticmethod
    def loss_terms(logits, prop_logit, t, y):
        p = torch.sigmoid(prop_logit)
        if not torch.isfinite(p).all() or not ((p > 0) & (p < 1)).all():
            raise FloatingPointError("Saturated propensity; no clipping or automatic retry")
        detached = p.detach()
        outcome = F.binary_cross_entropy_with_logits(logits, y[:, None].expand_as(logits), reduction="none")
        ips = (t * outcome[:, 1] / detached + (1 - t) * outcome[:, 0] / (1 - detached)).mean()
        prop = F.binary_cross_entropy_with_logits(prop_logit, t)
        reg = ((t / p).mean() - 1).square() + (((1 - t) / (1 - p)).mean() - 1).square()
        return ips, prop, reg

    def criterion(self, logits, prop_logit, t, y):
        ips, prop, reg = self.loss_terms(logits, prop_logit, t, y)
        return ips + prop + reg
