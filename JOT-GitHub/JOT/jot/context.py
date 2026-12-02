"""Prototype-guided normal feature reconstruction and dense single-frame scoring."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .features import cosine_distances
from .data import normalize


PROJECTED = 48
GROUPS = 2
CONTEXT_WIDTH = 48
DETAIL_WIDTH = 32
RINGS = ((3, 7), (7, 13))


def quantiles(values, levels):
    pixels = values.float().flatten(2)
    q = pixels.new_tensor(levels)
    return torch.quantile(pixels, q, dim=-1).unsqueeze(-1).unsqueeze(-1)


def relative(values, floor):
    lower, median, upper = quantiles(values, (0.15, 0.50, 0.85))
    scale = (0.5 * (upper - lower)).clamp_min(floor)
    return ((values - median) / scale).clamp(-12, 12)


def box_average(values, window):
    return F.avg_pool2d(values, window, stride=1, padding=window // 2, count_include_pad=False)


def ring_average(values, reliability, inner, outer):
    combined = torch.cat((values * reliability, reliability), dim=1)
    def pool_sum(window):
        return F.avg_pool2d(combined, window, stride=1, padding=window // 2,
                            count_include_pad=True) * window**2

    ring = pool_sum(outer) - pool_sum(inner)
    return ring[:, :-1] / ring[:, -1:].clamp_min(1e-4)


def dense_texture(rgb):
    """Signed color residuals and within-cell texture variation at half patch stride."""
    color = torch.stack((0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2],
                         rgb[:, 0] - rgb[:, 1], rgb[:, 2] - rgb[:, 1]), dim=1)
    tone = F.avg_pool2d(color, 7)
    std = (F.avg_pool2d(color.square(), 7) - tone.square()).clamp_min(1e-8).sqrt()
    near = box_average(tone, 3)
    far = box_average(tone, 9)
    values = torch.cat((tone - near, near - far, far - box_average(tone, 17), std.log()), dim=1)
    scale_floor = values.new_tensor([0.003] * 9 + [0.12] * 3)[None, :, None, None]
    return relative(values, scale_floor)


def resize_like(values, reference):
    return F.interpolate(values, size=reference.shape[-2:], mode="bilinear", align_corners=False)


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, groups=width),
            nn.Conv2d(width, width, 1), nn.GroupNorm(8, width), nn.SiLU(),
        )

    def forward(self, x):
        return x + self.mix(x)


@dataclass
class ContextOutput:
    correction: torch.Tensor
    logit: torch.Tensor
    normal_error: torch.Tensor


class ContextHead(nn.Module):
    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(701)
        compress = torch.linalg.qr(torch.randn(768, PROJECTED, generator=generator)).Q
        self.register_buffer("projection", compress)
        width = GROUPS * PROJECTED
        self.reconstruct = nn.Sequential(
            nn.Conv2d(3 * width, 96, 1), nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Conv2d(96, width, 1),
        )
        nn.init.zeros_(self.reconstruct[-1].weight)
        nn.init.zeros_(self.reconstruct[-1].bias)
        self.semantic = nn.Sequential(
            nn.Conv2d(15, CONTEXT_WIDTH, 1), nn.GroupNorm(8, CONTEXT_WIDTH), nn.SiLU(),
            ResidualBlock(CONTEXT_WIDTH, 1), ResidualBlock(CONTEXT_WIDTH, 2),
        )
        self.readout = nn.Sequential(
            nn.Conv2d(CONTEXT_WIDTH + 12, DETAIL_WIDTH, 3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, DETAIL_WIDTH), nn.SiLU(),
            ResidualBlock(DETAIL_WIDTH, 1), ResidualBlock(DETAIL_WIDTH, 2),
            nn.Conv2d(DETAIL_WIDTH, 1, 1),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    @torch.no_grad()
    def normal_context(self, features, prior, assignments):
        batch, _, height, width = prior.shape
        side = height * width
        median, upper = quantiles(prior, (0.50, 0.85))
        reliability = (1 + ((prior - median).relu() / (upper - median + 0.025)).square()).reciprocal()
        weights = reliability.reshape(batch, 1, side, 1)
        weight_sum = weights.sum(dim=2, keepdim=True)
        with torch.autocast(prior.device.type, enabled=False):
            tokens = torch.stack(features, dim=1).float()
            projected = F.normalize(tokens, dim=-1) @ self.projection
            center = (weights * projected).sum(dim=2, keepdim=True) / weight_sum
            diff = projected - center
            cov = diff.transpose(-1, -2) @ (weights * diff) / weight_sum
            trace = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
            identity = torch.eye(PROJECTED, device=prior.device)
            factor, _ = torch.linalg.cholesky_ex(cov + (0.15 * trace + 1e-6) * identity)
            whitened = torch.linalg.solve_triangular(factor, diff.transpose(-1, -2), upper=False)
            whitened = whitened.clamp(-12, 12).transpose(-1, -2)
            member = assignments.unsqueeze(1) * weights
            prototypes = (member.transpose(-1, -2) @ whitened
                          / member.sum(dim=-2).unsqueeze(-1).clamp_min(1e-5))
            guidance = assignments.unsqueeze(1) @ prototypes
        def as_map(tokens):
            return tokens.permute(0, 1, 3, 2).reshape(batch, -1, height, width).contiguous()

        observed = as_map(whitened)
        neighbors = [ring_average(observed, reliability, inner, outer) for inner, outer in RINGS]
        return observed, neighbors, as_map(guidance)

    def forward(self, rgb, features, prior, gap, assignments):
        observed, (near, far), guide = self.normal_context(features, prior, assignments)
        context = 0.55 * near + 0.25 * far + 0.20 * guide
        adjustment = self.reconstruct(torch.cat((near, far, guide), dim=1))
        predicted = context + 0.5 * adjustment.float().tanh()
        normal_error = F.smooth_l1_loss(predicted, observed, reduction="none").mean(dim=1, keepdim=True)

        def energy(value):
            return value.square().unflatten(1, (GROUPS, PROJECTED)).mean(dim=2).log1p()

        density = energy(observed)
        ring_error = energy(observed - context)
        learned_error = energy(observed - predicted)
        cues = torch.cat((density, ring_error, learned_error), dim=1)
        median, upper = quantiles(prior, (0.50, 0.90))
        scale = (upper - median).clamp_min(0.025)
        relative_prior = (prior - median) / scale
        semantic = self.semantic(torch.cat((4 * prior, relative_prior.clamp(-6, 12),
                                            8 * gap, cues, relative(cues, 0.08)), dim=1))
        detail = dense_texture(rgb)
        delta = 6 * (self.readout(torch.cat((resize_like(semantic, detail), detail), dim=1)).float() / 6).tanh()
        logit = 2 * (resize_like(relative_prior, delta) - 1.25) + delta
        return ContextOutput(
            correction=0.5 * scale * delta,
            logit=logit,
            normal_error=normal_error,
        )


@torch.no_grad()
def frame_features(anchor, rgb):
    tokens, groups = anchor.encoder_features(normalize(rgb))
    anchors, distances = anchor.initial_match(tokens)
    prototypes = anchor.refiner(tokens, anchors, distances)
    refined = cosine_distances(tokens, prototypes)
    initial, nearest = distances.amin(dim=-1), refined.amin(dim=-1)
    height, width = (size // anchor.encoder.patch_size for size in rgb.shape[-2:])
    prior = (0.5 * (initial + nearest)).reshape(-1, 1, height, width)
    gap = (initial - nearest).reshape(-1, 1, height, width)
    membership = torch.softmax((nearest.unsqueeze(-1) - refined) / 0.10, dim=-1)
    return groups, prior, gap, membership
