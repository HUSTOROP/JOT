"""DINOv2 features, intrinsic prototypes, and their reliability-weighted refinement."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from ._vendor.dinov2.models.vision_transformer import vit_base
from ._vendor.inpformer.vision_transformer import Aggregation_Block, Mlp, Prototype_Block
from .data import MEAN, STD


TEMPERATURE = 0.07
TRANSPORT_STEPS = 6
UNIFORM_MASS = 0.20
ANCHOR_MIN = 0.35
ANCHOR_RANGE = 0.50


def cosine_distances(tokens: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        return (1 - F.normalize(tokens.float(), dim=-1) @ F.normalize(prototypes.float(), dim=-1).transpose(1, 2)
                ).clamp_min_(0)


class PrototypeRefiner(nn.Module):
    """Re-estimate each prototype with reliable tokens and a learned anchor weight."""

    def __init__(self):
        super().__init__()
        self.retain_anchor = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.retain_anchor[-1].weight)
        nn.init.zeros_(self.retain_anchor[-1].bias)

    @torch.no_grad()
    def pool(self, tokens, anchors, distances):
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            nearest = distances.amin(dim=-1, keepdim=True)
            median = nearest.median(dim=1, keepdim=True).values
            scale = 1.4826 * (nearest - median).abs().median(dim=1, keepdim=True).values
            tail = (nearest - median).clamp_min_(0) / (3 * scale + 0.02)
            reliability = (1 + tail.square()).reciprocal()
            token_mass = reliability / reliability.sum(dim=1, keepdim=True)
            affinities = torch.exp((nearest - distances) / TEMPERATURE).clamp_min_(1e-8)
            occupancy = (affinities / affinities.sum(dim=-1, keepdim=True) * token_mass).sum(dim=1, keepdim=True)
            prototype_mass = (1 - UNIFORM_MASS) * occupancy + UNIFORM_MASS / anchors.shape[1]

            transport = affinities
            for _ in range(TRANSPORT_STEPS):
                transport = transport * (token_mass / transport.sum(dim=-1, keepdim=True).clamp_min(1e-12))
                transport = transport * (prototype_mass / transport.sum(dim=1, keepdim=True).clamp_min(1e-12))
            assigned = transport.transpose(1, 2) / prototype_mass.transpose(1, 2)
            centroids = F.normalize(assigned @ F.normalize(tokens.float(), dim=-1), dim=-1)
            shift = (1 - F.cosine_similarity(centroids, anchors.float(), dim=-1)).clamp_min_(0)
            scatter = (transport * distances).sum(dim=1) / prototype_mass[:, 0]
            stats = torch.stack((occupancy[:, 0] * anchors.shape[1], shift, scatter), dim=-1)
            return centroids, stats

    def forward(self, tokens, anchors, distances):
        centroids, stats = self.pool(tokens, anchors, distances.detach())
        fraction = ANCHOR_MIN + ANCHOR_RANGE * self.retain_anchor(stats).float().sigmoid()
        length = anchors.float().norm(dim=-1, keepdim=True)
        mixture = fraction * F.normalize(anchors.float(), dim=-1) + (1 - fraction) * centroids
        return F.normalize(mixture, dim=-1) * length


class RefinedInpFormer(nn.Module):
    def __init__(self, *, with_decoder=False):
        super().__init__()
        self.encoder = vit_base(patch_size=14, img_size=518, block_chunks=0, init_values=1e-8,
                                num_register_tokens=4, interpolate_antialias=False,
                                interpolate_offset=0.1)
        block = dict(dim=768, num_heads=12, mlp_ratio=4.0, qkv_bias=True,
                     norm_layer=partial(nn.LayerNorm, eps=1e-8))
        if with_decoder:
            self.bottleneck = nn.ModuleList([Mlp(768, 3072, 768, drop=0.0)])
        self.aggregation = nn.ModuleList([Aggregation_Block(**block)])
        if with_decoder:
            self.decoder = nn.ModuleList([Prototype_Block(**block) for _ in range(8)])
        self.prototype_token = nn.Parameter(torch.randn(6, 768))
        self.target_layers = tuple(range(2, 10))
        self.encoder_groups = ((0, 1, 2, 3), (4, 5, 6, 7))
        with torch.random.fork_rng(devices=[]):
            self.refiner = PrototypeRefiner()

    def encoder_features(self, images):
        with torch.no_grad():
            tokens = self.encoder.prepare_tokens(images)
            selected = []
            first_patch = 1 + self.encoder.num_register_tokens
            for index, block in enumerate(self.encoder.blocks):
                tokens = block(tokens)
                if index in self.target_layers:
                    selected.append(tokens[:, first_patch:])
                if index == self.target_layers[-1]:
                    break
            fused = torch.stack(selected, dim=1).mean(dim=1)
            return fused, self.grouped_features(selected, self.encoder_groups)

    @staticmethod
    def grouped_features(features, groups):
        return [torch.stack([features[index] for index in group], dim=1).mean(dim=1) for group in groups]

    def initial_match(self, tokens):
        anchors = self.prototype_token.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        for block in self.aggregation:
            anchors = block(anchors, tokens)
        return anchors, cosine_distances(tokens, anchors)

    def match(self, tokens):
        anchors, initial = self.initial_match(tokens)
        refined = self.refiner(tokens, anchors, initial)
        distances = cosine_distances(tokens, refined)
        return refined, initial.amin(dim=-1), distances.amin(dim=-1)

    def forward(self, images):
        tokens, encoder = self.encoder_features(images)
        prototypes, initial, refined = self.match(tokens)
        for block in self.bottleneck:
            tokens = block(tokens)
        decoder = []
        for block in self.decoder:
            tokens = block(tokens, prototypes)
            decoder.append(tokens)
        decoder = self.grouped_features(decoder[::-1], self.encoder_groups)
        height, width = (side // self.encoder.patch_size for side in images.shape[-2:])
        def maps(features):
            return [value.transpose(1, 2).reshape(images.shape[0], -1, height, width).contiguous()
                    for value in features]

        return maps(encoder), maps(decoder), 0.5 * (initial.mean() + refined.mean())


class FusedAttention(nn.Module):
    """Keep DINO's learned projections and delegate attention to PyTorch SDPA."""

    def __init__(self, attention):
        super().__init__()
        self.qkv = attention.qkv
        self.proj = attention.proj
        self.heads = attention.num_heads
        self.scale = attention.scale

    def forward(self, x):
        batch, positions, width = x.shape
        qkv = self.qkv(x).reshape(batch, positions, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        context = F.scaled_dot_product_attention(query, key, value, scale=self.scale)
        return self.proj(context.transpose(1, 2).reshape(batch, positions, width)), None


class SharedFeatureEncoder:
    """A frozen encoder with cached positions and streaming layer-group means."""

    def __init__(self, anchor, dtype):
        self.dtype = dtype
        self.encoder = anchor.encoder.to(dtype=dtype)
        self.layers = anchor.target_layers
        self.groups = anchor.encoder_groups
        self.patch = self.encoder.patch_size
        self.last = self.layers[-1]
        self.encoder.blocks = self.encoder.blocks[:self.last + 1]
        for block in self.encoder.blocks:
            block.attn = FusedAttention(block.attn)
        self.layer_to_group = {self.layers[i]: g for g, group in enumerate(self.groups) for i in group}
        device = self.encoder.cls_token.device
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        self.positions = {}

    def position(self, height, width):
        key = height, width
        if key not in self.positions:
            e = self.encoder
            count = (height // self.patch) * (width // self.patch)
            shape = (1, 1 + count, e.embed_dim)
            scratch = torch.empty(shape, device=e.pos_embed.device, dtype=self.dtype)
            pos = e.interpolate_pos_encoding(scratch, height, width)
            prefix = torch.cat((e.cls_token + pos[:, :1], e.register_tokens), dim=1)
            self.positions[key] = prefix, pos[:, 1:]
        return self.positions[key]

    def __call__(self, rgb):
        size = rgb.shape[-2:]
        prefix, pos = self.position(*size)
        patches = self.encoder.patch_embed(((rgb - self.mean) / self.std).to(self.dtype))
        tokens = torch.cat((prefix.expand(rgb.shape[0], -1, -1), patches + pos), dim=1)
        sums = [None] * len(self.groups)
        start = prefix.shape[1]
        for index, block in enumerate(self.encoder.blocks):
            tokens = block(tokens)
            group = self.layer_to_group.get(index)
            if group is not None:
                values = tokens[:, start:].float()
                sums[group] = values if sums[group] is None else sums[group] + values
        return [total / len(group) for total, group in zip(sums, self.groups, strict=True)]


def prior_features(anchor, groups, side):
    tokens = (groups[0] + groups[1]) * 0.5
    anchors, distances = anchor.initial_match(tokens)
    prototypes = anchor.refiner(tokens, anchors, distances)
    refined = cosine_distances(tokens, prototypes)
    nearest = refined.amin(dim=-1)
    incoming = distances.amin(dim=-1)
    prior = (0.5 * (incoming + nearest)).reshape(-1, 1, side, side)
    gap = (incoming - nearest).reshape_as(prior)
    assignments = torch.softmax((nearest.unsqueeze(-1) - refined) / 0.10, dim=-1)
    return prior, gap, assignments
