"""Fit the prototype branch and context head on smooth normal frames."""

from collections import defaultdict
from hashlib import sha256 as digest
import json
import math
from pathlib import Path, PurePosixPath
from random import Random
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from ._vendor.inpformer.stable_adamw import StableAdamW
from .checkpoints import BACKBONE_SHA256, load_backbone, load_prototypes, prototype_state, save_heads, sha256
from .context import ContextHead, frame_features
from .data import image_files, normalize, open_rgb
from .features import RefinedInpFormer


SPLIT_SEED = 714
VALIDATION_CAPTURES = 28
STYLES = ("source appearance", "correlated texture", "directional texture")
CORRUPTION_VERSION = "paired-v1"


def capture_split(source, root, annotations):
    """Keep the original capture and all its supplied augmentations together."""
    local = image_files(root / "smooth" / "Normal")
    with ZipFile(annotations) as archive:
        public = sorted(name for name in archive.namelist()
                        if "/touch_imgs/normal_" in name and name.endswith(".jpg"))
        if len(public) != len(local):
            raise ValueError("The public smooth normal list does not match the local list.")
        by_capture = defaultdict(list)
        selected = {path: i for i, path in enumerate(source.paths)}
        for path, name in zip(local, public, strict=True):
            if path not in selected:
                continue
            if path.read_bytes() != archive.read(name):
                raise ValueError(f"Cannot match the smooth normal capture for {path}.")
            parts = PurePosixPath(name).stem.split("_")
            capture = "_".join(parts[:2])
            by_capture[capture].append((selected[path], len(parts) == 2))
    if sum(map(len, by_capture.values())) != len(source):
        raise ValueError("The capture split must include all locked smooth normals.")

    candidates = sorted(key for key, group in by_capture.items() if any(original for _, original in group))
    held_out = set(Random(SPLIT_SEED).sample(candidates, VALIDATION_CAPTURES))
    train, validation, manifest = [], [], []
    for capture, samples in sorted(by_capture.items()):
        hold = capture in held_out
        for index, original in samples:
            if hold and original:
                validation.append(index)
            if not hold:
                train.append(index)
            manifest.append({**source.rows[index], "capture": capture,
                             "role": "validation" if hold else "train",
                             "original_capture": int(original)})
    if len(validation) != VALIDATION_CAPTURES or not train:
        raise ValueError("Could not construct the capture-disjoint source split.")
    return train, validation, manifest


class SourceCorruptions:
    """Generate local perturbations paired with intact versions of the same normal frame."""

    def __init__(self, size, device, seed):
        self.size = size
        self.device = device
        self.generator = torch.Generator(device=device).manual_seed(seed)
        axis = torch.linspace(-1, 1, size, device=device)
        self.y, self.x = torch.meshgrid(axis, axis, indexing="ij")

    def uniform(self, batch, low=0.0, high=1.0, channels=1):
        return low + (high - low) * torch.rand((batch, channels, 1, 1), device=self.device,
                                              generator=self.generator)

    def noise(self, batch, size):
        values = torch.randn((batch, 1, size, size), device=self.device, generator=self.generator)
        return F.interpolate(values, (self.size, self.size), mode="bilinear", align_corners=False)

    def coordinates(self, batch, x=0.0, y=0.0):
        angle = self.uniform(batch, 0.0, 2 * torch.pi)
        c, s = angle.cos(), angle.sin()
        return c * (self.x - x) + s * (self.y - y), c * (self.y - y) - s * (self.x - x)

    def appearance(self, normal, style):
        batch = len(normal)
        if style is None:
            style = torch.bucketize(self.uniform(batch).contiguous(), normal.new_tensor([0.4, 0.7]))
        gain = self.uniform(batch, 0.83, 1.17, 3)
        bias = self.uniform(batch, -0.045, 0.045, 3)
        illumination = self.uniform(batch, 0.015, 0.065) * self.noise(batch, 4)
        base = normal * gain + bias + illumination

        texture = 0.55 * self.noise(batch, 48) + 0.32 * self.noise(batch, 85) + 0.13 * self.noise(batch, 15)
        u, v = self.coordinates(batch)
        carrier = (self.uniform(batch, 24, 100) * u + self.uniform(batch, 1, 5) * v.sin()).sin()
        streaks = 0.60 * texture + 0.55 * carrier * (1 + 0.35 * self.noise(batch, 8))
        texture = torch.where(torch.as_tensor(style == 2, device=self.device), streaks, texture)
        strength = self.uniform(batch, 0.035, 0.16)
        strength = torch.where(torch.as_tensor(style == 0, device=self.device), 0.0, strength)
        clean = (base + strength * texture * self.uniform(batch, 0.60, 1.25, 3)).clamp(0, 1)
        return clean

    @torch.no_grad()
    def pair(self, normal, *, style=None, clean_probability=0.0):
        batch = len(normal)
        clean = self.appearance(normal, style)
        kind = (4 * self.uniform(batch)).long()
        elongated = kind == 1
        u, v = self.coordinates(batch, self.uniform(batch, -0.90, 0.90),
                                self.uniform(batch, -0.90, 0.90))
        major = torch.where(elongated, self.uniform(batch, 0.15, 0.50), self.uniform(batch, 0.045, 0.27))
        minor = torch.where(elongated, self.uniform(batch, 0.023, 0.085), self.uniform(batch, 0.033, 0.24))
        bend = torch.where(elongated, self.uniform(batch, -0.22, 0.22) * u.square() / major, 0.0)
        cross = (v - bend) / minor
        radial = ((u / major).square() + cross.square()).sqrt() + 0.08 * self.noise(batch, 10)
        mask = (radial < 1) & (self.uniform(batch) >= clean_probability)
        soft = ((1.15 - radial) / 0.46).clamp(0, 1) * mask
        sign = torch.where(self.uniform(batch) < 0.5, -1, 1)
        color = self.uniform(batch, 0.45, 1.20, 3) * self.uniform(batch, 0.045, 0.24)

        offset = sign * color
        dipole = sign * color * (cross * 3.4).tanh()
        shifted = clean.roll(shifts=(11, 27), dims=(-2, -1))
        replacement = self.uniform(batch, 0.20, 0.65) * (shifted - clean)
        texture = (0.55 * self.noise(batch, 38) + 0.45 * self.noise(batch, 81)) * color
        delta = torch.where(kind == 0, offset, torch.where(elongated, dipole, replacement + texture))
        delta = torch.where(kind == 3, dipole + 0.25 * texture, delta)
        return clean, (clean + delta * soft).clamp(0, 1), mask


TRAIN_SIZE = 392
PROTOTYPE_SEED = 1
CONTEXT_SEED = 1901


class SmoothNormals(Dataset):
    def __init__(self, root: Path):
        self.paths, self.rows = [], []
        unique = set()
        for path in image_files(root / "smooth" / "Normal"):
            checksum = sha256(path)
            if checksum not in unique:
                unique.add(checksum)
                self.paths.append(path)
                self.rows.append(dict(image=path.relative_to(root).as_posix(), sha256=checksum))
        if not self.paths:
            raise ValueError(f"No normal source images found in {root / 'smooth' / 'Normal'}.")
        self.sha256 = digest(json.dumps(self.rows, separators=(",", ":")).encode("utf-8")).hexdigest()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = open_rgb(self.paths[index]).resize((TRAIN_SIZE, TRAIN_SIZE), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(image)).permute(2, 0, 1)


def training_device(args, seed):
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("Epochs and batch size must be positive.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training the released configuration requires BF16-capable CUDA.")
    if args.output.exists():
        raise FileExistsError(f"Choose a new training output path: {args.output}")
    torch.manual_seed(seed)
    return torch.device("cuda")


def reconstruction_loss(encoder_maps, decoder_maps):
    losses = []
    for encoder, decoder in zip(encoder_maps, decoder_maps, strict=True):
        target = encoder.detach().float()
        prediction = decoder.float()
        with torch.no_grad():
            distances = (1 - F.cosine_similarity(target, prediction, dim=1)).unsqueeze(1)
            weights = (distances / distances.mean().clamp_min(1e-8)).pow(3)
        prediction.register_hook(lambda grad, weights=weights: grad * weights)
        global_distance = 1 - F.cosine_similarity(target.flatten(1), prediction.flatten(1), dim=1)
        losses.append(global_distance.mean())
    return torch.stack(losses).mean()


def prototype_lr(step, total):
    warmup = min(100, total - 1)
    if step < warmup:
        return 1e-3 * step / max(1, warmup - 1)
    return 1e-4 + 4.5e-4 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))


def train_prototypes(args):
    device = training_device(args, PROTOTYPE_SEED)
    torch.backends.cudnn.deterministic = True
    source = SmoothNormals(args.dataset)
    steps_per_epoch = len(source) // args.batch_size
    if steps_per_epoch < 1:
        raise ValueError("Batch size exceeds the number of smooth normal frames.")

    model = RefinedInpFormer(with_decoder=True)
    load_backbone(model.encoder, args.backbone)
    for name in ("bottleneck", "aggregation", "decoder"):
        for layer in getattr(model, name).modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.01, a=-0.03, b=0.03)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.LayerNorm):
                nn.init.zeros_(layer.bias)
                nn.init.ones_(layer.weight)
    model.to(device).train()
    model.encoder.requires_grad_(False).eval()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = StableAdamW(trainable, lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4,
                           amsgrad=True, eps=1e-10)
    total = steps_per_epoch * args.epochs
    for epoch in range(args.epochs):
        loader = DataLoader(source, batch_size=args.batch_size, shuffle=True, drop_last=True,
                            generator=torch.Generator().manual_seed(PROTOTYPE_SEED + epoch),
                            pin_memory=True)
        loss_sum = 0.0
        for index, batch in enumerate(loader):
            optimizer.param_groups[0]["lr"] = prototype_lr(epoch * steps_per_epoch + index, total)
            optimizer.zero_grad(set_to_none=True)
            images = normalize(batch.to(device, dtype=torch.float32, non_blocking=True) / 255.0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                encoder, decoder, compactness = model(images)
            loss = reconstruction_loss(encoder, decoder) + 0.2 * compactness.float()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 0.1, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach())
        print(f"Prototypes {epoch + 1}/{args.epochs} loss={loss_sum / len(loader):.6f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".part", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.save({
            "backbone_sha256": BACKBONE_SHA256,
            "source_sha256": source.sha256,
            "source_images": len(source),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "weights": {name: value.cpu() for name, value in prototype_state(model.state_dict()).items()},
        }, pending)
        pending.replace(args.output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Wrote {args.output}", flush=True)


def context_loss(output, mask):
    target = F.adaptive_avg_pool2d(mask.float(), output.logit.shape[-2:])
    pos = F.softplus(-output.logit)
    neg = F.softplus(output.logit)
    balanced = 0.5 * ((pos * target).sum() / target.sum().clamp_min(1)
                      + (neg * (1 - target)).sum() / (1 - target).sum().clamp_min(1))
    probability = output.logit.sigmoid()
    dice = (1 + 2 * (probability * target).sum()) / (1 + probability.sum() + target.sum())
    visible = 1 - F.adaptive_max_pool2d(mask.float(), output.normal_error.shape[-2:])
    reconstruction = (visible * output.normal_error).sum() / visible.sum().clamp_min(1)
    return balanced + 0.30 * (1 - dice) + 0.30 * reconstruction


def train_context(args):
    device = training_device(args, CONTEXT_SEED)
    source = SmoothNormals(args.dataset)
    train, validation, _ = capture_split(source, args.dataset, args.smooth_annotations)
    state = torch.load(args.prototypes, map_location="cpu", weights_only=True)
    if state["backbone_sha256"] != BACKBONE_SHA256 or state["source_sha256"] != source.sha256:
        raise ValueError("Prototype checkpoint differs from the encoder or smooth-normal source.")
    anchor = RefinedInpFormer(with_decoder=True)
    anchor.bottleneck = nn.ModuleList()
    anchor.decoder = nn.ModuleList()
    load_backbone(anchor.encoder, args.backbone)
    load_prototypes(anchor, state["weights"])
    anchor.eval().requires_grad_(False).to(device)
    head = ContextHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=6e-4, weight_decay=5e-4)
    subset = Subset(source, train)
    for epoch in range(args.epochs):
        corrupt = SourceCorruptions(TRAIN_SIZE, device, CONTEXT_SEED + 100 + epoch)
        loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, pin_memory=True,
                            generator=torch.Generator().manual_seed(CONTEXT_SEED + epoch))
        loss_sum = 0.0
        for step, batch in enumerate(loader):
            progress = (epoch + step / len(loader)) / args.epochs
            optimizer.param_groups[0]["lr"] = 6e-4 * (0.22 + 0.78 * 0.5 * (1 + math.cos(math.pi * progress)))
            normal = batch.to(device, dtype=torch.float32, non_blocking=True) / 255
            if step % 4:
                normal = normal.rot90(step % 4, (-2, -1))
            _, inputs, mask = corrupt.pair(normal, clean_probability=0.22)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = head(inputs, *frame_features(anchor, inputs))
            loss = context_loss(output, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach())
        print(f"Context {epoch + 1}/{args.epochs} loss={loss_sum / len(loader):.6f}", flush=True)

    save_heads(args.output, state["weights"], {key: value.cpu() for key, value in head.state_dict().items()}, {
        "source": "HUST-Tac/smooth/Normal",
        "source_sha256": source.sha256,
        "prototype_images": len(source),
        "prototype_epochs": state["epochs"],
        "prototype_batch_size": state["batch_size"],
        "context_images": len(train),
        "context_validation_captures": len(validation),
        "context_epochs": args.epochs,
        "context_batch_size": args.batch_size,
        "context_split_seed": SPLIT_SEED,
        "context_corruptions": CORRUPTION_VERSION,
    })
    print(f"Wrote {args.output}", flush=True)
