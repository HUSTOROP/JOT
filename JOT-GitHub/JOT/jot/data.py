"""HUST-Tac input handling, shared postprocessing, and heatmap rendering."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch


MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
GAUSSIAN_SIGMA = 4.0


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def rgb_tensor(image: Image.Image, device: torch.device, size: int) -> torch.Tensor:
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    rgb = torch.from_numpy(np.array(resized)).to(device=device, dtype=torch.float32)
    return rgb.permute(2, 0, 1).unsqueeze(0) / 255.0


def normalize(rgb: torch.Tensor) -> torch.Tensor:
    mean = rgb.new_tensor(MEAN).view(1, 3, 1, 1)
    std = rgb.new_tensor(STD).view(1, 3, 1, 1)
    return (rgb - mean) / std


def pixel_map(scores: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    aligned = cv2.resize(scores, size, interpolation=cv2.INTER_LINEAR)
    return gaussian_filter(aligned, sigma=GAUSSIAN_SIGMA)


def image_score(scores: np.ndarray) -> float:
    scores = scores.ravel()
    count = max(1, int(0.01 * scores.size))
    return float(np.partition(scores, scores.size - count)[-count:].mean(dtype=np.float64))


def render_heatmap(scores: np.ndarray) -> Image.Image:
    """Show low response in blue and high response in red on a fixed robust scale."""
    centered = scores.astype(np.float64) - np.median(scores)
    scale = 1.4826 * float(np.median(np.abs(centered)))
    if scale == 0:
        scale = float(centered.std())
    levels = np.clip(centered / scale if scale else centered, 0, 8) / 8
    stops = np.array([[59, 76, 192], [220, 220, 220], [180, 4, 38]])
    colors = np.stack([np.interp(levels, (0, 0.5, 1), channel) for channel in stops.T], axis=-1)
    return Image.fromarray(np.rint(colors).astype(np.uint8))


SURFACES = ("#80", "#120", "#150", "smooth")
DEFECTS = ("Normal", "Bump", "Crack", "Pit", "Scratch")
SMOOTH_CLASSES = {"Normal": "normal", "Bump": "bulge", "Pit": "pit", "Scratch": "scratch"}


@dataclass(frozen=True, slots=True)
class Sample:
    key: str
    image: Path
    defect: str
    size: tuple[int, int]
    ground_truth: Path | str
    capture: str
    original: bool
    content_hash: bytes

    @property
    def anomalous(self) -> bool:
        return self.defect != "Normal"


def image_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.jpg"), key=lambda path: int(path.stem))


def match_smooth(root: Path, archive: ZipFile) -> dict[Path, tuple[str, str, bool]]:
    members = set(archive.namelist())
    image_members = sorted(
        PurePosixPath(name) for name in members
        if "/touch_imgs/" in name and name.endswith(".jpg")
    )
    matched = {}
    for defect, prefix in SMOOTH_CLASSES.items():
        local = image_files(root / "smooth" / defect)
        public = [name for name in image_members if name.stem.startswith(prefix + "_")]
        if len(local) != len(public):
            raise ValueError(f"smooth/{defect}: {len(local)} local images and {len(public)} public images.")
        # The local sequence numbers encode lexicographic archive order. Verify
        # every JPEG so identical images with different mask IDs stay aligned.
        for image, member in zip(local, public, strict=True):
            if image.read_bytes() != archive.read(member.as_posix()):
                raise ValueError(f"JPEG mismatch: {image} and {member}.")
            mask = (member.parent.parent / "touch_masks" / member.with_suffix(".png").name).as_posix()
            if mask not in members:
                raise FileNotFoundError(f"Missing mask in {archive.filename}: {mask}")
            tokens = member.stem.split("_")
            matched[image] = (mask, "_".join(tokens[:2]), len(tokens) == 2)
    return matched


def load_groups(root: Path, archive: ZipFile | None,
                surfaces=SURFACES) -> dict[str, list[Sample]]:
    smooth = match_smooth(root, archive) if archive is not None else {}
    groups = {}
    for surface in surfaces:
        samples = []
        for defect in DEFECTS:
            for path in image_files(root / surface / defect):
                relative = path.relative_to(root)
                key = relative.as_posix()
                if surface == "smooth":
                    if path not in smooth:
                        raise ValueError(f"No verified public mask for {path}. Supply --smooth-annotations.")
                    mask, capture, original = smooth[path]
                else:
                    mask = root / "Ground_Truth" / relative.with_suffix(".png")
                    if not mask.is_file():
                        raise FileNotFoundError(f"Missing mask for {path}: {mask}")
                    capture, original = key, True
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    size = rgb.size
                    digest = sha256(f"{size[0]}x{size[1]}:".encode("ascii"))
                    digest.update(rgb.tobytes())
                    content_hash = digest.digest()
                samples.append(Sample(key, path, defect, size, mask, capture, original, content_hash))
        if samples:
            groups[surface] = samples
    if not groups:
        raise ValueError(f"No HUST-Tac images found in {root}.")
    return groups



def load_mask(sample: Sample, archive: ZipFile | None) -> np.ndarray:
    source = sample.ground_truth
    if isinstance(source, str):
        if archive is None:
            raise ValueError(f"The public archive is needed to read {source}.")
        source = BytesIO(archive.read(source))
    with Image.open(source) as image:
        mask = np.asarray(image)
    if mask.shape != sample.size[::-1] or np.any((mask != 0) & (mask != 1) & (mask != 255)):
        raise ValueError(f"Mask must be binary and aligned to {sample.key}.")
    foreground = mask != 0
    if bool(foreground.any()) != sample.anomalous:
        raise ValueError(f"Mask and image label disagree for {sample.key}.")
    return foreground
