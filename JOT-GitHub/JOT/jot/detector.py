"""JOT inference on a single RGB tactile frame."""

from contextlib import nullcontext
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F

from .checkpoints import WEIGHTS_DIR, load_backbone, load_heads
from .context import ContextHead
from .data import image_score, pixel_map, rgb_tensor
from .features import RefinedInpFormer, SharedFeatureEncoder, prior_features


INPUT_SIZE = 504
TURNS = (0, 1)


class JOT:
    """Load the trained heads once and score each RGB frame independently."""

    def __init__(self, backbone: Path | str | None = None, *,
                 heads: Path | str | None = None, device: str = "auto",
                 cuda_graph: bool | None = None):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in ("cuda", "cpu"):
            raise ValueError("JOT supports CUDA and CPU devices.")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install a CUDA build of PyTorch or choose CPU.")
        with self._device_context():
            self.bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.cuda_graph = self.bf16 if cuda_graph is None else cuda_graph
        if self.cuda_graph and not self.bf16:
            raise ValueError("The CUDA graph profile requires a BF16-capable CUDA device.")

        self.anchor = RefinedInpFormer()
        self.head = ContextHead()
        load_backbone(self.anchor.encoder, backbone)
        load_heads(self.anchor, self.head, Path(heads) if heads is not None else WEIGHTS_DIR)
        self.anchor.eval().requires_grad_(False).to(self.device)
        self.head.eval().requires_grad_(False).to(self.device)
        dtype = torch.bfloat16 if self.bf16 else torch.float32
        self.encoder = SharedFeatureEncoder(self.anchor, dtype)
        self._lock = Lock()
        self._capture = None

    def _device_context(self):
        return torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()

    def _frame_features(self, rgb):
        views = torch.cat([rgb.rot90(turn, (-2, -1)) for turn in TURNS], dim=0)
        features = self.encoder(views)
        side = INPUT_SIZE // self.encoder.patch
        prior, gap, assignments = prior_features(self.anchor, features, side)
        return views, features, prior, gap, assignments

    def _captured_features(self, rgb):
        if self._capture is None:
            stream = torch.cuda.Stream(device=self.device)
            current = torch.cuda.current_stream(self.device)
            static = rgb.clone()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._frame_features(static)
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                encoding = self._frame_features(static)
            self._capture = static, graph, encoding
        static, graph, encoding = self._capture
        static.copy_(rgb)
        graph.replay()
        return encoding

    @staticmethod
    def _align_views(values, shape):
        aligned = torch.stack([
            values[index, 0].rot90(-turn, (-2, -1)) for index, turn in enumerate(TURNS)
        ]).mean(dim=0)
        return F.interpolate(aligned[None, None], shape, mode="bilinear", align_corners=False)[0, 0]

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> tuple[float, np.ndarray]:
        if image.mode != "RGB":
            image = image.convert("RGB")
        with self._lock, self._device_context():
            rgb = rgb_tensor(image, self.device, INPUT_SIZE)
            if self.cuda_graph:
                encoding = self._captured_features(rgb)
            else:
                encoding = self._frame_features(rgb)
            views, features, prior, gap, assignments = encoding
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
                detail = self.head(views, features, prior, gap, assignments).correction
            shape = (image.height, image.width)
            prior, detail = torch.stack([
                self._align_views(values, shape) for values in (prior, detail)
            ]).cpu().numpy()

        surround = gaussian_filter(prior, sigma=6.0)
        fused = prior + 0.20 * detail + 0.50 * (prior - surround)
        scores = pixel_map(fused, image.size)
        return image_score(scores), scores
