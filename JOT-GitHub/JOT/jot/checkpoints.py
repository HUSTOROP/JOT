"""Download the public backbone and load the packaged JOT heads."""

from hashlib import file_digest, sha256 as digest_bytes
from io import BytesIO
import json
import lzma
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import torch


BACKBONE_FILENAME = "dinov2_vitb14_reg4_pretrain.pth"
BACKBONE_URL = f"https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/{BACKBONE_FILENAME}"
BACKBONE_SHA256 = "73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71"
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
PROTOTYPE_FILES = ("prototype_attention.pth", "prototype_mlp.pth")
CONTEXT_FILE = "context.pth"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_file(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path}.")


def default_backbone() -> Path:
    return Path(torch.hub.get_dir()) / "checkpoints" / BACKBONE_FILENAME


def fetch_backbone(destination: Path | None = None) -> Path:
    path = Path(destination) if destination is not None else default_backbone()
    if path.is_file():
        verify_file(path, BACKBONE_SHA256)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        pending = Path(stream.name)
    try:
        torch.hub.download_url_to_file(BACKBONE_URL, str(pending), hash_prefix=BACKBONE_SHA256)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def load_backbone(encoder, source: Path | None) -> None:
    path = Path(source) if source is not None else default_backbone()
    if not path.is_file():
        raise FileNotFoundError(
            f"DINOv2 weights not found at {path}. Run 'jot fetch-backbone' "
            "or supply --backbone."
        )
    verify_file(path, BACKBONE_SHA256)
    encoder.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True, mmap=True),
        strict=True,
        assign=True,
    )


def prototype_state(state):
    return {
        key: value for key, value in state.items()
        if key == "prototype_token" or key.startswith(("aggregation.", "refiner."))
    }


def load_prototypes(anchor, state) -> None:
    result = anchor.load_state_dict(state, strict=False, assign=True)
    expected = {key for key in anchor.state_dict() if key.startswith("encoder.")}
    if set(result.missing_keys) != expected or result.unexpected_keys:
        raise ValueError("Prototype weights do not match the JOT model.")


def unpack_checkpoint(path: Path) -> bytearray:
    """Restore the original bytes from four XZ-compressed byte planes."""
    try:
        with lzma.open(path, "rb") as stream:
            planes = stream.read()
    except lzma.LZMAError as error:
        raise ValueError(f"Invalid compressed checkpoint at {path}.") from error

    words, tail = divmod(len(planes), 4)
    original = bytearray(len(planes))
    start = 0
    for offset in range(4):
        end = start + words + (offset < tail)
        original[offset::4] = planes[start:end]
        start = end
    return original


def load_heads(anchor, context, folder: Path) -> None:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    version = manifest["format_version"]
    if version not in (1, 2) or manifest["backbone_sha256"] != BACKBONE_SHA256:
        raise ValueError("The head checkpoint requires a different runtime or encoder.")
    if version == 2 and manifest.get("encoding") != "xz-byte-shuffle":
        raise ValueError("Unsupported compressed checkpoint encoding.")

    def state(filename):
        path = folder / filename
        expected = manifest["sha256"][filename]
        if version == 1:
            verify_file(path, expected)
            return torch.load(path, map_location="cpu", weights_only=True)

        path = path.with_suffix(".pth.xz")
        checkpoint = unpack_checkpoint(path)
        if digest_bytes(checkpoint).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for the restored checkpoint at {path}.")
        return torch.load(BytesIO(checkpoint), map_location="cpu", weights_only=True)

    matching, mlp = (state(filename) for filename in PROTOTYPE_FILES)
    load_prototypes(anchor, {**matching, **mlp})
    context.load_state_dict(state(CONTEXT_FILE), strict=True)


def save_heads(folder: Path, prototypes, context, provenance: dict) -> None:
    if folder.exists():
        raise FileExistsError(f"Choose a new head directory: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    tensors = prototype_state(prototypes)
    mlp = {key: value for key, value in tensors.items() if key.startswith("aggregation.0.mlp.")}
    with TemporaryDirectory(dir=folder.parent) as staging:
        pending = Path(staging) / "heads"
        pending.mkdir()
        torch.save({key: value for key, value in tensors.items() if key not in mlp}, pending / PROTOTYPE_FILES[0])
        torch.save(mlp, pending / PROTOTYPE_FILES[1])
        torch.save(context, pending / CONTEXT_FILE)
        manifest = {
            "format_version": 1,
            "backbone_sha256": BACKBONE_SHA256,
            "sha256": {name: sha256(pending / name) for name in (*PROTOTYPE_FILES, CONTEXT_FILE)},
            "training": provenance,
        }
        (pending / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        pending.rename(folder)
