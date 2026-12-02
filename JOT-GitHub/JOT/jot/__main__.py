"""Command-line entry points for JOT."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from .checkpoints import fetch_backbone
from .detector import JOT
from .data import open_rgb, render_heatmap


def add_model_options(parser):
    parser.add_argument("--backbone", type=Path, help="Local DINOv2 ViT-B/14 reg4 checkpoint")
    parser.add_argument("--heads", type=Path, help="Head directory containing manifest.json")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a CUDA device such as cuda:0")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Run the same CUDA inference without graph replay")


def add_training_options(parser, epochs, batch):
    parser.add_argument("--dataset", required=True, type=Path, help="HUST-Tac directory")
    parser.add_argument("--backbone", type=Path, help="Local DINOv2 ViT-B/14 reg4 checkpoint")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch-size", type=int, default=batch)


def build_parser():
    parser = argparse.ArgumentParser(description="Single-frame tactile anomaly detection with JOT")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-backbone", help="Download and verify the official DINOv2 weights")
    fetch.add_argument("--output", type=Path, help="Destination file (default: PyTorch checkpoint cache)")

    predict = commands.add_parser("predict", help="Score one RGB frame and render its anomaly map")
    add_model_options(predict)
    predict.add_argument("--image", required=True, type=Path)
    predict.add_argument("--output-dir", type=Path, default=Path("outputs/prediction"))

    demo = commands.add_parser("demo", help="Detect the bundled texture examples")
    add_model_options(demo)
    demo.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))

    evaluate = commands.add_parser("evaluate", help="Compute AUROC and AUPRO on HUST-Tac")
    add_model_options(evaluate)
    evaluate.add_argument("--dataset", required=True, type=Path, help="HUST-Tac directory")
    evaluate.add_argument("--smooth-annotations", type=Path, help="Original HUST-TAC-Seg.zip")
    evaluate.add_argument("--scope", choices=("rough", "all", "both"), default="rough")
    evaluate.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))

    benchmark = commands.add_parser("benchmark", help="Time sequential predictions on decoded frames")
    add_model_options(benchmark)
    benchmark.add_argument("images", nargs="+", type=Path)
    benchmark.add_argument("--warmup", type=int, default=20)
    benchmark.add_argument("--rounds", type=int, default=1)

    prototypes = commands.add_parser("train-prototypes", help="Train the prototype branch on smooth normals")
    add_training_options(prototypes, epochs=20, batch=16)
    context = commands.add_parser("train-context", help="Fit the context head and export trained weights")
    add_training_options(context, epochs=8, batch=12)
    context.add_argument("--prototypes", required=True, type=Path, help="Checkpoint from train-prototypes")
    context.add_argument("--smooth-annotations", required=True, type=Path, help="Original HUST-TAC-Seg.zip")
    return parser


def predict_one(detector, args):
    outputs = [args.output_dir / name for name in ("anomaly_map.npy", "heatmap.png", "overlay.png", "prediction.json")]
    if any(path.resolve() == args.image.resolve() for path in outputs):
        raise ValueError("Choose an output directory where predictions will not replace the input image.")
    image = open_rgb(args.image)
    score, scores = detector.predict(image)
    heatmap = render_heatmap(scores)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(outputs[0], scores, allow_pickle=False)
    heatmap.save(outputs[1])
    Image.blend(image, heatmap, 0.45).save(outputs[2])
    summary = {
        "model": "JOT",
        "encoder_input": [504, 504],
        "orientations_degrees": [0, 90],
        "frame_score": score,
        "map_shape": list(scores.shape),
        "device": str(detector.device),
        "cuda_graph": detector.cuda_graph,
    }
    report = json.dumps(summary, indent=2, allow_nan=False)
    outputs[3].write_text(report + "\n", encoding="utf-8")
    print(report)


def demo_textures(detector, output_dir):
    examples = Path(__file__).resolve().parent / "examples" / "textures"
    frames = sorted(examples.glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"Bundled texture images missing at {examples}.")

    predictions = []
    for frame in frames:
        image = open_rgb(frame)
        score, scores = detector.predict(image)
        if scores.shape != (image.height, image.width) or not np.isfinite(scores).all() or not np.isfinite(score):
            raise ValueError(f"Invalid prediction for {frame.name}.")
        row = {"image": frame.name, "frame_score": score, "heatmap": f"{frame.stem}_heatmap.png"}
        predictions.append((row, render_heatmap(scores)))

    output_dir.mkdir(parents=True, exist_ok=True)
    for row, heatmap in predictions:
        heatmap.save(output_dir / row["heatmap"])
    summary = {
        "model": "JOT",
        "device": str(detector.device),
        "cuda_graph": detector.cuda_graph,
        "images": [row for row, _ in predictions],
    }
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output_dir / "predictions.json").write_text(report + "\n", encoding="utf-8")
    print(f"Saved {len(predictions)} texture heatmaps and scores in {output_dir}.")


def benchmark_frames(detector, args):
    if args.warmup < 0 or args.rounds < 1:
        raise ValueError("Warmup must be nonnegative and rounds must be positive.")
    frames = [open_rgb(path) for path in args.images]
    elapsed = []
    for step in range(args.warmup + args.rounds * len(frames)):
        start = perf_counter()
        detector.predict(frames[step % len(frames)])
        if detector.device.type == "cuda":
            torch.cuda.synchronize(detector.device)
        if step >= args.warmup:
            elapsed.append(1000 * (perf_counter() - start))
    mean = float(np.mean(elapsed))
    print(json.dumps({
        "frames": len(elapsed),
        "mean_ms": mean,
        "p95_ms": float(np.quantile(elapsed, 0.95)),
        "fps": 1000 / mean,
        "device": str(detector.device),
        "cuda_graph": detector.cuda_graph,
    }, indent=2))


def run(args):
    if args.command == "fetch-backbone":
        print(fetch_backbone(args.output))
        return

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    if args.command.startswith("train-"):
        from .training import train_context, train_prototypes

        if args.command == "train-prototypes":
            train_prototypes(args)
        else:
            train_context(args)
        return

    if args.command == "evaluate":
        try:
            from .evaluate import evaluate
        except ModuleNotFoundError as error:
            if error.name == "sklearn":
                raise RuntimeError("Install the evaluation dependencies with pip install '.[eval]'.") from error
            raise

    detector = JOT(args.backbone, heads=args.heads, device=args.device,
                   cuda_graph=False if args.no_cuda_graph else None)
    if args.command == "predict":
        predict_one(detector, args)
    elif args.command == "demo":
        demo_textures(detector, args.output_dir)
    elif args.command == "benchmark":
        benchmark_frames(detector, args)
    else:
        evaluate(detector, args.dataset, args.smooth_annotations, args.scope, args.output_dir)


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"jot: {error}\n")


if __name__ == "__main__":
    main()
