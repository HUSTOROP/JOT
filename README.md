# Just One Touch (JOT)

JOT localizes surface anomalies from a single RGB tactile frame. A frozen DINOv2 ViT-B/14 with registers encodes the 0° and 90° views at 504 × 504. JOT refines intrinsic normal prototypes and estimates a local context correction on the resulting 36 × 36 feature grid. It aligns and fuses the two responses at the original image resolution.

## Run the 18 texture examples

Use Python 3.11 or newer. Install a CUDA build of PyTorch for GPU inference. JOT also supports CPU inference. [PyTorch installation](https://pytorch.org/get-started/locally/)

    python -m pip install .
    python -m jot fetch-backbone
    python -m jot demo --output-dir outputs/demo

The demo reads the 18 original 640 × 480 tactile frames in [jot/examples/textures](jot/examples/textures). It writes one native-size PNG heatmap per image and records frame scores in `predictions.json`. The [image manifest](jot/examples/textures/manifest.json) records image checksums and the corresponding rendered heatmap hashes from the verified CUDA run.

`fetch-backbone` downloads the public DINOv2 checkpoint to the PyTorch cache and verifies its SHA-256. Pass `--backbone path/to/dinov2_vitb14_reg4_pretrain.pth` to use an existing copy with any model command. [DINOv2 checkpoints](https://github.com/facebookresearch/dinov2#pretrained-models)

The three trained JOT weights are in [jot/weights](jot/weights) as lossless `.pth.xz` files. JOT restores the original checkpoint bytes in memory and checks their SHA-256 before loading. The same commands also accept the uncompressed checkpoints exported by `train-context`.

## Detect a new frame

    python -m jot predict --image path/to/frame.jpg --output-dir outputs/example

This command writes the anomaly map (`anomaly_map.npy`), blue-to-red heatmap, overlay, and frame score (`prediction.json`). Blue marks lower responses and red marks higher responses within the current frame. The frame score averages the top 1% of pixels after Gaussian smoothing with a standard deviation of 4 pixels at the original resolution.

    from PIL import Image
    from jot import JOT

    detector = JOT()
    with Image.open("path/to/frame.jpg") as frame:
        score, anomaly_map = detector.predict(frame)

## Checkpoint provenance

The bundled checkpoint is the JOT **20+8 epoch** configuration used for the 18 texture examples. Both stages use HUST-Tac `smooth/Normal` as source data.

| Stage | Epochs | Training images | Input | Batch size |
| --- | ---: | ---: | --- | ---: |
| Intrinsic prototype reconstruction | 20 | 966 | 392 × 392 | 16 |
| Normal-context head | 8 | 798 | 392 × 392 | 12 |

The context stage uses synthetic corruptions of the source normal frames with 28 capture groups held out for validation. The [checkpoint manifest](jot/weights/manifest.json) records the training settings, inference parameters, and file checksums.

## Train and evaluate on HUST-Tac

Use the standard HUST-Tac directory layout with numeric filenames and the official segmentation archive for smooth samples. [HUST-Tac dataset](https://github.com/HUSTOROP/Hust-Tac-Dataset) · [HUST-Tac segmentation](https://github.com/HUSTOROP/Hust-Tac-Seg)

    python -m jot train-prototypes --dataset path/to/HUST-Tac --output checkpoints/prototypes.pth
    python -m jot train-context --dataset path/to/HUST-Tac --smooth-annotations path/to/HUST-TAC-Seg.zip --prototypes checkpoints/prototypes.pth --output checkpoints/retrained-heads

Pass `--heads checkpoints/retrained-heads` to use the exported heads in inference or evaluation.

    python -m pip install ".[eval]"
    python -m jot evaluate --dataset path/to/HUST-Tac --scope rough
    python -m jot evaluate --dataset path/to/HUST-Tac --smooth-annotations path/to/HUST-TAC-Seg.zip --scope both

Evaluation reports image AUROC, pixel AUROC, and AUPRO up to 30% pixel FPR. The rough scope evaluates the three held-out rough textures. The all-entry scope also includes the smooth training normals. To benchmark sequential inference on decoded frames, run `python -m jot benchmark frame1.jpg frame2.jpg --warmup 20 --rounds 32`.

## Third-party code

See the [third-party notices](THIRD_PARTY_NOTICES.md) for the bundled DINOv2 and INP-Former components and their licenses.
