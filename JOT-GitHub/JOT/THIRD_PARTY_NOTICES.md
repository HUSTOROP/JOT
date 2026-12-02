# Third-party notices

- The INP-Former aggregation and decoder modules come from Wei Luo's implementation at revision `17d265381d9b323a2ef6e05aab0665a85edebe84`. MIT and Apache notices are retained for the corresponding code. [INP-Former source](https://github.com/luow23/INP-Former/tree/17d265381d9b323a2ef6e05aab0665a85edebe84) · [MIT license](jot/_vendor/licenses/INP-Former-MIT.txt)
- The DINOv2 encoder and layers are the Meta implementation bundled by that INP-Former revision. The encoder import is adjusted to use the packaged layers. [DINOv2 source](https://github.com/facebookresearch/dinov2) · [Apache-2.0 license](jot/_vendor/licenses/DINOv2-Apache-2.0.txt)
- The StableAdamW implementation comes from the same INP-Former revision and derives from PyTorch's AdamW. [PyTorch source](https://github.com/pytorch/pytorch/blob/main/torch/optim/adamw.py) · [PyTorch license notices](jot/_vendor/licenses/PyTorch-BSD.txt)
