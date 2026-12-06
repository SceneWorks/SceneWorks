# Regional detector qualification

The comparison measures SuSy patch scores and AuthentiLens pixel scores on the
same held-out photographic edits. It produces evaluation evidence for SW-7307.
The regional display decision applies only to the measured scope.

## Inputs and isolation

- **SuSy**, Apache-2.0 weights. The benchmark uses the official six-way CPU
  model and computes each patch's synthetic score as one minus the authentic
  probability. It passes native-resolution 224 × 224 RGB patches as
  float32 NCHW in [0, 1], covers edges with a final anchored patch and averages
  overlapping scores. Smaller rasters use edge padding. The authors evaluated
  fully generated FLUX.1-dev and SD3 Medium images separately. They explicitly
  exclude inpainting and synthetic-versus-human illustration use.
  [Pinned model card](https://huggingface.co/HPAI-BSC/SuSy/blob/78b4dabc543efb84384aa5605f93063c2d1b45fe/README.md)
- **AuthentiLens DeepLabV3+**, MIT weights. The ResNet-50 segmenter trained on
  masked TGIF Stable Diffusion 2 and SDXL fully regenerated edits. Load only the
  exact, weights-only state dictionary. The benchmark constructs the segmenter
  with segmentation-models-pytorch 0.5.0, disables pretrained encoder
  downloads and registers the training-time decoder alias. It follows the
  author's RGB bilinear resize to 512 × 512, ImageNet normalization, sigmoid
  and 8-bit bilinear projection to the target raster. It also reports the
  author's 0.70 default threshold and a separately frozen calibration threshold.
  [Pinned model card](https://huggingface.co/iamgarvit/authentilens-weights/blob/f6cbed5c90a5b2a1f7919a1794ae50d1228ad0eb/README.md)
- **MagicBrush**, CC BY 4.0. Kai Zhang, Lingbo Mo, Wenhu Chen, Huan Sun and
  Yu Su produced the dataset from COCO photographs edited with DALL-E 2. Use
  first-turn test targets and derive the human-drawn edit regions from the
  alpha channel of each paired RGBA masked photograph. Following the author's
  rule, any alpha value below 255 belongs to the edit region, including
  antialiased pixels. Require the source mask to match the target dimensions.
  Re-encode both input types as RGB PNG and resize pristine originals to
  match the target raster using bilinear resampling.
  [Pinned dataset](https://huggingface.co/datasets/osunlp/MagicBrush/tree/6c254560879df7851233ea0fd2ae2a62764d0ef2)
  · [Author's mask rule](https://github.com/OSU-NLP-Group/MagicBrush/issues/10#issuecomment-1924847468)
  · [Paper](https://arxiv.org/abs/2306.10012)
- Exclude COCO source IDs from every published TGIF original split and SuSy
  COCO split using the pinned numeric source indexes. Group edited and pristine
  cases together. Use a stable source hash to assign calibration/test and cap
  each split and mask-size stratum before any scoring. This holds out source
  identities and DALL-E 2 from the segmenter's training, within the limits of
  the authors' published manifests. The single-generator comparison cannot
  establish regional accuracy across editors or human-made image categories.
  [TGIF source metadata](https://github.com/IDLabMedia/tgif-dataset/tree/fc5c557bd1a2d49a5dabc3676a54cfc44798f4ea/metadata)
  · [SuSy source index](https://huggingface.co/datasets/HPAI-BSC/SuSy-Dataset/blob/eab3719e560d0f98c61616d3b6c35588426a17fa/susy_dataset.json)

The exact SuSy archive SHA-256, length and published origin are recorded in
`regional_assets.json`. A static read of that archive examined the ZIP members,
TorchScript source records and pickle opcodes without deserializing or
executing them. The source contained common CNN operations, a local feature
extractor and MLP, and standard Torch/TorchVision modules. The pickle globals
in model state referred to those modules, tensor storages and rebuild helpers.
The constant pickle was an empty tuple. A matching digest is necessary before
loading because TorchScript uses an executable model format. Limit this load
to the dedicated hosted, credential-free CPU evaluation job. Acquire files
before scoring, keep credentials out of the job, and use network isolation for
the scoring process. The loader checks for the dedicated Actions marker,
an unprivileged Linux process and a network namespace containing only loopback.
Treat this archive as an evaluation input.

## Evidence

```sh
python scripts/image_analysis/regional_prepare.py "$workdir"
python scripts/image_analysis/regional.py "$workdir" "$output"
```

Acquisition downloads six individually verified test shards and removes each
shard after reading it. Acquisition records the eligible and selected pair
counts per split and mask-size stratum after alpha decoding. Pin Python 3.12 on the hosted job with CPU torch 2.11.0,
torchvision 0.26.0, segmentation-models-pytorch 0.5.0, timm 1.0.26,
Pillow 13.0.0, NumPy 2.4.3 and PyArrow 23.0.1. The scorer uses the prepared
rasters, pinned weights and optional global score evidence from the work
directory. Join global scores to the exact input SHA-256 and measure localizer
outputs regardless of the global score. Scores and the global threshold use
0–100 evidence points. The low range excludes the threshold itself. Only a
whole-image scorer receipt with the qualification profile can satisfy the
regional display gate. The results retain pilot metrics when supplied.
CPU timings cover per-model loading and per-image preprocessing, inference
and raster projection. Peak RSS covers the shared scorer process.

The calibration search uses a 5% pristine alert budget. An alert requires at
least eight pixels and at least 0.1% of the input raster above the pixel
threshold. Report per-source pixel average precision, IoU, Dice and predicted
area. Use matched sources for the average-precision difference, bootstrap
source-level means and use Wilson intervals for alert and localization rates.
The report requires global scores for every small test edit and pristine
test source, at least 20 low-score small edits and 40 low-score pristine
sources, and a 95% upper bound of 10% on false alerts both across all pristine
sources and within the low-score pristine group. The small, low-score edit
group also requires lower bounds of 0.10 on mean IoU and 25% on localization
rate at IoU ≥ 0.10, plus a positive average-precision gain over SuSy. These are prospective
qualification bounds for the regional comparison. The whole-image tests use
their own accuracy requirements.
