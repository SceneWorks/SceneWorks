# Community Forensics fine-tune comparison

The manual image analysis dispatch accepts `analysis_candidates=frontier`.
It compares Detectra v3 and Thermostatic Frontier in that order. Both
publish MIT-licensed single-file ONNX weights. Exact revisions and SHA-256
digests live in [models.py](models.py). The original comparison is still
the default. The second comparison uses the same corpus, transformations,
calibration rule and E4 thresholds. It evaluates whole-image scores only.

Both models accept FP32 RGB at 384 × 384 after the original Community
Forensics preprocessing and emit one FP32 synthetic-class logit. Both
ONNX files use opset 17 and FP16 weights. Detectra names the input and
output `pixel_values` and `logit` and fixes the batch size to one.
Thermostatic names them `images` and `logits` and allows a dynamic batch.
The benchmark uses batch one on the CPU and fits score bands from
SceneWorks calibration data. The report includes original-image latency,
process peak RSS, SHA-256 and reference scores by calibration category.

## Training-data overlap

Detectra includes human paintings from WikiArt and its own webpage
screenshots. Its published source registry also includes WildRF,
CommunityForensics-Small, COCO, and multiple synthetic image collections.
The registry names none of the SceneWorks E4 collection repositories.
A painting could appear in both WikiArt and the Art Institute collection.
The authors do not publish a complete byte-hash index suitable for
excluding every such overlap. [Author's training sources](https://github.com/ashhart/Detectra/tree/339a548ce88ccca2e7a58245c02b03ca656f84ac/eval)

Thermostatic reports training on GPT Image 2 and Qwen-Image variants.
Those two generator families have examples in the SceneWorks held-out
set. The 752 qualification manifest source SHA-256s matched zero of the
40,290 public `content_sha256` values in the 213 Parquet files of the
pinned frontier dataset. This comparison covers exact source bytes.
The author omitted per-image identifiers from the older mixed training
corpus, which also contains WikiArt. Independence from SceneWorks
calibration and independence from upstream training are separate claims.
[Author's training composition](https://huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08/blob/16db135220b318d811b207db576d90368980b595/metadata/dataset_composition.json)
[Public hash inventory](https://huggingface.co/datasets/Thermostatic/frontier-synthetic-images-2026/tree/cb1df71639329a7e7b21a75bb6e838f3e38434cf)
