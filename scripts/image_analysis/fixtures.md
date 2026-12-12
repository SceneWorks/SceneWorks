# Image analysis acceptance fixtures

The manual fixture producer requires a successful independent robust-confirmation artifact. It checks the archive digest, producer, frozen scorer, original bytes and counts for all six categories before invoking the two pinned ONNX graphs on the SceneWorks product images. The reference tolerance is 0.001 points on the 0–100 scale. Regional results were unavailable for this detector version.

Dispatch from the exact reviewed producer branch. Set `ref` to that branch, `head` to its full SHA and `pin` to its Cargo.lock inference revision. Set `e4_id` and `e4_sha256` to the qualified artifact ID and its lowercase archive digest without the `sha256:` prefix.

```sh
gh workflow run cv-provider-validation.yml -R SceneWorks/SceneWorks --ref "$ref" \
  -f source_sha="$head" -f inference_sha="$pin" -f backend=image-analysis-cpu \
  -f analysis_profile=fixtures -f fixture_e4="$e4_id:$e4_sha256" \
  -f build_only=false -f mac_go=false
```

With `build_only=true` the job verifies the source, gate, pinned asset bytes and exact JPEG decoder proof. A successful production run uploads `installed-image-analysis-fixtures`. Pass the artifact's ID, producer SHA and digest to the installed acceptance workflow. `fixture.json` binds the two product references to the E4 artifact ID and frozen scorer digest. `parity.json` contains canonical RGB8 PNG references for all three interpretations. Each entry binds the encoded PNG SHA-256, width, height and interleaved RGB8 SHA-256. Supply the SHA-256 of its exact bytes as `SCENEWORKS_IMAGE_AI_PARITY_REFERENCE_SHA256` and the trusted E4 report's `frozen_sha256` as `SCENEWORKS_IMAGE_AI_PARITY_CALIBRATION_SHA256`. Attribution and encodings are in `parity-sources.json`.

The product JPEG stores 4608 × 2304 grayscale pixels with EXIF orientation 6. Its quality-100 encoding uses one gray value per 8 × 8 block. The producer checks the exact encoded digest and the interleaved RGB8 digest independently measured by the product's Rust image 0.25.10 / zune-jpeg 0.5.15 decoder. It also verifies that Pillow decoded every original block exactly. The product PNG comes from the checked-in FLUX.2 reference with a deterministic sequence of gray blends. Each candidate gets its own reference score on its actual encoded representation. The producer requires an inconclusive result from at least one of the two product files. The native parity images retain the exact interleaved RGB8 from their qualified originals. They undergo no resize, EXIF rotation or model rerun.

For local checks of the gate, JPEG and pinned source assets without model execution, run the following from the repository root.

```sh
uv run --no-project --python 3.12 --with Pillow==13.0.0 python -m unittest discover \
  -s scripts/image_analysis -p test_fixtures.py
actionlint .github/workflows/cv-provider-validation.yml
```
