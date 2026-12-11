# Gemma 4 31B and 26B-A4B in inference, and as image describers in SceneWorks: requirements

Status: approved by Michael on 2026-12-06, with the recommended choice for all five decisions in
section 6.

Changes from draft 0.1: Michael added `huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated` as a
second describer (2026-12-06). It needs one engine piece the 31B does not, the Gemma 4
mixture-of-experts layer (E3).

## 1. Goal

- **inference** runs both Gemma 4 vision-language models, 31B (dense) and 26B-A4B (mixture of
  experts), on MLX and Candle/CUDA: text, image and video input.
- **SceneWorks** offers two new optional describers wherever an image becomes a prompt (Create
  Prompt Batch from Dataset, and Prompt from image), built from the two builds Michael named on
  2026-12-06:
  - `huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2`
  - `huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated`

## 2. What the models are (read from the published files, 2026-12-06)

Both declare `Gemma4ForConditionalGeneration`, Apache-2.0, BF16, no audio encoder
(`audio_config: null`). Both are Google's instruction-tuned checkpoints with refusal directions
removed from the text model; both cards say the first 5 layers were left alone.

| | 31B | 26B-A4B |
|---|---|---|
| Build SceneWorks ships | `huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2` @ `7db456ef` | `huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated` @ `bfa65800` |
| Google's original | `google/gemma-4-31B-it` @ `842da379`, not gated | `google/gemma-4-26B-A4B-it` @ `4d7ae498`, not gated |
| Size at BF16 | 62.6 GB, 2 shards, 1,188 tensors | 51.6 GB, 2 shards, 1,013 tensors |
| Parameters (tied embedding counted once) | 31.3B | 25.8B |
| Read per token (my calculation) | all 31.3B | about 3.8B |
| Text layers | 60, hidden 5,376, 32 query heads | 30, hidden 2,816, 16 query heads |
| Sliding-window layers (window 1,024) | 50: 16 KV heads, head dim 256 | 25: 8 KV heads, head dim 256 |
| Full-attention layers (every 6th) | 10: 4 KV heads, head dim 512, K and V from one projection, 25% rotary | 5: 2 KV heads, otherwise the same |
| Feed-forward | one gated GELU MLP, 21,504 wide | one always-on gated GELU MLP (2,112 wide) **plus** 128 experts (704 wide), 8 used per token, with extra norms around each |
| Token embedding, tied output head | 262,144 × 5,376; logits soft-capped at 30 | 262,144 × 2,816; soft-capped at 30 |
| Vision encoder and projector | 27 blocks, hidden 1,152, 16 px patches | **identical shapes and tensor names** |

What inference has today:

| Part | In inference? |
|---|---|
| Gemma 4 text decoder: per-layer-type attention, K equal to V, soft-capping, `layer_scalar`, bidirectional attention inside an image span (`use_bidirectional_attention: vision`) | **Yes**, both backends (`Architecture::Gemma4`). Tested on `google/gemma-4-12B-it` only; never run on either of these checkpoints. |
| Gemma 4 mixture-of-experts layer (`enable_moe_block`: `router.proj`, `router.scale`, `router.per_expert_scale`, fused `experts.gate_up_proj` / `experts.down_proj`, `pre_feedforward_layernorm_2`, `post_feedforward_layernorm_1/_2`) | **No.** No code reads `enable_moe_block` on either backend. The expert kernels from Qwen3.5-MoE and gpt-oss exist to build on. |
| Vision encoder `model.vision_tower.*` (gated GELU MLP, sandwich norms, q/k norms, a 2-D position table, `std_scale`/`std_bias`) and projector `model.embed_vision.*` | **No.** inference has only the encoder-free front-end of Gemma 4 *unified* (12B), and even that is switched off as unvalidated (`gemma4_vision_is_validated() -> false`, candle-llm `provider.rs:1589`). |
| Draft model or MTP head in either checkpoint | none ship in the checkpoints (see D3) |

Image input (both models): the processor resizes each image, keeping its aspect ratio, to at most
280 soft tokens. Each soft token pools 3 × 3 patches of 16 px, so 280 tokens is about 0.65
megapixels. Video: 32 frames at 70 soft tokens each. Pixels are scaled to 0–1 with no mean/std
normalisation; the encoder applies its own `std_scale`/`std_bias`.

Chat format (both): Gemma 4's template with `enable_thinking` (`<|think|>`), tool calls and tool
responses. Recommended sampling: temperature 1.0, top-k 64, top-p 0.95.

**Not known:**

- whether either model describes images better than Qwen4-35B-A3B or Qwen3.8-27B for SceneWorks'
  prompts. The claim that Gemma 4 does comes from community opinion, not a measurement on our
  task;
- how the 31B and the 26B-A4B compare with each other at describing;
- whether abliteration changed how accurately either describes images.

AT2 measures all three.

## 3. Scope

In scope: both models on both backends; text, image and video input; thinking on and off; tool
calls; the draft models chosen in D3; batched decoding; q4, q8 and bf16 tiers of each; the two
SceneWorks image-to-prompt features.

Out of scope:

- other Gemma 4 sizes, and the Gemma 4 unified (12B) vision path, which is separate existing
  work;
- loading other people's GGUF, AWQ, NVFP4, FP8 or QAT files;
- LoRA loading and training for Gemma 4;
- the three text features that offer Qwen3.8-27B today (D5).

## 4. Requirements

### inference

- **E1. Both models load and run on both backends.** mlx-llm and candle-llm load
  `Gemma4ForConditionalGeneration` snapshots in Hugging Face's layout (`model.language_model.*`,
  `model.vision_tower.*`, `model.embed_vision.*`), dense or with `enable_moe_block`, and answer
  text, image and video requests. They reuse the existing Gemma 4 decoder. An unsupported config
  value is refused by name.
- **E2. Vision encoder.** Both backends implement the `gemma4_vision` encoder and projector once,
  for both models: aspect-preserving resize to a soft-token budget, patch embedding with the 2-D
  position table, 27 blocks, 3 × 3 pooling, `std_scale`/`std_bias`, and the projection into the
  decoder's width. Several images and video frames in one request each get their own span between
  the begin- and end-of-image tokens. The budget is a request parameter (D2).
- **E3. Mixture-of-experts layer.** Both backends implement Gemma 4's expert layer: the router
  with its scales, top-8 of 128 experts, the always-on MLP beside the experts, and the extra
  norms, as the reference combines them. It reuses the existing expert kernels, and quantised
  tiers keep the experts quantised in memory.
- **E4. Matches the reference.** Encoder, decoder and expert layer match Hugging Face
  transformers on small random models of both kinds: non-square images, several images in one
  prompt, a video, one-token-at-a-time decoding, a context longer than the 1,024-token sliding
  window, and a batch whose tokens route to different experts.
- **E5. Chat format.** Requests render Gemma 4's template with thinking on and off, tools,
  images and video. Text in a user message that looks like a control token (`<|think|>`,
  `<end_of_turn>`) is encoded as ordinary text.
- **E6. Speculative decoding and batching keep outputs exact.** `speculative: auto` uses the
  draft models chosen in D3, and several requests can decode together. Greedy output matches
  plain decoding, and sampled output keeps the model's distribution. When no draft is installed,
  or one does not fit, the request decodes without it.
- **E7. Three tiers of each model.** q4, q8 and bf16 snapshots are prepared ahead of time, so no
  tier quantises at load. Embedding and output head are 8-bit in q4, as in the Qwen tiers. The
  vision encoder stays BF16 in every tier: it is about 1.1 GB, and its precision feeds every token
  the decoder reads about the image.
- **E8. Memory admission.** Each tier is priced at what it keeps resident plus its working
  memory (image tokens, KV cache, draft). The price comes from two measured anchors per model and
  tier (fully resident and fully optimised) with the values between derived. A request that
  cannot fit is refused before weights load.
- **E9. Google's originals are first-class (if D1 (b) is chosen).** inference runs
  `google/gemma-4-31B-it` and `google/gemma-4-26B-A4B-it` as published, and prepares q4 and q8
  snapshots from them with the same tool. Nothing in the loader, descriptor, speculative decoding
  or admission depends on which build is loaded.

### SceneWorks

- **E10. Offered in both image-to-prompt features.** Gemma 4 31B and Gemma 4 26B-A4B appear
  beside the existing describers in Create Prompt Batch from Dataset and in Prompt from image,
  including several reference images and Ideogram's structured caption. The default describer
  follows D4.
- **E11. Same behaviour as the other tiered describers.** Both use the same editable
  instruction, saved presets, content exclusions, JSON fields and "Fit to" condensing. Fast runs
  with thinking off; Thorough runs with thinking on.
- **E12. Rows in the shared table.** Each model is one more entry in `TIERED_DESCRIBERS`
  (`crates/sceneworks-core/src/dataset_batch_describe.rs`) and `apps/web/src/tieredDescribers.js`,
  not another copy of the describer path.
- **E13. Catalog.** Each is an optional download with pinned revisions, named files, its licence,
  and a size and memory floor per tier. Installing one tier of one model never downloads another
  tier or the other model. A tier that is not installed or cannot fit is refused before the first
  image. The catalog text says the builds have reduced refusals.
- **E14. Traceable weights.** The shipped tiers are built from huihui-ai's builds at the pinned
  revisions in section 2 and hosted by SceneWorks. For each, a recorded check lists every tensor
  that differs from Google's original at the pinned revision. The vision encoder, the vision
  projector and the token embedding must not be among them.

## 5. Feature acceptance tests

- **AT1. Reference match on real weights.** For each model, with Google's checkpoint at bf16,
  one prompt with a non-square image gives the same greedy tokens as transformers for the first
  64 tokens. Any difference is reported with its position and the logit gap there.
- **AT2. Describing quality.** Gemma 4 31B and 26B-A4B (huihui's builds), Google's original 31B,
  Qwen4-35B-A3B and Qwen3.8-27B describe the same 20 images at the same tier with the production
  request, on both backends. Each Gemma model's share of valid JSON replies is no lower than
  Qwen4's. The descriptions are saved side by side for Michael to judge. A subset of 5 images also
  runs at each image budget D2 offers.
- **AT3. Speed.** On that set, mean decode speed is recorded per model, tier and backend, with
  and without speculative decoding, beside Qwen4 and Qwen3.8. `auto` is no slower than plain
  decoding on any tier.
- **AT4. Memory.** The two anchors per model, tier and backend are measured; the floors in the
  catalog come from them.
- **AT5. In the app.** On macOS and on Windows/CUDA, each tier of each model completes a dataset
  batch and a Prompt from image request. Installing one tier downloads only that tier. A tier too
  large for the machine is refused before any image.
- **AT6. Nothing else changes.** Existing describers keep their defaults, tiers and saved
  choices.

## 6. Decisions (the recommended option was approved in each)

Sizes are calculated from the tensor index, not measured. q4 assumes 4-bit groups of 64 with an
8-bit embedding and a BF16 vision encoder; q8 assumes 8-bit groups of 64. The KV cache stays
small because five of every six layers keep only the last 1,024 tokens.

| Model and tier | Resident weights (estimate) | KV cache at 8,000 tokens (estimate) |
|---|---:|---:|
| 31B q4 | about 19 GB | about 1.5 GB |
| 31B q8 | about 34 GB | about 1.5 GB |
| 31B bf16 | 62.6 GB | about 1.5 GB |
| 26B-A4B q4 | about 16 GB | about 0.4 GB |
| 26B-A4B q8 | about 28 GB | about 0.4 GB |
| 26B-A4B bf16 | 51.6 GB | about 0.4 GB |

### D1. Which weights inference treats as first-class

SceneWorks ships huihui-ai's builds either way, because Michael asked for them.

- **(a) huihui-ai's builds only.** Less to test.
- **(b) Also Google's two originals as published (recommended, high confidence).** The engine
  work is the same; AT1 and the E14 check need Google's weights anyway; and ChatWorks and DevWorks
  can then use Gemma 4 the way SW-F394 made Qwen4 available to them.

### D2. Image budget for describing

At the default 280 soft tokens an image is about 0.65 megapixels. SceneWorks shrinks images to
1 megapixel for the Qwen describers. I believe Gemma 4 was trained with budgets of 70, 140, 280,
560 and 1,120 tokens (medium confidence: I have not found it in these checkpoints' files; the
reference code will settle it).

- **(a) The engine accepts every budget the reference supports; the describers use 560
  (about 1.3 megapixels) (recommended, medium confidence).** Closest to what the Qwen describers
  see. AT2's subset shows whether 1,120 is worth the longer prefill.
- **(b) Fixed at 280.** Matches the models' default; fine detail may be lost.
- **(c) Let the user choose per run.** Another control in both dialogs.

### D3. Speculative decoding

The 31B reads all its weights for every token, so plain decoding will be slow: several times
slower than the 26B-A4B or Qwen4-35B-A3B, which read about 4B and 3B per token. inference has no
Gemma 4 draft today. Published drafts, all trained on Google's weights, not huihui's:

| Draft | For | Size | Licence | Engine work |
|---|---|---:|---|---|
| `google/gemma-4-31B-it-assistant` (`Gemma4AssistantForCausalLM`, 4 layers) | 31B | 0.94 GB | Apache-2.0 | New model type; one port serves both models |
| `google/gemma-4-26B-A4B-it-assistant` | 26B-A4B | 0.84 GB | Apache-2.0 | Same model type as above |
| `RedHatAI/gemma-4-31B-it-speculator.dflash2` | 31B | 5.49 GB | Apache-2.0 | Adapt the existing DFlash2 loader |
| `z-lab/gemma-4-31B-it-DFlash`, `z-lab/gemma-4-26B-A4B-it-DFlash` | both | 3.07 GB (31B); 26B not checked | Apache-2.0 (31B); 26B not checked | Not checked whether the existing DFlash2 loader reads this format |
| `RedHatAI/gemma-4-{31B,26B-A4B}-it-speculator.eagle3` | both | not checked | not checked | New method |

I found no DFlash2 draft for the 26B-A4B.

- **(a) Google's assistant for both models, plus RedHat's DFlash2 for the 31B; `auto` picks
  whichever measures faster per model, backend and tier (recommended, medium confidence).** The
  same approach SW-F394 used. Acceptance may be somewhat lower against huihui's builds than
  against Google's; AT3 measures it.
- **(b) Google's assistant only, for both.** Smallest and official; one port.
- **(c) No draft.** Least work. The 26B-A4B may be fast enough without one; the 31B will be the
  slowest describer offered.

### D4. Default describer

- **(a) Keep the 8B Vision Captioner as default (recommended).** Decide again after AT2.
- **(b) Make one of the Gemma models the default where it fits.** That puts a 16–19 GB download
  in front of new users before AT2 has shown it is better.

### D5. The three text features that offer Qwen3.8-27B

These are Refine prompt, the MiniMax-H3-Image prompt expander and the film planner.

- **(a) Leave them on Qwen3.8 (recommended).** You asked for image describers, and each of these
  needs its own quality check.
- **(b) Add the Gemma models to them too.**

## 7. Risks

- Neither checkpoint has run in inference; only the 12B unified checkpoint has goldens.
  Differences in the full-attention layers (K equal to V, few KV heads, head dim 512) are the
  likeliest place for a bug that short prompts hide; E4's long-context case covers it.
- The expert layer's exact formula (how the router's two scales, the always-on MLP and the three
  extra norms combine) is read from the reference code, not from the config. E4's routing case
  checks it.
- The 26B-A4B card says no ablation was done on "the 256 experts per layer"; its config has 128.
  The E14 tensor check shows what actually changed.
- 24 GB cards: 31B q4 is about 19 GB of weights before the draft, the image tokens and the KV
  cache. It probably fits without a draft; with one it may not. 26B-A4B q4, at about 16 GB,
  should fit. AT4 settles both floors.
- huihui's 31B card reports perplexity on an unspecified text set (13,161 against 14,875 for the
  base). The numbers are not usable as a quality signal; AT2 is.

## 8. References

- Builds: https://huggingface.co/huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2,
  https://huggingface.co/huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated
- Google's originals: https://huggingface.co/google/gemma-4-31B-it,
  https://huggingface.co/google/gemma-4-26B-A4B-it
- Reference code: `src/transformers/models/gemma4/` in huggingface/transformers (the checkpoints
  name `5.5.0.dev0`)
- Existing describers: CodeGraph SW-F362, SW-F365, SW-F374, SW-F394;
  `docs/qwen4-describer/REQUIREMENTS.md`
- Existing engine code in inference: `crates/contracts/core-llm/src/model_config.rs`
  (`Architecture::Gemma4`), `crates/llm/{mlx-llm,candle-llm}/src/models/gemma4_mm.rs`, the
  Qwen3.5-MoE expert path
