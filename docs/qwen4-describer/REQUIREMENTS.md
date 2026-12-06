# Qwen4-35B-A3B in inference, and as an image describer in SceneWorks: requirements

Status: approved by Michael on 2026-12-04, with the recommended choice for all six decisions in
section 6. Tracked in CodeGraph as SW-F394.

## 1. Goal

- **inference** runs Qwen4-35B-A3B on MLX and Candle/CUDA: text, image and video input. Qwen's
  official checkpoint and uncensored builds of it both run. ChatWorks and DevWorks need the
  official one (added by Michael, 2026-12-04).
- **SceneWorks** offers it as another optional model wherever an image becomes a prompt: Create
  Prompt Batch from Dataset, and Prompt from image.

## 2. What the model is (read from the published files, 2026-12-04)

Source: `Qwen/Qwen4-35B-A3B` @ `849378c8`, Apache-2.0, `model_type: qwen4_moe`, 113.7 GB at BF16.
It is the only open Qwen4 checkpoint the release blog covers.

| Part | BF16 size | Already in inference? |
|---|---:|---|
| Mixture-of-experts weights (256 experts, 8 used per token) | 64.4 GB | Yes: `qwen3_5_moe`, both backends |
| N-gram lookup table (320 million rows of 128 numbers) | 41.0 GB | **No** |
| Gated DeltaNet (30 layers) and attention (10 layers) | 2.9 GB | DeltaNet yes; sparse attention **no** |
| Token embedding and output head | 2.0 GB | Yes |
| MTP head (the model's own draft head) | 1.7 GB | Partly: the Qwen3.5 head has no residual mixing or sparse attention |
| Vision encoder (27 blocks, 16 px patches) | 0.9 GB | Expected to reuse the Qwen3.5 encoder; not yet compared |
| Residual mixing weights | 0.7 GB | **No** |

Three mechanisms are new:

1. **N-gram lookup table.** Layer 2 hashes the last two and last three token ids into 16 row
   numbers and reads those rows. That is 4 KB per token at BF16, so the table can stay on disk.
2. **Sparse attention.** Every fourth layer scores groups of four tokens and attends to the best
   512 groups (2,048 tokens). Below about 2,048 tokens of context this equals ordinary attention.
   SceneWorks shrinks each image to 1 megapixel, at most 1,024 tokens, and a describe reply may
   run to 4,096 tokens, so a long reply or a several-image prompt passes the limit. An
   implementation that skips the selection would pass short tests and be wrong there.
3. **Four residual streams.** Each block reads a learned mix of four copies of the hidden state
   and writes back to all four.

The vocabulary is the Qwen3.5 one. The chat format is new: thinking levels are `xhigh`, `high`
(default), `low` and `off`.

**Not known:** whether Qwen4 describes images better than Qwen3.8-27B. Qwen publishes no
captioning results, and the release is aimed at agentic work. AT2 measures it.

## 3. Scope

In scope: both backends; text, image and video input; thinking levels; tool calls; the MTP head;
the DFlash2 draft; batched decoding; q4, q8 and bf16 tiers; the two SceneWorks image-to-prompt
features.

Out of scope:

- `Qwen3.8-Flash-Next` (`qwen4_exp`), which shares the architecture but is a different checkpoint;
- loading other people's GGUF, FP8, NVFP4 or oQ files;
- LoRA loading and training for Qwen4;
- the three text features that also offer Qwen3.8-27B (D5).

## 4. Requirements

### inference

- **E1. Loads and runs on both backends.** mlx-llm and candle-llm load `qwen4_moe` snapshots and
  answer text, image and video requests. They reuse the existing Gated DeltaNet, expert routing
  and vision code. An unsupported config value is refused by name.
- **E2. Matches the reference.** Hashing, sparse selection and residual mixing match Hugging Face
  transformers on a small random model, including contexts longer than the 2,048-token budget,
  decoding one token at a time, and prompts with images.
- **E3. The lookup table stays out of GPU memory.** Both backends read only the rows a request
  needs, from the memory-mapped file. The table is not copied into RAM or VRAM at load.
- **E4. Chat format.** Requests render Qwen4's format with all four thinking levels, tools and
  images. Text in a user message that looks like a control token (`<think>`, `<|im_end|>`) is
  encoded as ordinary text.
- **E5. Speculative decoding and batching keep outputs exact.** `speculative: auto` can use the
  MTP head or the DFlash2 draft, and several requests can decode together. Greedy output matches
  plain decoding, and sampled output keeps the model's distribution. Rewinding a rejected draft
  restores the DeltaNet state, the attention cache, the sparse index and the lookup table's short
  history.
- **E6. Three tiers.** q4, q8 and bf16 snapshots are prepared ahead of time, so no tier quantises
  at load. Embedding and output head are 8-bit in q4, as in the Qwen3.8 q4 tier. D2 sets the
  lookup table's precision.
- **E7. Memory admission.** Each tier is priced at what it keeps resident plus its working
  memory, without the on-disk table. When the MTP head does not fit, the request runs without it.
  A request that cannot fit is refused before weights load.
- **E13. The official model is first-class.** inference runs `Qwen/Qwen4-35B-A3B` as published, and
  prepares q4 and q8 snapshots from it with the same tool, on both backends. Nothing in the loader,
  descriptor, speculative decoding or admission depends on which build is loaded. ChatWorks and
  DevWorks use it for chat and agent work, so thinking levels, tool calls across turns, prefix
  reuse and contexts well past 2,048 tokens work, not only describer requests.

### SceneWorks

- **E8. Offered in both image-to-prompt features.** Qwen4 appears beside the existing describers
  in Create Prompt Batch from Dataset and in Prompt from image (including several reference images
  and Ideogram's structured caption). The Vision Captioner (Qwen3-VL-8B) stays the default, and
  Qwen3.8-27B stays available.
- **E9. Same behaviour as the Qwen3.8 describer.** It uses the same editable instruction, saved
  presets, content exclusions, JSON fields and "Fit to" condensing. Fast runs with thinking
  `off`; Thorough runs with thinking `high`.
- **E10. One shared path for describers with tiers.** The checks that name Qwen3.8 today (the API,
  worker, scheduler and web `qwen38Utility.js`) become one table of describers with tiers. Qwen4
  is a row in it, not a second copy.
- **E11. Catalog.** Qwen4 is an optional download with pinned revisions, named files, its
  licence, and a size and memory floor per tier. Installing q4 never downloads q8 or bf16. A tier
  that is not installed or cannot fit is refused before the first image.
- **E12. Traceable weights.** The shipped tiers are built from the build chosen in D1 at a pinned
  revision. A recorded check lists every tensor that differs from Qwen's release. The vision
  encoder, lookup table and MTP head must not be among them.

## 5. Feature acceptance tests

- **AT1. Reference match on real weights.** With Qwen's official checkpoint at bf16, one image
  prompt over 2,048 tokens gives the same greedy tokens as transformers for the first 64 tokens. Any difference is reported with its
  position and the logit gap there.
- **AT2. Describing quality.** Qwen4 and Qwen3.8-27B describe the same 20 images at the same tier,
  with the production request, on both backends. Qwen4's share of valid JSON replies is no lower.
  The two sets of descriptions are saved side by side for Michael to judge.
- **AT3. Speed.** On that set, Qwen4's mean decode speed beats Qwen3.8-27B at the same tier with
  its best speculative setting, on both backends.
- **AT4. Memory.** Peak GPU memory at the smallest and largest tier is measured on each backend
  and shows the lookup table is not resident. The middle tier is estimated and labelled so.
- **AT5. In the app.** On macOS and on Windows/CUDA, each of the q4, q8 and bf16 tiers completes a
  dataset batch and a Prompt from image request. Installing one tier downloads only that tier. A
  tier too large for the machine is refused before any image.
- **AT6. Nothing else changes.** Existing describers keep their defaults, tiers and saved choices.
- **AT7. The official model works for chat.** On both backends, the official checkpoint as
  downloaded, and q4 and q8 snapshots prepared from it, each complete a multi-turn chat with
  thinking, a tool call whose result is used in the next turn, and a context over 16,000 tokens.

## 6. Decisions (the recommended option was approved in each)

Sizes below are calculated from the tensor headers, not measured.

| Tier | Resident weights | Table at 4-bit | Table at 8-bit | Table at BF16 |
|---|---:|---:|---:|---:|
| q4 | 22.1 GB (20.6 GiB) | 34 GB download | 44 GB | 63 GB |
| q8 | 39.4 GB (36.7 GiB) | 51 GB | 61 GB | 80 GB |
| bf16 | 72.7 GB (67.7 GiB) | 84 GB | 94 GB | 114 GB |

### D1. Which weights SceneWorks ships

This affects SceneWorks only. inference runs the official weights as well (E13).

Today's Qwen describers are uncensored builds. On one uploader's test of 100 harmful prompts, the
original Qwen4 refused 98 with thinking off. That test was not about describing images.

- **(a) `aimeri/Qwen4-35B-A3B-heretic` @ `589cbbc5` (recommended, medium confidence).** 29 of its
  33 weight files are byte-identical to Qwen's, including the whole lookup table, and so are its
  tokenizer files. Its card says it changed 31 tensors and left the vision encoder and MTP head
  alone; E12 checks that. Its reported drift from the original is small (KL 0.045). It is hours
  old with no recorded downloads, so SceneWorks would host all three tiers itself.
- **(b) Wait for huihui-ai**, who made the two current Qwen builds. Nothing for Qwen4 exists yet.
  The engine work does not depend on this, so we can swap builds until the tiers are published.
- **(c) Qwen's original weights.** Cleanest source, but likely to refuse some images.

### D2. Precision of the lookup table

It costs download and disk space, not GPU memory.

- **(a) Match the tier: 4-bit, 8-bit, BF16 (recommended, medium confidence).** Downloads are
  34, 61 and 114 GB. The published MLX 4-bit and llama.cpp Q4 files are about the same size as
  our q4, so they also quantise the table. AT2 would expose a quality loss.
- **(b) 8-bit for q4 too.** Adds 10 GB to the q4 download for a closer match.

### D3. 24 GB graphics cards

Qwen3.8-27B q4 fits these cards with a 21 GB floor. Qwen4 q4 starts about 4 GiB larger, so
it probably will not fit as is. Keeping the token embedding in system RAM, freeing the vision
encoder after it runs, and dropping the MTP head would save about 1.8 GiB. I have low confidence
that this is enough.

- **(a) Build the three savings, measure, and set the floor from the result (recommended).** If
  24 GB still does not fit, Qwen3.8-27B q4 stays the choice for those cards.
- **(b) Require 24 GB.** This adds running some experts from system RAM, which is a larger piece
  of engine work and slower.

### D4. Default describer

- **(a) Keep the 8B Vision Captioner as default (recommended).** Decide again after AT2.
- **(b) Make Qwen4 the default where it fits.** That puts a 34 GB download in front of new users.

### D5. The three text features that also offer Qwen3.8-27B

These are Refine prompt, the MiniMax-H3-Image prompt expander, and the film planner.

- **(a) Leave them on Qwen3.8 (recommended).** You asked for an image describer, and each of
  these needs its own quality check.
- **(b) Add Qwen4 to them too.** E10's shared table makes the wiring smaller.

### D6. The DFlash2 draft for Qwen4

`RadixArk/Qwen4-35B-A3B-Dflash2` (0.8 GB, published 2026-12-03) is a small model that proposes
seven tokens at a time. On Qwen3.8-27B the same method beat the MTP head on CUDA bf16 (60 against
42 tokens per second, SW-F391). RadixArk reports 2.8 to 5.5 output tokens per check at temperature
1.0, with thinking on; nobody has reported describer requests. Our DFlash2 loader needs two
changes: this draft is causal, and it reads Qwen4's four-stream hidden states.

- **(a) Include it, after the MTP head works (recommended, medium confidence).** `auto` picks
  whichever measures faster. The repository declares no licence, so SceneWorks would download it
  from RadixArk at a pinned revision and not re-host it unless they add one.
- **(b) MTP only.** Less engine work, and one fewer third-party file.

**Outcome.** Inference measured DFlash2 (draft loaded at q8) faster than MTP and plain decoding on
all six backend and tier pairs, so `auto` prefers it for Qwen4. The bf16 tier starts at depth 2 on
MLX and 6 on CUDA.

## 7. Risks

- The architecture is new everywhere. llama.cpp has an open CUDA crash in its Qwen4 MTP path
  (ggml-org/llama.cpp issue 33673), and transformers has open fixes for offloading.
- Reading table rows needs each token id on the CPU before the next step. That may cost some
  speed on both backends; AT3 covers it.
- A slow external drive holding the table will slow every token. The catalog text should say so.

## 8. References

- Release blog: https://huggingface.co/blog/qwen4
- Model card and files: https://huggingface.co/Qwen/Qwen4-35B-A3B
- Reference code: `src/transformers/models/qwen4_moe/` in huggingface/transformers @ `5851118f`
- Existing describer: CodeGraph SW-F362, SW-F365, SW-F374, SW-F391;
  `docs/qwen38-block-draft/REQUIREMENTS.md`
- Existing engine code: `crates/llm/{mlx-llm,candle-llm}/src/models/qwen35.rs` in inference
