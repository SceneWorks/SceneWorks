# SW-6062 RefMod terminal campaign — required assets

None of these files are committed, uploaded or embedded anywhere: the campaign reads them in place
on the runner, verifies every SHA-256 against the selection manifest first, and keeps every
artifact derived from them (RefMods, renders, frames, exports) under the runner-local work root.
The uploaded evidence is JSON only (hashes, settings, ids, scores). Both repositories are public.

| asset | provided by | where the workflow expects it |
|---|---|---|
| Two-person identity set: per person 8 `creation` + 2 `held_out` stills (PNG/JPEG, short edge >= 1024) | operator (personal images) | `asset_root` input — MLX: read in place on the Mac (`/Users/michael/test_images`); CUDA: a private copy on the Windows runner (`C:\sw-work\refmod-acceptance-assets`) |
| Selection manifest `{source_root, persons: {<name>: {creation: [{file, width, height, note}], held_out: [...]}}, sha256: {<relative file>: <hex>}}` | operator | `selection` input (default `<asset_root>/selection.json`) |
| Short clip (continuation source, Ref2VA clip, mixed-media RefMod), GIF, three masks, a voice-free audio bed | generated on the runner by ffmpeg (`lavfi` test sources; non-personal) | `<work_root>/media/` |
| Community RefMods `malcolmrey/minimaxh3@10f31036` (adele, agusia) + the aaliyah RefLoRA (must be refused) | Hugging Face, Apache-2.0 | downloaded by the product's own import job only when `community_license_acknowledged` is true; otherwise the case is reported `not_run` |
| MiniMax-H3 weights (`MiniMaxAI/MiniMax-H3@939557dc`: slice, DiT, text encoder) | runner model library | `model_library` input (the Hugging Face home the product binds) |
| An installed MiniMax-H3 LoRA (LoRA+RefMod, pre-existing reference+LoRA) and a Ref2VA turbo adapter | operator | `request.lora = {id, strength}`, `request.turbo = {id, steps}`; absent, those cases are reported `not_run` with the input that enables them |
| ComfyUI + MiniMax-H3 install and an API-format workflow with `{{REFMOD_PATH}}`/`{{PROMPT}}`/`{{SEED}}`/`{{STEPS}}`/`{{WIDTH}}`/`{{HEIGHT}}`/`{{FRAMES}}` placeholders | operator (cv-oracle-provision on the CUDA box) | the optional `comfy-reference` lane only: `comfy_url`, `comfy_workflow` |
