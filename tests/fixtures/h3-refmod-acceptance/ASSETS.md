# SW-6062 RefMod terminal campaign — required assets

None of these files are committed, uploaded or embedded anywhere: the campaign reads them in place
on the runner, verifies every SHA-256 against the selection manifest first, pseudonymizes the
person keys to `subject_a`/`subject_b`, and keeps every artifact derived from them (RefMods,
renders, frames, exports) in the runner-local run directory. The uploaded evidence is JSON only
(pseudonymized ids, hashes, settings, gate verdicts, scores). Both repositories are public.

| asset | provided by | where the workflow expects it |
|---|---|---|
| Two-person identity set: per person 8 `creation` + 2 `held_out` stills (PNG/JPEG, short edge >= 1024). `held_out[0]` is used as keyframe/reference input, `held_out[1]` only as the face-scoring reference | operator (personal images) | a directory on the runner, named by the runner's private config file — never a workflow input |
| Private config `{"asset_root": "...", "selection": "..."}` (`selection` defaults to `<asset_root>/selection.json`) | operator, per runner | `asset_config` input; default MLX `~/.sceneworks/refmod-acceptance.json`, Windows `C:\sw-work\refmod-acceptance.json`. A runner without it fails the lane with an actionable message |
| Selection manifest `{source_root, persons: {<key>: {creation: [{file, width, height, note}], held_out: [...]}}, sha256: {<relative file>: <hex>}}` | operator | the config's `selection` |
| Short clip (continuation source, Ref2VA clip, mixed/numeric RefMods), GIF, three masks, a voice-free audio bed | generated on the runner by ffmpeg (`lavfi`; non-personal) | `<run dir>/media/` |
| Community RefMods `malcolmrey/minimaxh3@10f31036` (adele, agusia) + the aaliyah RefLoRA (must be refused) | Hugging Face, Apache-2.0 | downloaded by the product's own import job only when `request.community_license_acknowledged` is true (default false → `not_run`) |
| MiniMax-H3 weights (`MiniMaxAI/MiniMax-H3@939557dc`) | runner model library | `model_library` input |
| The CUDA card | operator | `request.cuda_uuid` (required for CUDA; bound by UUID so a training card is never taken) |
| An installed MiniMax-H3 LoRA, a Ref2VA turbo adapter, and the pre-feature output digest of the reference+LoRA render | operator | `request.lora`, `request.turbo`, `request.preexisting_baseline.sha256`; absent → those cases are `not_run` |
| ComfyUI + MiniMax-H3 install: `extract_mod.py`'s node directory, its Python, the bf16 fl2va, text-encoder, fp16 video VAE and fp32 audio VAE files `comfy-reference-workflow.json` names, the folder its RefMod loader reads, and the running server's URL | operator (cv-oracle-provision on the CUDA box) | the optional `comfy-reference` lane only: `request.comfy = {url, python, node_dir, vae, refmods_dir}` and `campaign_run_dir` |
