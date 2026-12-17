# SceneWorks MCP server (epic 10231)

SceneWorks embeds a [Model Context Protocol](https://modelcontextprotocol.io)
server in the Rust API. Any MCP-capable client — Claude Code, Cursor, a custom
agent — can drive generation directly: list projects and the model/LoRA
catalog, generate images (returned inline), and submit/poll video jobs with
ticketed download links. This is the operator's guide to turning it on, wiring
a client to it (same machine or across the LAN), and the security posture of
exposing it beyond loopback.

## What is served where

The MCP endpoint is `/mcp` (MCP **streamable-HTTP** transport, via the
official `rmcp` SDK — primarily `POST`, but the transport also uses `GET` for
the SSE stream and `DELETE` for session teardown, which is why the auth gate
below covers every method). It is mounted inside the same axum app as `/api/v1/*`
(`apps/rust-api`). There is no separate process, port, or feature flag: if the
SceneWorks API is running, `/mcp` is running. It is served by:

- the **desktop app** (the `sceneworks-rust-api` sidecar),
- **Docker Compose** (`npm run dev` — API published on host port 8010 by default),
- a **direct binary run** (`cargo run -p sceneworks-rust-api`, default port 8000).

Every MCP request passes through the same `access_control` middleware as the
API routes — `/mcp` is gated for **every** HTTP method, exactly like a
`/api/v1` route (`apps/rust-api/src/auth.rs::requires_token`). The MCP layer
adds no authentication of its own, and its tools are a thin HTTP client over
the existing `/api/v1/*` surface (no side-door into the engine or DB).

### Tools

| Tool | Kind | What it does |
| --- | --- | --- |
| `list_projects` | read | Project ids/names — `projectId` for every other call |
| `list_models` | read | Generation model catalog: id, family, type (image/video), capabilities, `installState`, defaults, the resolution/duration/fps menus, `minSteps`, the reference-media caps, `promptGuide`, any licence-required `attribution`, and a trained model's `trainedCheckpoint` `{task, engineModel, baseModel}` |
| `list_loras` | read | LoRA adapter catalog (filter by `modelFamily` / `projectId`); an Iris adapter carries its `irisTask` / `baseModel` / `networkType` |
| `list_ref_mods` | read | Saved MiniMax-H3 RefMods (SW-6056): `id` (for `submit_video_job` and `generate_image` `refModIds`), `name`, `description`, `conceptType`, `tags`, `kind`, `mode`, `tokenCount`, `latentShape` (the extractor's actual record), `installState`, `baseModel` (always the constant `minimax_h3_ref` — informational only: the video entries `minimax_h3` and `minimax_h3_ref` and the image model `minimax_h3_image` accept every RefMod), `scope` (`global` / `project`), `projectId` (the owning project of a `project` RefMod; pass it to the item tools) and `artifactSha256` (the digest of the saved file, which an accepted video request pins). Lists the global library, plus `projectId`'s library when given (SW-6058). A catalog of its own — RefMods never appear in `list_loras` |
| `preview_ref_mod` | read | SW-6057: plans a RefMod without encoding anything — resolves the ordered `inputs`, lists excluded/unreadable sources and skipped folder entries with reasons, each source's frame and crop decisions, the latent shape and `estimatedTokens`. Same arguments as `create_ref_mod`; `name` optional |
| `create_ref_mod` | non-blocking | Queues a `ref_mod_create` job that encodes an ordered mix of sources into a RefMod with the H3 video VAE (SW-6056/6057). `inputs`: `{kind:"asset",assetId}` (still, video or GIF), `{kind:"dataset",datasetId,itemIds?}` (a training dataset in item order: every item, or only `itemIds`) or `{kind:"folder",path}` (a project folder under `assets/` or `training/datasets/`, expanded like upstream's folder loader); optional `mask` (`broadcast` / `perSource` images, or `datasetSubjectMasks`: each dataset item's subject mask from the dataset editor, sources without one extracted unmasked and listed in the preview's `maskWarnings`) and `load` caps (`maxItems`, `maxFrames`, `maxEdge`, `gifFrames`). `recipe` takes every engine extraction field (mode `encode`/`training`, pool grid, refinement, canvas, crop, frame snap, repetition, token budget, dedup, background retention); omitted fields take the identity preset (encode, `shortEdge` 1024, `maxTokens` 8192, `conceptType` `identity`); `name` is required; `scope: "project"` saves it to the project's library instead of the global one (SW-6058). Validated with the same rules as the API before the call. Returns the job id, the new `refModId`, `estimatedTokens` and the excluded sources |
| `preview_ref_mod_batch` | read | SW-6061: plans a batch of RefMods, one per training dataset, without encoding anything — each item's plan (the `preview_ref_mod` result for that dataset) or why it is refused. Same arguments as `create_ref_mod_batch` |
| `create_ref_mod_batch` | non-blocking | SW-6061: queues one `ref_mod_batch_create` job that makes one RefMod per training dataset: `items` (1–64 `{datasetId, itemIds?, name?}`, each dataset once; a RefMod is named after its dataset unless named), and the `mask` (`datasetSubjectMasks` or `broadcast`; `perSource` is refused), `load`, `recipe` (its `name` is ignored) and `scope` every item shares. Every dataset must plan or nothing is queued; the same shape rules as the API are checked before the call. Returns the job id and each item's `refModId`; follow the items with `get_job_items`. Each finished item is registered in the catalog as it completes; a failed item does not stop the others, a cancel keeps the finished RefMods, and a retry re-creates only unfinished items or items whose dataset or recipe changed |
| `get_job_items` | read | SW-6061: one page of a job's per-item results (`jobId`, `offset`, `limit` ≤ 500 → `{items, total, nextOffset}`): each RefMod batch item's `refModId`, `datasetId`, `name`, `status` (an unfinished item of a batch that is over reads `canceled` / `interrupted`), `progress`, `error`, and once succeeded its `artifactSha256` and geometry; each image of a dataset prompt batch |
| `ref_mod_options` | read | SW-6057: RefMod creation options from the engine — concept categories with upstream's verbatim descriptions, the built-in presets (identity / pooled / refined), defaults and every recipe and load bound; SW-7370: `encoder`, the model that supplies the VAE encoder creation loads, whether it is installed and whether its license must still be accepted |
| `list_ref_mod_presets` / `get_ref_mod_preset` | read | SW-6057: built-in (read-only) and saved creation presets, each with its full recipe and load caps |
| `import_ref_mods` | write | SW-6058: imports portable RefMods (upstream ComfyUI-MiniMaxH3Mod / community `.safetensors`) through `POST /api/v1/ref-mods/import`. `sources`: `{path}` (a file, or a folder whose top-level `.safetensors` are imported, inside `<data>/refmods` or a configured external model root; a legacy `<stem>.json` sidecar beside a file is read), `{fileName, contentBase64, sidecarBase64?}`, `{repo, revision?, files}` (explicit `.safetensors` files of a Hugging Face repo — whole-repo downloads are refused; `<stem>.json` sidecars are fetched automatically) or `{sourceUrl}` (a public URL), each with an optional `name`. Repo and URL sources are downloaded by one `ref_mod_import` job (the shared LoRA/model downloader: private hosts refused, size checked against the 32 MiB RefMod bound, resumable) that publishes each file and registers it on completion; the result carries that `job`. `scope` (`global` default / `project` + `projectId`) picks the library; `licenseAcknowledged` is the LoRA-import licence predicate for gated sources. Every file is validated by the inference reader before anything is written; a RefLoRA bundle, an unrelated safetensors, a wrong tensor/dtype/shape, non-finite values, metadata that disagrees with the latent, or an oversized file is refused with a typed `code`. Accepted files are copied (never moved) under fresh ids; a name already in the catalog becomes `name (2)`. Returns `{imported, rejected: [{fileName, code, error}], job?}` |
| `inspect_ref_mod` | read | SW-6058: the catalog entry with `installState` (`installed`, `missing` — file removed or moved, `stale` — file changed since it was saved, with the remedy) and, for an installed file, every metadata field: concept (+ upstream description), description, tags, `mode` and the legacy `modeAlias` (`full`/`pooled`) as written, kind, `latentShape` `[1,24,T,H,W]`, dtype, tokens, the upstream `promptHint`, provenance, recipe and import records |
| `export_ref_mod` | read | SW-6058: the RefMod as a file upstream's loader accepts (`<name>.safetensors`: one `latent` in its stored dtype — F16 for everything upstream and SceneWorks write — and `refmod_meta` format 2 in the header, named after the catalog name), returned as an embedded resource; `stripProvenance` drops the namespaced `sceneworks` key; `format: "sidecar"` returns the legacy `<name>.json`. Missing or stale RefMods are refused |
| `rename_ref_mod` / `delete_ref_mod` | write | SW-6058: rename (unique in its library, ≤ 120 characters; exports carry the new name) or delete (entry and stored copy; an import's source file is never touched) |
| `relink_ref_mod` | write | SW-6058: re-attaches a missing or stale RefMod to its file — the exact saved file or any file carrying the same latent (e.g. the original community file); a different latent is refused. The item tools (`inspect`/`export`/`rename`/`delete`/`relink`) take `projectId` for a project RefMod |
| `create_ref_mod_preset` | write | SW-6062: saves a RefMod creation preset (`POST /api/v1/ref-mod-presets`): `name`, optional `recipe` (omitted fields take the identity preset) and `load` caps. Returns the preset with its `refmodpreset_…` id |
| `update_ref_mod_preset` | write | SW-6062: updates a saved preset (`PATCH /api/v1/ref-mod-presets/:id`): `presetId`, and any of `name`, `recipe`, `load` (a name alone renames it). Built-in presets are refused |
| `delete_ref_mod_preset` | write | SW-6062: deletes a saved preset (`DELETE /api/v1/ref-mod-presets/:id`): `presetId`. Built-in presets are refused |
| `compose_ref_mods` | read | SW-6062: resolves a draft video or (SW-7368) `minimax_h3_image` request's RefMod composition without queueing anything (`POST /api/v1/video/ref-mods/compose`): `refModIds` (`[{id, strength?, options?, artifactSha256?}]`), optional `projectId`, `model`, `mode` (`submit_video_job`'s `generate` / `reference` / `extend`, sent to the API as `text_to_video` / `reference_to_video` / `extend_clip`, or an API mode name as is), `refModComposition`, `width`, `height`, `duration`, `fps`, `referenceAssetIds`, `sourceClipAssetIds`, `referenceImageShortEdge`, `referenceImageResizeMode`; for an image also `sourceAssetId`, `maskAssetId` and `scheduler`. Returns the packed `blocks`, the expanded `refModTokens` and `totalTokens` (copies included; native references counted once their size is known), frame- and step-curve samples and the upstream `promptHint`; for an image also `imageSlots` (see [RefMods](#refmods)). It refuses what `submit_video_job` refuses — the model's RefMod cap, missing or changed files, a stale `artifactSha256`, the MiniMax-H3 composition rule, an invalid composition, and more than 429,408 expanded RefMod tokens |
| `import_ref_mod_curve` | read | SW-6062: parses an upstream graph preset (`POST /api/v1/video/ref-mods/curves/import`): either `data` (a base64 PNG whose `graph` text chunk holds the curve, or a legacy JSON preset) or `legacyName` (`flat`, `fade_in`, `fade_out`, `bump`, `dip`). Returns `{curve, source, presetJson}` — the envelope to use as a `frameCurve` or `stepCurve` |
| `export_ref_mod_curve` | read | SW-6062: writes an envelope as an upstream graph preset (`POST /api/v1/video/ref-mods/curves/export`): `curve` (`{direction, shape, value}`), `format` `json` or `png`, optional `name`. Returns the file as an embedded resource plus `{fileName, mimeType, bytes}` |
| `generate_image` | **blocking** | Submits an image job, relays progress notifications, returns the images inline as base64 (default `count` 1). `minimax_h3_image` also takes `refModIds` and `refModComposition` (SW-7367, see [RefMods](#refmods)) |
| `submit_video_job` | non-blocking | Submits a video job (`generate` / `reference` / `extend` / `bridge` / `person_replace` / `animate_character` — every mode the API admits, sc-19576; the retired `video_to_video` / `reference_video_to_video` / `multi_video_to_video` / `ads2v` modes are refused before enqueue, SW-7541) and returns the job id immediately |
| `estimate_depth` | non-blocking | Submits an Iris-3B depth job for an image asset (`resolutionMode` `capped` (default, `maxSide` 1024) or `native`, sc-25682; `irisModel` = an installed trained depth model) and returns the job id; the result is a depth asset — raw float32 `.npy` plus a PNG preview |
| `restore_image` | non-blocking | Submits an Iris-3B restoration (`image_upscale` on the `iris` engine) for an image asset — `scale` (default 4, any positive factor), `inputSizing` `budgeted` (default) / `original`, `colorFix`, `irisModel` = an installed trained restoration model — and returns the job id; the result is a new linked asset recording the actual processing and output size |
| `get_job_status` | read | Status/stage/progress/eta for any job id (video and image) |
| `get_job_result` | read | For a completed job: ticketed download links (media bytes are never inlined); an asset with a separate preview (depth `.npy`, vector SVG) also links its preview PNG |

`generate_image` blocks until the job is terminal (poll interval 1 s, overall
deadline 30 min — generous because a cold first run legitimately spends minutes
downloading/loading the model). Video runs for minutes, so it is submit → poll
`get_job_status` → `get_job_result`.

### RefMods

The user guide for RefMods — creation settings, extraction tradeoffs, import and
export, the Video Studio composition controls, batching and recovery, and token
capacity — is [docs/refmods.md](refmods.md). This section covers what the MCP tools
send and return.

**The library.** `list_ref_mods` lists the global library, plus `projectId`'s library
when given. Each entry carries `scope` (`global` / `project`), `projectId` for a
project RefMod, and `artifactSha256`, the digest of the saved file. The item tools
(`inspect_ref_mod`, `export_ref_mod`, `rename_ref_mod`, `delete_ref_mod`,
`relink_ref_mod`) take that `projectId` for a project RefMod. `baseModel` is the
constant `minimax_h3_ref` and informational only: `minimax_h3`, `minimax_h3_ref` and
`minimax_h3_image` accept every RefMod.

**`refModIds` on `submit_video_job` and `generate_image`.** Each entry is `{id, strength, options?,
artifactSha256?, name?, latentSha256?}`:

| Field | Meaning |
| --- | --- |
| `id` | A RefMod id from `list_ref_mods`; each id once |
| `strength` | 0–1 (default 1). Blends the RefMod toward a blurred copy of itself; 0 drops it (no tokens) |
| `options.copies` | 1–10 (default 1); each copy adds the RefMod's full token count |
| `options.axis` | `{axis, side}`: membership of an axis declared in `refModComposition.axes`, on side `"a"` (used for negative values) or `"b"` (positive) |
| `options.frameCurve` | A video RefMod's per-frame weighting: `{type: "envelope", direction, shape, value}`, `{type: "controlPoints", points: [[x, y], …]}` or `{type: "perFrame", values: [one per latent frame]}`. An image RefMod ignores it; a `perFrame` length that is not the RefMod's latent frame count is refused |
| `artifactSha256` | Set by the API on an accepted request. A replayed request that carries one must match the current file, or it is refused ("changed since this request was saved"); drop the field to use the current file |
| `name` | The RefMod's name, set by the API on an accepted request. A label only: a refusal uses it to name a RefMod that is no longer in the catalog |
| `latentSha256` | The digest of the RefMod's latent, set by the API on an accepted request; a value you send is replaced. A shared workflow finds the RefMod by it on another install |

Unknown fields are refused. A model takes up to its `limits.maxRefMods` (`maxRefMods`
in `list_models`: 8 on both MiniMax-H3 video entries, 16 on `minimax_h3_image`).

**`generate_image` on `minimax_h3_image`.** RefMods work in `generate` mode without a
reference image, or beside `referenceAssetIds` and `loras`. Each contributing RefMod
takes one reference slot per latent frame (`latent.t` in `list_ref_mods`), for each copy, after the
native references; a RefMod that contributes nothing (strength 0, its axis's inactive side, dropped
by scramble, a frame curve that is zero everywhere) takes none. References and RefMods together
may use `maxReferenceAssets` (16) slots, and a larger request is refused with the name
of the RefMod that does not fit. The output size comes from `width` and `height`. Every
other image model refuses `refModIds` and `refModComposition`.

Composition works as on video: `options` on each RefMod and every `refModComposition` field below. A
`stepCurve` gives one mix per denoising step to every slot, native reference images included, and
works with reference images and no RefMod. In our real-weight runs with a character RefMod, fading it
1 to 0 (`concept_at_end`, `linear`) kept the likeness; 0 to 1 (`concept_at_start`) lost most of it. A
`frameCurve` weights a RefMod's slots in frame order; a RefMod with one latent frame ignores it unless
it is zero everywhere, which removes the RefMod.

`compose_ref_mods` with `model: "minimax_h3_image"` adds `imageSlots`: `{total, cap, native,
perRefMod, stepMixes}`, where `perRefMod` follows `refModIds` and `stepMixes` is the mix at each
denoising step of the draft's `scheduler` (1 the saved reference, 0 its blur), or null without an
effective curve. It refuses a draft with the words `generate_image` refuses it with.

**`refModComposition` on `submit_video_job` and `generate_image`.** The request-level composition, passed to
the API unchanged and resolved by the engine:

| Field | Meaning |
| --- | --- |
| `retention` | 0–1, multiplied into every RefMod's strength (0 removes them all), or a preset name: `fully_preserved` 1, `partially_preserved` 0.7, `attribute_transfer` 0.4, `weak_reference` 0.15 |
| `axes` | Up to 16 `[{id, value}]`, value −1 to 1. A RefMod on an axis is used only on the side the value points to, its strength scaled by the size of the value; 0 (below 1e-6) uses neither side |
| `scrambleSeed` | 0–2147483647: shuffles the expanded entries (copies included, after zero-strength and inactive-axis rows are dropped) and keeps a seeded subset of at least ⌊n/2⌋ (and at least one) up to all n of them, bit-exact with upstream. `-1` or omitted is off |
| `stepCurve` | `{direction, shape, value}`: re-mixes every condition row — native references, keyframes and RefMods — per denoising step |

Curve directions are `constant`, `concept_at_start`, `concept_at_middle`,
`concept_at_end` and `concept_at_ends`; shapes are `linear`, `ease`, `sigmoid`,
`tanh`, `quadratic`, `cubic`, `exponential`, `stair`, `elastic`, `bump` and `dip`;
`value` is 0–1. Only the MiniMax-H3 entries accept a composition. An invalid
composition (copies out of range, an axis that is not declared,
a curve that does not fit) is refused before anything is queued, with the entry
named.

**Expanded tokens.** Admission prices the RefMod blocks after axes, copies, scramble
and zero strengths, with copies counted in full, together with the keyframes, guide
clip and native references. The expanded RefMod tokens (copies included) are capped
at 429,408, the condition rows of three full native reference clips: `compose_ref_mods`
and `submit_video_job` both refuse a larger draft with "These RefMods expand to {total}
tokens (copies included); the limit is 429408 tokens for one MiniMax-H3 request". The
Video Studio shows the same totals from `POST /api/v1/video/ref-mods/compose`.

**Audio pairing.** On `minimax_h3_ref` an audio reference needs a visual partner: an
image, a clip, or a contributing RefMod (strength above 0 after its axis side and
retention). Audio alone, or audio beside only zero-strength RefMods, is refused;
`minimax_h3` refuses every native reference.

**Presets, composition previews and curve presets.** `create_ref_mod_preset`,
`update_ref_mod_preset` and `delete_ref_mod_preset` manage saved creation presets;
`compose_ref_mods` resolves a draft's composition exactly as `submit_video_job` or `generate_image` would,
without queueing; `import_ref_mod_curve` and `export_ref_mod_curve` read and write
upstream graph presets. They are listed in the [Tools](#tools) table.

## Environment variables

All knobs are on the API process (`Settings::from_env` in
`apps/rust-api/src/server.rs`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCENEWORKS_API_HOST` | `127.0.0.1` | Bind address. Loopback by default — set `0.0.0.0` to serve the LAN. |
| `SCENEWORKS_API_PORT` | `8000` | Bind port (Docker Compose publishes `8010` by default). |
| `SCENEWORKS_ACCESS_TOKEN` | *(empty)* | The access token. Empty = auth off (loopback-only use). Required in practice for any non-loopback bind (see the open-bind guard). |
| `SCENEWORKS_API_URL` | derived from bind host/port | Base URL the MCP server uses to call back into its own API, and the **fallback** base for `get_job_result`'s ticket URLs (which now default to the incoming request's `Host` — see below). Defaults to the bound interface (`sc-10260`); override for reverse-proxy/container setups. |
| `SCENEWORKS_TRUST_LOOPBACK` | off | `1`/`true` = requests from `127.0.0.1`/`::1` bypass the token. The desktop sets it; never set it behind a reverse proxy or on a shared multi-user machine. |
| `SCENEWORKS_ALLOW_OPEN_BIND` | off | `1`/`true`/`yes` = allow a non-loopback bind with **no** token (the API refuses to start otherwise). Only for fully trusted networks. |
| `SCENEWORKS_MCP_ALLOWED_HOSTS` | *(empty)* | Additional allowed API/MCP HTTP authorities — comma-separated `host` or `host:port` entries. Loopback, the concrete bind host and the configured self-call URL authority remain allowed; wildcard listeners also enumerate interface IPs. Declare other LAN/reverse-proxy hostnames here. Empty never disables validation. See the DNS-rebinding note below. |
| `SCENEWORKS_MCP_JOB_POLL_INTERVAL` | `1` | Seconds between status polls for the blocking `generate_image` tool. A zero value falls back to the default. |
| `SCENEWORKS_MCP_JOB_TIMEOUT` | `1800` | Seconds the blocking `generate_image` tool waits for a job before returning a timeout error (the job itself keeps running / is not canceled). Clamped to ≥ the poll interval. |

### `SCENEWORKS_API_URL` on the LAN

`SCENEWORKS_API_URL` (`Settings.mcp_api_url`) is the base for the MCP tools'
outbound self-calls into `/api/v1/*`. When unset it is derived from the bind
host/port: a wildcard/loopback bind self-dials `127.0.0.1`, and a specific
interface bind (e.g. `SCENEWORKS_API_HOST=192.168.4.97`) self-dials that
interface (sc-10260). Override it only for reverse-proxy / container setups
where the process cannot reach its own `/api/v1` at the bound address:

```text
SCENEWORKS_API_URL=http://192.168.4.97:8000
```

**Ticket download URLs** (`get_job_result`) no longer depend on this variable:
because `/mcp` and `/api/v1` are the same app, the absolute URL host is derived
per-request from the `Host` (or `X-Forwarded-Host`/`-Proto`) the client used to
reach `/mcp`, so it is reachable by that client regardless of `SCENEWORKS_API_URL`
(sc-10290). `SCENEWORKS_API_URL` (or the loopback default) is only the fallback
when the request carries no usable Host. Each asset also carries a `relativeUrl`,
and the result `note` says to re-base it onto whatever host reaches `/mcp`, so an
edge case is still recoverable client-side.

## Security posture for LAN exposure

Short version: **token-authenticated plain HTTP on a trusted LAN.** There is
no TLS and no user model — one token, full access. Do not expose this to
untrusted networks or the internet; if you must go wider than a LAN, front it
with a TLS reverse proxy that does its own auth (and leave
`SCENEWORKS_TRUST_LOOPBACK` off, since every proxied request would look like
loopback).

What the API enforces, and where it lives in code:

- **Token gate** (`apps/rust-api/src/auth.rs`): with `SCENEWORKS_ACCESS_TOKEN`
  set, every `/mcp` request (any method) and every gated `/api/v1` route must
  present the token as `X-SceneWorks-Token: <token>` **or**
  `Authorization: Bearer <token>`. Comparison is constant-time. Missing/wrong
  token → `401 {"detail":"SceneWorks access token required","authRequired":true}`.
- **Brute-force throttle** (sc-8870): per-peer-IP rolling window — more than
  10 failed token attempts within 60 s → `429 Too Many Requests` for that IP
  until the window rolls off (~60 s after the last failure). A valid token
  clears the peer's budget; loopback-trusted peers never accrue failures.
  Failures are logged (`auth_rejected` / `auth_throttled` events), never the
  token itself.
- **Open-bind guard** (sc-4201/sc-5720): binding to a non-loopback address
  with an empty token makes the process **refuse to start**:
  `Refusing to bind to <addr> with no SCENEWORKS_ACCESS_TOKEN set …`. Override
  only with `SCENEWORKS_ALLOW_OPEN_BIND=1`, which starts anyway and logs a
  loud `open_bind_without_token` warning. Never combine the override with a
  LAN bind outside a fully trusted network — every endpoint (project files,
  credential writes, job creation, uploads, MCP) becomes anonymous.
- **Loopback trust** (epic 4484): with `SCENEWORKS_TRUST_LOOPBACK=1`,
  connections whose *peer address* is loopback bypass the token; all other
  source IPs stay gated. This is how the desktop keeps its embedded UI and
  local workers password-free while the LAN needs the pairing token. Caveats:
  trust is per-connection, not per-OS-user (any local process/user on the
  machine inherits it — see "Loopback trust and the multi-user-machine
  caveat" in the root README), and behind a reverse proxy every request looks
  like loopback, so leave it unset there.
- **Media tickets** (sc-8810 flavor): `get_job_result` mints one short-lived
  ticket (`POST /api/v1/files/ticket`, itself auth-gated) and embeds it as
  `?ticket=` in each download URL, so the links work from any machine without
  an auth header — but only for `GET` on the read-only media routes, and only
  for the ticket TTL (**300 s**, sliding). A leaked URL dies at most one TTL
  after the last refresh; call `get_job_result` again for fresh links.
- **DNS-rebinding defense** (F-001/F-002; original F-040, sc-11236):
  the API browser boundary validates `Host` and `Origin` before CORS preflight,
  token authentication, loopback trust or media-ticket bypass. The MCP transport
  also enforces its own explicit Host/Origin allow-list. Foreign browser pages
  cannot rebind onto a trusted loopback connection and submit work or read files.
  The shared Host list is derived from `SCENEWORKS_API_HOST` /
  `SCENEWORKS_API_PORT`, the configured self-call `SCENEWORKS_API_URL` authority
  and `SCENEWORKS_MCP_ALLOWED_HOSTS`, yielding three postures:
  - **Loopback bind** (default desktop — `127.0.0.1` / `::1` / `localhost`):
    **enforced**. Allow-list = `localhost`, `127.0.0.1`, `::1` (bare entries, so
    they match *any* port — the desktop's OS-assigned dynamic port is covered)
    plus any extras. A rebinding page sending `Host: attacker.example` is
    `403`'d; the local UI and workers pass.
  - **Concrete-interface bind** (e.g. `SCENEWORKS_API_HOST=192.168.4.97`):
    **enforced**. Allow-list = the loopback set + that host, both bare and as
    `host:port`, plus any extras. LAN clients dialing that address pass; every
    other `Host` is `403`'d.
  - **Wildcard LAN bind** (`0.0.0.0` / `::`, the desktop's remote-access mode):
    **enforced**. Allow-list = loopback + concrete interface IPs enumerated at API
    startup + the configured `SCENEWORKS_API_URL` authority +
    `SCENEWORKS_MCP_ALLOWED_HOSTS`. Add other LAN/proxy hostnames
    to that comma-separated override. Interface discovery failure retains the
    explicit list and loopback; it never disables validation. Restart after an
    interface address change, or declare the stable hostname explicitly.

  API and MCP reject foreign browser `Origin` headers before authentication or
  loopback trust. Same-authority HTTP(S) origins and configured
  `SCENEWORKS_CORS_ORIGINS` are accepted. Non-browser clients may omit Origin.
  Neither wildcard binding nor a valid token bypasses these checks.

  Practical consequence: behind a **reverse proxy** that forwards the public
  hostname as `Host` (e.g. `proxy_set_header Host $host`) to a loopback- or
  concrete-bound API, add that hostname to `SCENEWORKS_MCP_ALLOWED_HOSTS`
  (or configure it as the self-call `SCENEWORKS_API_URL` authority). Otherwise
  the browser boundary rejects the proxied API and MCP requests with `403`.
  The token gate above remains the primary access control for `/mcp`; the Host
  check is the DNS-rebinding layer on top of it.

## Server setup

### Same machine only (no token)

Nothing to do — run the desktop app or `cargo run -p sceneworks-rust-api` and
point your client at `http://127.0.0.1:8000/mcp` (desktop) /
`http://127.0.0.1:8010/mcp` (Docker). With no token configured and a loopback
bind, requests from this machine are accepted as-is. If you *have* set a token
and want local clients to skip it, set `SCENEWORKS_TRUST_LOOPBACK=1`.

### LAN-reachable with a token

Direct binary / server (PowerShell shown; same variables everywhere):

```powershell
$env:SCENEWORKS_API_HOST   = "0.0.0.0"
$env:SCENEWORKS_API_PORT   = "8000"
$env:SCENEWORKS_ACCESS_TOKEN = "choose-a-private-token"
$env:SCENEWORKS_API_URL    = "http://192.168.4.97:8000"   # this machine's LAN address
cargo run --release -p sceneworks-rust-api
```

- **Host firewall**: binding `0.0.0.0` makes the API *listen* on the LAN, but
  Windows Defender Firewall (and Linux equivalents) typically still blocks
  inbound connections from **other** hosts to a fresh `cargo run` binary on a
  new port — and you won't notice from the server itself, because same-box
  traffic to the machine's own LAN IP never traverses the inbound firewall.
  Answer "Allow access" on the first-run firewall prompt, or open the port
  explicitly, e.g. (admin PowerShell):

  ```powershell
  New-NetFirewallRule -DisplayName "SceneWorks API" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
  ```

  If a remote client times out while a local `curl` to the LAN IP works, the
  firewall is the first suspect.
- Generation needs at least one worker running against the same API
  (`SCENEWORKS_WORKER_ONLY=1` + `SCENEWORKS_API_URL` +
  `SCENEWORKS_ACCESS_TOKEN`, or just use the desktop app / Docker Compose,
  which manage workers for you).
- Docker Compose: set `SCENEWORKS_API_PUBLISH_HOST=0.0.0.0` and
  `SCENEWORKS_ACCESS_TOKEN` in `.env` (see `.env.example`), and point clients
  at port `8010`. **Caveat**: `docker-compose.yml` does not pass
  `SCENEWORKS_API_URL` into the `api` service's environment (it is only set
  for the worker services, as `http://api:<port>`), so putting it in `.env`
  has no effect on the API container — the MCP self-calls still work (loopback
  inside the container), but `get_job_result`'s absolute download URLs stay
  `http://127.0.0.1:8010/...`. Until that's plumbed, either lean on the
  `relativeUrl` re-base fallback described above, or add the variable via a
  `docker-compose.override.yml` (picked up automatically by compose):

  ```yaml
  services:
    api:
      environment:
        SCENEWORKS_API_URL: http://192.168.4.97:8010
  ```
- The desktop app's LAN remote-access mode already binds `0.0.0.0`, uses the
  pairing password as the token, and sets `SCENEWORKS_TRUST_LOOPBACK` for its
  own local processes.

## Client configuration

The examples use the LAN setup above (`http://192.168.4.97:8000/mcp`, token
`choose-a-private-token`). For a same-machine client, substitute
`http://127.0.0.1:8000/mcp` and drop the header if no token is configured (or
if `SCENEWORKS_TRUST_LOOPBACK=1`).

### Claude Code (CLI)

```bash
claude mcp add --transport http sceneworks http://192.168.4.97:8000/mcp --header "X-SceneWorks-Token: choose-a-private-token"
```

Keep `--header` **after** the name and URL — it is a variadic flag, and placed
before them it swallows the positional arguments (`error: missing required
argument 'name'`). Add `--scope user` to register it for all your projects
(default is project-local). `Authorization: Bearer choose-a-private-token`
works as the header too. Verify with `claude mcp get sceneworks` /
`claude mcp list`, which health-check the connection.

Or as a checked-in `.mcp.json` (project scope — use env expansion so the token
stays out of git):

```json
{
  "mcpServers": {
    "sceneworks": {
      "type": "http",
      "url": "http://192.168.4.97:8000/mcp",
      "headers": {
        "X-SceneWorks-Token": "${SCENEWORKS_ACCESS_TOKEN}"
      }
    }
  }
}
```

Token-free loopback variant (server started with
`SCENEWORKS_TRUST_LOOPBACK=1`, client on the same machine — no `--header`):

```bash
claude mcp add --transport http sceneworks http://127.0.0.1:8000/mcp
```

### Cursor

`.cursor/mcp.json` in the project (or `~/.cursor/mcp.json` globally):

```json
{
  "mcpServers": {
    "sceneworks": {
      "url": "http://192.168.4.97:8000/mcp",
      "headers": {
        "X-SceneWorks-Token": "${env:SCENEWORKS_ACCESS_TOKEN}"
      }
    }
  }
}
```

(No `type` field — Cursor infers the HTTP transport from `url`. Cursor's env
expansion syntax is `${env:VAR}`, unlike Claude Code's `${VAR}`.)

### Smoke-testing without an MCP client

The transport is plain JSON-RPC over HTTP, so `curl` works for a quick check
(the server replies as an SSE stream; session id comes back in the
`Mcp-Session-Id` response header of `initialize`):

```bash
curl -si http://192.168.4.97:8000/mcp \
  -H "X-SceneWorks-Token: choose-a-private-token" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"curl","version":"0"}}}'
```

Expected failure modes: no/wrong token → `401` with
`{"detail":"SceneWorks access token required","authRequired":true}`; more than
10 bad tokens in a minute from one IP → `429`.

## Typical flow

1. `list_projects` → pick a `projectId` (or create a project in the UI first).
2. `list_models` → pick an image model with `"installState": "installed"`
   (anything not installed downloads on first use, which can be tens of GB).
3. `generate_image` with `projectId`, `prompt`, `model`, and optionally
   `width`/`height`/`count`/`seed`/`loras` — images come back inline; the JSON
   summary block carries the created asset ids.
4. `submit_video_job` with `projectId`, `prompt`, and optionally a video
   `model` (type `"video"` in `list_models`), `duration`/`fps`/`width`/
   `height`/`quality`/`steps` — returns `jobId`. Use `mode: "reference"` with
   `referenceAssetIds` and/or `sourceClipAssetIds` to render from reference
   media, optionally adding `referenceAudioAssetIds`. Audio references are a
   companion: they condition the soundtrack and never reach the visual
   conditioner, so an audio-only reference set is refused (sc-19574).

   Saved RefMods (SW-6056) ride as `refModIds: [{id, strength}]` — ids from
   `list_ref_mods`, `strength` 0–1 (default 1; 0 removes that RefMod's
   contribution) — with optional per-RefMod `options` and a request-level
   `refModComposition` (see [RefMods](#refmods)). Both MiniMax-H3 entries declare `limits.maxRefMods` (8) and
   keep their own checkpoint (SW-6060): `minimax_h3` (base) takes RefMods on
   `generate` (text, image-to-video, first/last frame) and `extend`;
   `minimax_h3_ref` (reference) takes them on `reference` — alone, beside
   native references, beside `sourceAssetId`/`lastFrameAssetId` keyframes, or
   with no reference at all (a text render on the reference checkpoint, which
   is what a zero-strength comparison needs) — and on `extend`. Native
   image/video/audio references stay on `minimax_h3_ref`, where an audio
   reference needs an image, a clip or a contributing RefMod (strength above 0)
   beside it. Imported FL2VA, Ref2VA and hybrid fine-tunes also take up to 8 RefMods
   in their declared modes. Use the imported model's catalog ID. An imported Ref2VA
   request needs a contributing visual reference, which can be a RefMod.
   An unknown RefMod id or a file that
   fails artifact validation is refused before anything is queued. A RefMod
   whose file was removed or moved (`installState: "missing"`) or changed since
   it was saved (`"stale"`) is refused the same way; an accepted selection
   carries the verified `artifactSha256` the API pins (SW-6058), and the worker
   renders exactly that file until `relink_ref_mod` re-attaches a changed one.

   `extend` on a MiniMax-H3 entry continues `sourceClipAssetId`: its last
   `motionAnchorFrames` frames (1, or 5, 22, 39, … — default 22) and their
   soundtrack guide the new clip from frame 0, and with `trimOverlap` (default
   true) that overlap is dropped from the output, video and audio together, so
   the result follows the source without a repeat. `lastFrameAssetId` may pin
   an end frame; `sourceAssetId` is refused.
   Build one with `create_ref_mod` (poll `get_job_status`; the RefMod appears in
   `list_ref_mods` once the job completes), or bring a community/upstream file in
   with `import_ref_mods` and take one out with `export_ref_mod`.

   Every mode the API admits is reachable (sc-19576): besides `generate` /
   `reference` / `extend` / `bridge` / `person_replace`, the tool takes
   `animate_character`. Each model serves only some of them — check
   `capabilities` in `list_models` first. The `video_to_video`,
   `reference_video_to_video`, `multi_video_to_video` and `ads2v` modes served
   only the retired Bernini and Krea Realtime models (SW-7541); they, and any
   retired model id, are refused with the `retired_model` error before a job is
   queued.

   ⚠️ **The `durations` and `fps` menus from `list_models` are exhaustive, and an
   off-menu value is refused rather than rounded to the nearest one.** MiniMax-H3
   is the case that makes this bite: its twenty-two clip lengths are a `17n+5`
   frame lattice at 24 fps, covering 124–481 frames (5.17–20.04 seconds). Choose
   481 frames for at least 20 seconds. `minSteps` is
   the same shape — below it the request is refused, not raised.

   ⚡ **A `loras` entry whose `list_loras` row carries `role: "accelerator"` and a
   `sampling` block is a step-distill accelerator, and attaching it changes the
   SCHEDULE as well as the weights** (sc-18726): the render switches to that
   adapter's own `sampling.steps` and `sampling.schedulerShift`. This is the
   difference between a two-and-a-half-hour MiniMax-H3 render and a twelve-minute
   one, and there is no separate "turbo" parameter — the adapter *is* the switch.
   Omit `steps` to take the adapter's trained count; set it to override. Attach at
   most one accelerator per job: two asking for different schedules are refused.
5. Poll `get_job_status` until `"status": "completed"`, then `get_job_result`
   → download each asset URL within the ticket TTL (300 s; re-call for fresh
   links). If the absolute URL host is not reachable from your machine, apply
   `relativeUrl` to the base you use to reach the MCP server.

## Known limitations

- End-to-end validation from a physically separate second machine on the LAN
  (true NIC-to-NIC + Windows Defender Firewall traversal) is still outstanding
  (sc-10301); the validation record below was run against the host's own LAN IP,
  which exercises the auth/throttle/ticket paths but not separate-hardware
  reachability.

Earlier follow-ups filed during epic execution are now resolved: ticket URLs
derive from the request Host (sc-10290), MCP-call cancellation propagates to the
job (sc-10276), the blocking-wait poll interval/deadline are operator-configurable
(sc-10277), and the self-call base auto-derives from the bound interface (sc-10260).

## Validation record

Validated live on 2026-07-07 on Windows 11 (2× RTX PRO 6000 Blackwell,
candle/CUDA worker built `--features backend-candle` sm_120): API bound
`0.0.0.0:8000` with a test token, `SCENEWORKS_TRUST_LOOPBACK=1` and
`SCENEWORKS_API_URL=http://192.168.4.97:8000`; all "LAN" calls were made
against the machine's LAN address (`192.168.4.97` — a non-loopback peer, the
same auth path a second machine exercises). **Scope**: these same-box LAN-IP
calls exercise the non-loopback auth/throttle/ticket paths, but not true
NIC-to-NIC reachability from separate hardware — notably the Windows Defender
Firewall inbound rules above, which same-box own-IP traffic never traverses.
A run from a physically second machine on the LAN is tracked as follow-up
story sc-10301 (filed, needs hands on a second box):

- Open-bind guard: `SCENEWORKS_API_HOST=0.0.0.0` with no token → the process
  refused to start with the documented `Refusing to bind …` error (exit 1).
- LAN `POST /mcp` and `GET /api/v1/projects` with no token → `401` +
  `authRequired`; with `X-SceneWorks-Token` → MCP `initialize` succeeds
  (session id issued); `Authorization: Bearer` accepted equivalently.
- Brute-force throttle: 12 bad-token requests from the LAN IP →
  `401 ×10` then `429`; a **valid** token while blocked also `429`; loopback
  stayed `200` throughout; the valid token was accepted again after the ~60 s
  window rolled off.
- Loopback `initialize` + tool calls with **no** token succeed under
  `SCENEWORKS_TRUST_LOOPBACK=1`.
- Claude Code CLI: `claude mcp add --transport http sceneworks-val
  http://192.168.4.97:8000/mcp --header "X-SceneWorks-Token: …"` →
  `claude mcp get` health-check reports `✓ Connected` (real MCP client
  initialize over the token-authenticated LAN path).
- `tools/list` returns all seven tools; `list_projects`, `list_models`
  (59 models with install state), `list_loras` return the compacted catalogs.
- `generate_image` (`z_image_turbo`, 1024×1024, count 1, seed 42) over the LAN
  → 10 progress notifications, one inline base64 `image/png` (valid PNG magic,
  1.4 MB) + asset-id summary; end-to-end on the candle GPU worker.
- `submit_video_job` (`wan_2_2_t2v_14b`, 832×480, 1 s @ 8 fps, draft) →
  `get_job_status` polls (`queued` → `running`/`generating` → `completed`,
  ~3 min) → `get_job_result` returned a `resource_link` whose absolute URL
  used the `SCENEWORKS_API_URL` LAN base; fetching it from the LAN address
  with **no auth header** returned the MP4 bytes (`ftyp` magic, 232 KB), and
  the same path without a `?ticket=` → `401`. `get_job_result` on a
  still-running job correctly returned `ready=false` instead of an error.
