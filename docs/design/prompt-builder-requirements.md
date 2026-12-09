# Prompt Builder: requirements (draft 0.2)

Status: requirements and plan approved. Feature SW-F401 in CodeGraph is the source of truth. Michael answered Q1–Q5 of draft 0.1 on 2026-12-09 and added Roulette and
Batch Roulette. This version moves into a CodeGraph feature, which becomes the
source of truth from then on.

## What it is

Prompt Builder is a full-window sub-application. A user picks illustrated prompt
phrases step by step (subject, pose, clothing, style, environment, camera and
light), edits the assembled text, and sends the finished prompt back to the studio
that opened it. Roulette picks the options at random, with any choice pinned so a
character or environment stays the same across rolls. Batch Roulette generates one
image or video per roll.

The reference that prompted this is PromptDexter's builder
(promptdexter.com/tools/prompt-builder). We copy its interaction pattern only. Every
phrase and every preview image in SceneWorks is our own: we write the phrases and we
render the images with SceneWorks models.

## What already exists in SceneWorks

| Existing piece | Where | How Prompt Builder uses it |
|---|---|---|
| 278 styles in 8 groups, each with prompt text | `apps/web/src/data/styles.json` | The Style step reads this catalog directly. No second style list. |
| 286 generated style thumbnails (128 px PNG) and their generator | `apps/web/public/style-thumbs/`, `apps/web/scripts/generate-style-thumbnails.mjs` | Style step reuses these images. The new image generator follows the same script pattern (resumable, fixed seed, local rust-api). |
| 81 camera, film, look and lighting entries with per-model wording | `config/manifests/builtin.appearance.json` | The Camera and light step reads these entries, including their model-specific variants and negatives. |
| Directive-style prompt composition (`Subject:`, `Style:`, `Camera:` …) | `apps/web/src/styleComposer.js` | Used for models that take structured prompts. |
| Tag-style models (5) and structured-prompt models (2) | `captionStyle` / `structuredPrompt` in `config/manifests/builtin.models.jsonc` | Decide which output format the builder produces. |
| Prompt length limits per model | `apps/web/src/imagePromptLimit.js` | Length meter in the builder. |
| Studio launch handoff (`setStudioLaunch`) and page-exit guard (`requestPageExit`) | `apps/web/src/hooks/useSendToStudio.js`, `App.jsx` | Launch, return, and discard confirmation. |
| Saved prompt batches and Image Studio's batch runner (render cap, active-job limit) | `apps/rust-api/src/prompt_batches.rs`, `apps/web/src/screens/imageStudio/useImageBatchRun.js` | Batch Roulette in Image Studio saves its rolled prompts as a prompt batch and runs it with this runner. |
| Preset Manager and preset storage | `apps/web/src/screens/PresetManagerScreen.jsx`, `apps/rust-api/src/manifest_entity.rs` | Saved builds. |

Video Studio and Character Studio have no batch mode today.

## Goals

1. A user who does not know prompt vocabulary can build a detailed, well-ordered
   prompt by choosing pictures instead of writing from scratch.
2. The builder opens from a studio or from the main navigation, takes the whole
   window, and returns the result to a studio with one action.
3. The builder produces the prompt format the target studio's selected model expects.
4. Roulette lets a user explore variations while pinned choices keep a character or
   environment consistent, and Batch Roulette turns that into many generations at once.
5. All catalog text and preview images are original SceneWorks content.

## Requirements

### Launch and layout

**E1 Launch from studios.** Every positive-prompt box in Image Studio, Video Studio
and Character Studio shows a Prompt Builder button, in both the Advanced and Simple
UI shells. The button opens the builder targeting that studio and its selected model.

**E2 Full-window layout.** The builder replaces the whole app window, including the
navigation sidebar and header. It is an in-app view, not OS full screen. It has a
visible Exit control in its header; Esc also exits.

**E3 Return to the studio.** The builder offers **Replace prompt** and **Append to
prompt**. Either one writes the built prompt (and any negative phrases, see E9) into
the target studio and closes the builder. Exit without either action leaves the studio
prompt unchanged.

**E4 Unsaved-work guard.** Exiting with selections or edits that were not returned or
saved asks for confirmation through the existing page-exit guard.

**E5 Standalone entry.** The main navigation has a Prompt Builder entry. Opened this
way, the builder asks for a target studio (Image, Video or Character) and that
studio's model, and its return actions open that studio with the prompt applied.

### Building a prompt

**E6 Steps.** The builder has six steps, shown as tabs in a fixed order, each freely
reachable:

| Step | Categories (initial list) | Source |
|---|---|---|
| Subject | age, build, skin, hair, facial hair, eyes, lips, ethnicity | new catalog |
| Pose | body pose, expression, orientation, gaze, hands, legs | new catalog |
| Clothing | outfits by type (casual, formal, traditional, uniform, partywear, sleepwear, swimwear), footwear, headwear, eyewear, jewelry, bags, gloves, scarves, belts, watches | new catalog |
| Style | the 8 existing style groups and their 278 styles | `styles.json` |
| Environment | indoor and outdoor settings, time of day, weather | new catalog |
| Camera and light | the existing camera, film, look and lighting entries, plus shot size and camera angle | `builtin.appearance.json` plus new entries |

**E7 Subject variants.** Subject, Pose and Clothing offer three subject variants:
**Man**, **Woman** and **Person** (gender-neutral wording). Each variant has its own
phrases and preview images; an option may exist in some variants and not others (for
example, facial hair). Style, Environment and Camera and light do not depend on the
variant. Switching variant keeps every selection that exists in the new variant and
reports the ones it dropped.

**E8 Option tiles.** Each option shows a preview image and a short title. Selecting
an option adds its phrase to that step's text. Each category declares whether it
allows one selection or several. Selected tiles are visibly marked and can be
deselected.

**E9 Model-aware output.** The builder writes the prompt in the target model's format:

- natural-language models get comma-joined phrases;
- tag-style models (`captionStyle: "tags"`) get each option's tag form;
- structured-prompt models get directive lines through `styleComposer.js`.

An option may carry a negative phrase. When the target studio has a negative prompt
box, those phrases go there.

**E10 Editable prompt panel.** A side panel shows one editable text box per step, a
count of filled steps, a per-step Clear, a Clear all, and Copy. Manual edits to a
step's text survive tile selections and rolls in other steps. The assembled prompt is
the steps' text joined in step order.

**E11 Length meter.** The panel shows the assembled prompt's length against the
target model's prompt limit and warns when the prompt exceeds it.

**E12 Search.** A search box filters options across all steps by title and phrase.

**E13 Compatibility rules.** The catalog can declare that two options, or an option
and a category, exclude each other (for example, a bald hairstyle excludes hair
colour). Selecting an excluded combination by hand is allowed and shows a warning.

### Roulette

**E14 Roulette.** A Roulette button randomly fills the build. Every category is in one
of three states:

- **Roll**: Roulette replaces its selection with a random pick;
- **Pinned**: Roulette keeps its current selection unchanged;
- **Off**: Roulette leaves it empty.

A user can pin or unpin any single option, any category, any whole step, and the
subject variant. Pinning a step pins every category in it. Multi-select categories
roll a random count between zero and a per-category maximum the catalog declares.

**E15 Roulette respects the build.** A roll never produces a combination E13 excludes,
never picks an option missing from the current subject variant, and never changes a
step whose text the user edited by hand (an edited step counts as pinned until the
user clears or unpins it). When the variant is not pinned, Roulette may also roll it.

**E16 Roll history.** The user can step back to the previous roll and forward again.
Pins, states and hand edits are not part of the undo; only the rolled selections are.

### Batch Roulette

**E17 Batch Roulette.** The user enters a count N and gets N independent rolls under
the current pins and states. Before anything runs, the builder lists the N prompts;
the user can remove an entry or reroll it alone. Rolls in one batch avoid duplicate
prompts while the unpinned choices allow it, and the builder says when they do not.

**E18 Batch runs in every studio.** Generate submits one generation per prompt with
the target studio's current settings (model, size, steps, references and so on), then
returns to that studio with the batch running.

- Image Studio: the builder saves the prompts as a prompt batch and runs it through
  the existing batch runner, which keeps its render-cap confirmation and active-job
  limit.
- Video Studio and Character Studio: each gets the same fan-out (render-cap
  confirmation, active-job limit, progress and cancel) through its own job
  submission. Neither has a batch mode today, so this adds one to each.

Each result's recipe records the prompt it was generated from (existing recipe
behaviour).

### Saving and restoring

**E19 Reopen restores the session.** Reopening the builder for the same target studio
restores the last selections, step text, pins and states, stored with the existing UI
preferences.

**E20 Saved builds.** A user can save the current build under a name and load it
later. A saved build keeps the selections, step text, subject variant, pins and
category states, so a pinned character can be reused across sessions. Saved builds
are listed and managed in the Preset Manager.

### Catalog and images

**E21 Catalog file.** New catalog content lives in one versioned manifest,
`config/manifests/builtin.prompt-builder.json`, with a schema in `packages/schemas`.
Each option has a stable id, title, natural-language phrase, tag form, optional
negative phrase, subject variants (where E7 applies), exclusions (E13), and image
path. Style and appearance options are referenced by their existing ids, never
copied.

**E22 Original content.** No phrase or image is copied from PromptDexter or any other
third-party prompt site. Catalog phrases are written for SceneWorks.

**E23 Generated preview images.** A resumable script renders one preview per option
and variant through the local rust-api with `z_image_turbo`, a fixed seed and a
per-option subject prompt, the same way `generate-style-thumbnails.mjs` does. It
writes 256 px WebP tiles. Existing appearance entries that have no image get one from
the same script. Before rendering, the Z-Image licence on its model card is confirmed
to allow redistributing outputs.

**E24 Image delivery.** The images ship inside the app, like the style thumbnails,
when their total is at most 50 MB. If the measured total is larger, the work stops
and Michael chooses between a first-use download pack and smaller tiles.

**E25 Accessibility and platforms.** The builder works in the desktop app and in the
web client (including LAN server mode). Every tile, pin and state control is
keyboard-reachable, has an accessible name, and exposes its state to screen readers.

## Acceptance tests

1. From Image Studio, open the builder, pick one option in each of the six steps,
   choose Replace prompt: the studio prompt box holds the assembled prompt and the
   builder is closed.
2. Repeat from Video Studio and Character Studio, in both Advanced and Simple UI, and
   from the main-navigation entry with each target studio.
3. With a tag-style model selected, the returned prompt is tag form; with a
   structured-prompt model selected, it is directive lines.
4. Exit with unsaved selections shows the discard confirmation; Exit with none closes
   at once and the studio prompt is unchanged.
5. Pin the Subject step and the Environment step, roll 20 times: every roll keeps the
   same subject and environment text and varies at least one other step; no roll
   contains an excluded combination.
6. Batch Roulette with N = 4 from Image, Video and Character Studio: the review list
   shows 4 prompts, Generate starts 4 jobs with the studio's settings, and each
   result's recipe holds its own prompt.
7. Save a build with pins, reload the app, load the build: selections, text, variant,
   pins and states match.
8. Every catalog option resolves to an existing image for each of its variants, the
   schema check passes, and the bundled image total is at most 50 MB.
9. Keyboard only: reach every step, select and deselect a tile, pin a category, roll,
   and return the prompt.

## Decisions (2026-12-09)

| Question | Decision | Made by |
|---|---|---|
| Q1 Subject variants | Man, Woman and Person | Michael |
| Q2 Image delivery | Bundle; consider a download only if the total is too big (threshold 50 MB, E24) | Michael; threshold chosen by Claude |
| Q3 Image model | `z_image_turbo` | Michael |
| Q4 Standalone entry | Yes (E5) | Michael |
| Q5 Saved builds | Yes (E20); saved builds carry pins and states so pinned characters persist | Michael; pin storage added by Claude |
| Roulette and Batch Roulette | Added (E14–E18) | Michael |
| A hand-edited step counts as pinned during rolls | E15 | Claude, medium confidence: the alternative silently discards typed text |
| Batch in Video and Character Studio adds a batch mode to each | E18 | Claude, high confidence: the requirement is batch from every launching studio |

## Implementation plan (approved 2026-12-09, items SW-7472 to SW-7483)

Feature SW-F401 holds E1–E25. Simple UI has Image and Video studios only, so E1's
Simple-shell launch covers those two; Character Studio exists only in Advanced.

| Key | Type | Item | Acceptance (1–3) | Inherits | Blocked by |
|---|---|---|---|---|---|
| SW-7472 | story | Walking skeleton: catalog schema and starter manifest, full-window builder launched from Advanced Image Studio, six step tabs, tiles, prompt panel, Replace/Append, Exit with unsaved guard | Image Studio button opens the full-window builder; picking tiles in each step and Replace puts the assembled prompt in the box; Exit with unsaved picks asks to discard | E2 E3 E4 E6 E8 E10 E21 E25 | none |
| SW-7473 | story | Launch from Video and Character Studio, Simple Image and Video, and a main-navigation entry with target-studio picker | Each of the five launch points opens the builder for its studio and model; the nav entry returns the prompt into the chosen studio | E1 E3 E5 E25 | SW-7472 |
| SW-7474 | story | Model-aware output, negative phrases and length meter | Tag model gets tags, structured model gets directive lines, others comma phrases; negatives fill the negative box; meter warns past the model limit | E9 E11 | SW-7472 |
| SW-7475 | story | Subject variants (Man, Woman, Person), compatibility rules and search | Variant switch keeps shared selections and lists dropped ones; excluded pairs show a warning; search filters all steps | E7 E12 E13 E25 | SW-7472 |
| SW-7476 | story | Roulette with Roll/Pinned/Off states, pinning at option/category/step/variant level, and roll history | Roll keeps every pinned item and hand-edited step; no roll yields an excluded pair or a missing-variant option; back and forward restore earlier rolls | E14 E15 E16 E25 | SW-7475 |
| SW-7477 | story | Session restore and saved builds in Preset Manager | Reopen restores selections, text, pins and states; a saved build reloads identically after an app restart and is listed in Preset Manager | E19 E20 | SW-7476 |
| SW-7478 | story | Batch Roulette review list and Image Studio run | N rolls listed with remove and single reroll; Generate saves a prompt batch and runs it through Image Studio's batch runner | E17 E18 | SW-7476 |
| SW-7479 | story | Batch mode for Video Studio and Character Studio | Batch Roulette from either studio starts one job per prompt with render-cap confirmation, active-job limit, progress and cancel | E18 | SW-7478 |
| SW-7480 | task | Write the full phrase catalog for all six steps and three variants | Every E6 category has options with phrase, tag form and variant coverage; schema check passes; no third-party text | E6 E7 E13 E21 E22 | SW-7475 |
| SW-7481 | task | Preview image generator script, licence check and 20-image measurement | Script renders tiles resumably with z_image_turbo; Z-Image licence confirmed; measured KB and seconds per tile recorded with a projected total | E22 E23 E24 | SW-7472 |
| SW-7482 | task | Render and bundle every preview image | Every option and variant resolves to a bundled tile and the total is at most 50 MB, or work stops for Michael's E24 choice | E23 E24 | SW-7480 SW-7481 |
| SW-7483 | task | Feature acceptance and final PR to main | Feature acceptance tests 1–9 pass on the integrated branch; final PR merged | all | SW-7473 SW-7474 SW-7477 SW-7479 SW-7482 |

Item 11 needs a loan of the dev Mac GPU (state the duration, get Michael's go).

## Size estimate (unmeasured, to be replaced by E24's measurement)

- I converted 40 existing style thumbnails to 256 px WebP: 8 KB each. Those sources
  are 128 px, so real 256 px renders will be larger; I estimate 10–20 KB per tile
  (confidence: medium).
- I estimate about 2,500 images: roughly 700 options per variant across Subject, Pose
  and Clothing times three variants, about 300 environments, and about 150 camera,
  light and appearance tiles (confidence: low; the catalog is not written yet).
- That gives 25–50 MB, against a 181 MB macOS installer for v0.11.1.
- I have not measured render time per image on `z_image_turbo`.
