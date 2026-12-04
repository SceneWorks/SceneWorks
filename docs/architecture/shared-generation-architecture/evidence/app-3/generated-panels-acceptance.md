# SW-F350 · APP-3 · Generated panels — Acceptance Evidence

## Scope and delivery boundary

- **Feature:** `SW-F350` (`SGA APP-3 · Generated panels`)
- **Integration branch:** `feature/sw-f350-generated-panels`
- **Integrated `origin/main` revision:** `72a94e1b563a079ee2861477c7b598066e73d434` (includes PR #3592 `SW-F389: RefMods in Image Studio` and PR #3596 `MOSS-Image: faster CUDA renders, SFT imports with step modes, opt-in INT8 attention`)
- **Inference pin:** unchanged by SW-F350. The branch made zero `Cargo.toml` / inference-dependency changes relative to `origin/main`: prior to the terminal `origin/main` merge it sat on `8475fd64f68a105eb7c172da3d1ad41b298967cd`; after merging `origin/main` (`72a94e1b56`), it inherits `origin/main`'s locked `SceneWorks/inference` pin (`bd78b33b5fcf2b3387d81357d0b18e50129cce58`, ancestor of `inference` `main`).
- **Included items:**

| Item | Type | Scope delivered |
|---|---|---|
| `SW-7040` | task | Built the Rust-exported panel schema (`crates/sceneworks-options/src/panel_schema.rs`, `examples/panel_schema.rs`), the shared browser renderer engine (`apps/web/src/optionPanels/`), and migrated Image Studio (`ImageModelSettings`, `ImageSamplingSettings`, `ImageFinishSettings`, `ImageLookSettings`, `ImagePromptComposer`) and all three Simple Studios (`SimpleImageStudio`, `SimpleVideoStudio`, `SimpleAudioStudio`), with PAT-8 baseline capture and tests. |
| `SW-7041` | story | Migrated Video Studio (`VideoModelOutputSettings`, `VideoSamplingSettings`, `VideoStyleSettings`, `VideoCharacterLoraSettings`, `ReplacePersonPanel`, `VideoUpscalePanel`), Audio Studio & YuE2 Lab (`AudioGenerationSettings`, `AudioAdvancedPanel`, `audioYueControls`, `Yue2GenerationSettings`, `Yue2AdvancedPanel`), Training Studio (`ConfigureJobPanel`, `IrisTrainingOptions`, `IrisTaskOptions`, `IrisCurriculaOptions`), Document Studio (`DocumentStudio`), Preset Manager (`PresetManagerScreen`, `PresetAdvancedSection`), and Film Render (`FilmRenderOptions`) onto generated option panels and controls. |
| `SW-7042` | task | Migrated Character Studio (`CharacterStudio`, `characterPanels`, `CharacterAdvancedOptions`) and every structured editor (`MultiPhaseEditor`, `PoseLibraryPicker`, `Flux3LayoutEditor`, `StructuredPromptBuilder` / Ideogram caption, `MossImageEditControls`, `MossTensorControls`, `BatchPromptPanel`, `WorkflowDropPanel` sample index, `IrisRestoreControls`, `ControlPanel`, appearance menu) behind the enumerated OPT-5 custom renderer registry (`structuredRenderers.jsx`, `customRenderers.js`). |
| `SW-7043` | task | Deleted `apps/web/src/macGating.js`, `apps/web/src/candleGating.js`, their tests, and all per-backend `mac*`/`candle*` gating exports in `modelEligibility.js`; replaced them with backend-neutral served-availability helpers (`availableModels`, `blockedModels`, `modelBlock`, `modelFeatureBlock`, `videoModeBlock`, `featureBlock`, `upscaleEngineBlocked`, `trainingKernelBlocked`, `lokrOnWanBlocked`); and resolved APP-1 inventory rows 34, 37, 39, 41, and 45 with a 17,310-tuple union parity suite. |
| `SW-7044` | task | Terminal `origin/main` (`72a94e1b56`) integration, seam audit, schema artifact regeneration (`image.refModIds`, `image.refModComposition`), PAT-8 baseline recapture against `72a94e1b56`, Vite route-budget lazy-chunk optimization, acceptance evidence publication, and full assembled native + web validation. |

## Requirement coverage

| Requirement | Coverage | Verification anchor |
|---|---|---|
| `E1` / `OPT-5` | Every studio's option panel (Image, Video, Audio, YuE2 Lab, Training, Document, Character, Preset Manager, Film Render, and Simple Image/Video/Audio) renders from `OptionSpec`-exported schemas via `GeneratedOptionPanel` / `GeneratedOptionControl`, with disclosures collapsed by default and accessibility preserved. | `apps/web/src/optionPanels/engine.test.jsx`, `pat8ImageAndSimple.test.jsx`, `pat8VideoAudioTraining.test.jsx`, `pat8CharacterAndStructured.test.jsx` |
| `E2` / `OPT-1` / `OPT-3` / `OPT-4` | Panel schemas (`optionPanelSchema.json` and per-domain `image`, `video`, `audio`, `training`, `document` splits) and browser upgrade metadata (`optionUpgradeMetadata.json`) are generated directly from `crates/sceneworks-options` and checked for freshness in Rust tests; browser validation stays wired through the shared portable validator. | `cargo test -p sceneworks-options -p sceneworks-options-wasm` (`panel_schema` freshness, `upgrade::browser_metadata_is_generated_from_the_native_registry`, `option_coverage`, `validation_corpus`) |
| `E3` / `OPT-2` / `HOOK-4` / `TOOL-3` | Per-backend gating modules (`macGating.js`, `candleGating.js`) and duplicated per-backend gating exports are deleted. Availability derives solely from served `ModelSpec` and backend capability exports; flipping served capabilities flips UI availability with zero table edits. | `apps/web/src/optionPanels/opt2GatingRemoval.test.jsx`, `apps/web/src/modelEligibility.test.js` |
| `E4` / `PAT-5` | Remaining APP-3 web builtin model-id conditional checks (rows 34, 37, 39, 41, 45 of `appreg2-live-table-inventory.md`) are derived from served `ModelSpec` metadata (`family`, `adapter`, `loraCompatibility`, `resources`, `recommended`, `minimaxH3Partition`, `capabilities`). | `apps/web/src/optionPanels/opt2GatingRemoval.test.jsx`, `mossImageIdentity.test.js`, `minimaxH3Turbo.test.js`, `trainingBase.test.js` |
| `E5` / `OPT-8` / `PAT-8` | Typed refusal summaries (`validationSummary`) and declared side effects (`effects.js`: PiD ↔ Upscale/Hires.fix, Decoder ↔ PiD, MOSS DMD exclusions) are preserved across generated surfaces, and every studio surface matches its pre-APP-3 / `origin/main` PAT-8 baseline with zero unapproved diffs. | `pat8ImageAndSimple.test.jsx`, `pat8VideoAudioTraining.test.jsx`, `pat8CharacterAndStructured.test.jsx`, `apps/web/src/screens/DocumentStudio.test.jsx` |

## Feature-end census: generated panels and enumerated custom renderers

### Rust-derived schema artifacts (`schemaVersion: 1`)

Generated by `cargo run -p sceneworks-options --example panel_schema` (with `--domain <name>` splits so routes only load their own option metadata):

| Artifact | Option specs included | Consumers |
|---|---|---|
| `apps/web/src/optionPanels/optionPanelSchema.json` | 35 shared, 220 image, 104 video, 104 audio, 324 training, 7 character, 82 other (876 total specs) | Full schema freshness verification and cross-domain tests |
| `apps/web/src/optionPanels/imagePanelSchema.json` | 35 shared + 220 image (incl. `image.refModIds`, `image.refModComposition`) | Image Studio, Simple Image Studio, Character Studio (`characterSchema.js`), Preset Manager |
| `apps/web/src/optionPanels/videoPanelSchema.json` | 35 shared + 104 video | Video Studio, Simple Video Studio, Film Render |
| `apps/web/src/optionPanels/audioPanelSchema.json` | 104 audio | Audio Studio, YuE2 Lab, Simple Audio Studio |
| `apps/web/src/optionPanels/trainingPanelSchema.json` | 324 training | Training Studio (`ConfigureJobPanel`, Iris task/curricula/training panels) |
| `apps/web/src/optionPanels/documentPanelSchema.json` | 35 shared + 16 document | Document Studio |

### Migrated studio and component surfaces (37 production files)

- **Shared engine:** `GeneratedOptionPanel.jsx`, `GeneratedOptionControl.jsx`, `registry.js`, `predicates.js`, `effects.js`, `customRenderers.js`, `structuredRenderers.jsx`, `structuredSpecs.js`, plus domain schema bridges (`imageSchema.js`, `videoSchema.js`, `audioSchema.js`, `trainingSchema.js`, `documentSchema.js`, `characterSchema.js`, `simpleSchema.js`).
- **Image Studio:** `ImageStudio.jsx`, `ImageModelSettings.jsx`, `ImageSamplingSettings.jsx`, `ImageFinishSettings.jsx`, `ImageLookSettings.jsx`, `ImagePromptComposer.jsx`, `imageOptionRenderers.jsx`.
- **Video Studio & Film Render:** `VideoModelOutputSettings.jsx`, `VideoSamplingSettings.jsx`, `VideoStyleSettings.jsx`, `VideoCharacterLoraSettings.jsx`, `ReplacePersonPanel.jsx`, `VideoUpscalePanel.jsx`, `components/editor/FilmRenderOptions.jsx`.
- **Audio Studio & YuE2 Lab:** `AudioStudio.jsx`, `AudioGenerationSettings.jsx`, `AudioAdvancedPanel.jsx`, `audioYueControls.jsx`, `Yue2GenerationSettings.jsx`, `Yue2AdvancedPanel.jsx`.
- **Training Studio:** `ConfigureJobPanel.jsx`, `IrisTrainingOptions.jsx`, `IrisTaskOptions.jsx`, `IrisCurriculaOptions.jsx`.
- **Document Studio, Character Studio & Preset Manager:** `DocumentStudio.jsx`, `CharacterStudio.jsx`, `characterPanels.jsx`, `CharacterAdvancedOptions.jsx`, `PresetManagerScreen.jsx`, `PresetAdvancedSection.jsx`.
- **Simple Studios:** `SimpleImageStudio.jsx`, `SimpleVideoStudio.jsx`, `SimpleAudioStudio.jsx`.
- **Structured & shared control panels:** `ControlPanel.jsx`, `IrisRestoreControls.jsx`, `MossImageEditControls.jsx`, `WorkflowDropPanel.jsx`.

### Enumerated OPT-5 custom renderers

`apps/web/src/optionPanels/customRenderers.js` and `crates/sceneworks-options/src/panel_schema.rs` enforce a closed allowlist of **24 renderer keys** covering all **12 OPT-5 structured renderer categories** (16 core structured keys + 8 composite domain keys); unregistered renderer names throw at registry creation (`createCustomRendererRegistry`):

| # | OPT-5 structured shape | Enumerated renderer key(s) |
|---|---|---|
| 1 | Phase editor | `phaseEditor` (`MultiPhaseEditor`) |
| 2 | Pose picker | `poseEditor` (`PoseLibraryPicker`, lazy-loaded in Image Studio) |
| 3 | Layout editor | `layoutEditor` (`Flux3LayoutEditor`, lazy-loaded in Image Studio) |
| 4 | Structured prompt | `structuredPrompt` (`StructuredPromptBuilder`) |
| 5 | H3 Veda settings | `h3Veda` |
| 6 | MOSS options & reports | `mossImage`, `mossImageEdit`, `mossImageAdvanced`, `mossOrdinary`, `mossTensor` |
| 7 | Prompt batch | `promptBatch` (`BatchPromptPanel`) |
| 8 | Sample index | `sampleIndex` (`WorkflowDropPanel` / replay) |
| 9 | Number pair | `numberPair` (e.g., guidance intervals) |
| 10 | YuE2 lab | `yue2Lab` |
| 11 | Ideogram structured caption | `ideogramCaption` (`StructuredPromptBuilder`) |
| 12 | Character builder | `characterBuilder` (`characterPanels`) |
| — | Composite domain controls | `appearanceMenu`, `aspectResolution`, `h3ImageSampler`, `irisRestore`, `lossyAttention`, `lowResStart`, `nag`, `pag` |

Primitive renderers handled directly by `GeneratedOptionControl.jsx`: `checkbox`, `toggle`, `number`, `range`, `select`, `radioGroup`, `text`, `textarea`, `list`, `chips`, `sheetSelect` (11 primitives).

## OPT-2 and APP-1 inventory resolution

All five APP-3 rows in `docs/architecture/shared-generation-architecture/evidence/appreg2-live-table-inventory.md` are resolved and pinned by automated regression tests (`apps/web/src/optionPanels/opt2GatingRemoval.test.jsx`):

- **Row 34 (`macGating.js`, `candleGating.js`, per-backend `modelEligibility.js` exports):** deleted modules, tests, and exports; replaced with unified backend-neutral helpers reading served `ModelSpec` and capabilities payloads. Verified **0 diffs across 17,310 union tuples** (137 catalog models × 5 capability states across platform/mode/studio/feature/upscale/training-target checks).
- **Row 37 (`videoTierHelpers.js` LTX id constants):** deleted `ltxVideoModelId` / `ltx25VideoModelId`; migrated callers to served `ModelSpec` predicates (`isLtx25VideoModel`, `isLtx23PipelineModel`, `defaultVideoModelIdFor`).
- **Row 39 (`mossImageIdentity.js` live catalog check):** `isMossImageCatalogEntry` derives from served `family === "moss_image"` / `adapter.startsWith("moss_image")`; persisted replay ids stay isolated in `isMossImageReplayId`.
- **Row 41 (`minimaxH3Turbo.js` `defaultTurboVariant`):** derives reference-only partition identity from served `minimaxH3Partition` / `capabilities` instead of `"minimax_h3_ref"` id literals.
- **Row 45 (`trainingBase.js:26` LTX q4 training base tier):** derives from served `base?.family === "ltx-video"` instead of `["ltx_2_3", "ltx_2_5"].includes(base?.id)`.

## PAT-8 baseline coverage

Every migrated surface is verified against a checked-in pre-change baseline with zero unapproved control, payload, mutation, persistence-key, or accessibility regressions:

| Baseline fixture | Base commit | Coverage | Result |
|---|---|---|---|
| `apps/web/src/testUtils/pat8/imageAndSimpleBaseline.json` (`pat8ImageAndSimple.test.jsx`) | `72a94e1b563a079ee2861477c7b598066e73d434` (`origin/main`, recaptured cleanly in detached worktree for PR #3596's `moss_image_sft` Linux CUDA `Lossy attention (experimental)` control) | 20 surfaces (10 Image Studio + 4 Simple Image + 3 Simple Video + 3 Simple Audio) + side-effect, appearance, keyboard a11y, and emit-when-default tests | 6 / 6 tests passed, 0 diffs |
| `apps/web/src/testUtils/pat8/videoAudioTrainingBaseline.json` (`pat8VideoAudioTraining.test.jsx`) | `45e1691a1f42f21f757e4a9f42085cdeb0c48d41` | 19 surfaces (Video, Audio, YuE2 Lab, Training, Document studios) | 3 / 3 tests passed, 0 diffs |
| `apps/web/src/testUtils/pat8/characterAndStructuredBaseline.json` (`pat8CharacterAndStructured.test.jsx`) | `45e1691a1f42f21f757e4a9f42085cdeb0c48d41` | 3 Character Studio surfaces + 11 structured editors + OPT-5 renderer contract checks | All tests passed, 0 diffs |

## Vite bundle budgets (`apps/web/bundle-budgets.json`)

`apps/web/bundle-budgets.json` was **not modified**. Merging `origin/main` (`72a94e1b56`) added `imageRefModSlots` and `refMods` (~10 KB brotli combined) to Image Studio's static route closure, pushing it to `206,007 B` brotli against the `200,000 B` ceiling. Consolidating shared non-initial studio modules into a single `studio-shared` chunk in `vite.config.js` alongside lazy-loading modal/mode-only components (`PromptGuideModal` in `StudioFields.jsx`, `ImageAiAnalysisDialog` in `assetPanels.jsx`, `EditPromptTemplates` in `ImageStudio.jsx`, and `Flux3LayoutEditor` + `PoseLibraryPicker` in `imageOptionRenderers.jsx`, while keeping `IrisRestoreControls` eager so hidden-tab restore planning runs immediately on mount) restored >5 KB headroom cleanly without touching the initial chunk budget:

| Metric | Measured (brotli) | Budget (brotli) | Status |
|---|---|---|---|
| `initial` | `123,532 B` | `126,500 B` | Pass (`2,968 B` headroom) |
| `largestRoute` (`Image Studio`) | `194,314 B` | `200,000 B` | Pass (`5,686 B` headroom) |
| `largestInteractiveRoute` (`Image Studio`) | `194,706 B` | `200,000 B` | Pass (`5,294 B` headroom) |
| `largestLazyChunk` (`ImageStudio`) | `194,314 B` | `200,000 B` | Pass (`5,686 B` headroom) |
| `violations` | `[]` | `[]` | Pass |

## Terminal seam audit (`origin/main` `72a94e1b56`)

- **`apps/web/src/screens/imageStudio/ImageModelSettings.jsx`:** resolved content conflict preserving `origin/main`'s `!mossEdit` guard on `advanced.lossyAttention` inside `GeneratedOptionPanel` (`visible: Boolean(setLossyAttention && !mossEdit)`).
- **Auto-merged files audited:** `CheckpointImportPanel.jsx`, `WorkflowDropPanel.jsx`, `generationStudio.jsx`, `imageJobRequest.js`, `ImageStudio.jsx`, `VideoStudio.jsx`, `ModelCard.jsx`, `useVideoPresetState.js`, `useVideoSubmission.js`, `workflowReplayValidation.js`, `crates/sceneworks-options/src/requests.rs`, plus new `ImageRefModSettings.jsx` and `useImageRefMods.js`. Confirmed zero re-introduced `mac*`/`candle*` gating calls, intact MOSS SFT import / INT8 attention / RefMod composition wiring, and freshly regenerated `imagePanelSchema.json` + `optionPanelSchema.json` covering `image.refModIds` and `image.refModComposition`.

## Residual limitations

- **UI and option-contract scope only:** SW-F350 changes browser option-panel rendering, option-schema export, and web availability derivation. It makes zero changes to inference kernels, engine weight loaders, worker execution paths, or memory admission.
- **No Tier 2 GPU campaign required:** validation is Tier 0 / CPU-only (Rust unit/integration/clippy/fmt/freshness suites, Node root checks, ESLint, Vite production build & bundle budgets, and jsdom PAT-8 / studio suites with mocked API/network boundaries). No live browser E2E or GPU rendering campaign was run because no execution backend or worker inference path changed.
- **Lazy-loaded modal/editor chunks:** `PromptGuideModal`, `ImageAiAnalysisDialog`, `EditPromptTemplates`, `Flux3LayoutEditor`, and `PoseLibraryPicker` now fetch on first open/activation inside `<React.Suspense fallback={null}>`; this matches the existing `ImageRefModSettings` lazy pattern in `ImageStudio.jsx`.
