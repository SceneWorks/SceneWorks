//! Request preparation for prompt-refinement jobs.
use super::*;
use sceneworks_core::request_validation::utility_validation::VIDEO_MOTION_FRAME_CACHE_DIR;

pub(super) struct RefineRequest {
    pub(super) task: RefineTask,
    pub(super) original_prompt: String,
    pub(super) image_refs: Vec<gen_core::core_llm::ImageRef>,
    pub(super) image_reference_count: usize,
    pub(super) qwen_rewriter: Option<crate::qwen_prompt_rewrite::Rewriter>,
    pub(super) model: String,
    pub(super) target_model_id: Option<String>,
    pub(super) thinking_mode: gen_core::core_llm::ThinkingMode,
    pub(super) thinking_mode_name: &'static str,
    pub(super) max_new_tokens: u32,
    pub(super) kv_compression: gen_core::core_llm::KvCompressionPolicy,
    pub(super) temperature: f32,
    pub(super) work_message: &'static str,
    pub(super) done_message: &'static str,
    pub(super) weights_dir: PathBuf,
    pub(super) system: String,
    pub(super) user_message: String,
    pub(super) prompt_exclusions: Vec<sceneworks_core::options::prompt_content::PromptExclusion>,
    /// SW-7102: the engine-built MiniMax-H3-Image expansion request and what its reply is checked
    /// against. `None` for every other task.
    pub(super) h3_expand: Option<H3Expand>,
    /// The installed block draft a refine, describe or film plan on a tiered describer
    /// loads with, at its tier's precision. An expansion carries its own in `h3_expand`.
    pub(super) describer_block_draft: Option<crate::block_draft::BlockDraftChoice>,
    /// The batch-describe model whose load this job makes ([`describer_load`]): the Vision
    /// Captioner, a tiered describer's tier or Loop (SW-F394). `None` for every other model and
    /// task.
    ///
    /// [`describer_load`]: crate::batch_describe_jobs::describer_load
    pub(super) describer_load: Option<crate::batch_describe_jobs::DescribeModel>,
    /// The tiered describer, and its tier, whose memory floor a "Prompt from image" task checks before
    /// its load ([`floor_checked_from_image`]). `None` for every other model and task.
    ///
    /// [`floor_checked_from_image`]: sceneworks_core::dataset_batch_describe::TieredDescriber::floor_checked_from_image
    pub(super) floor_check: Option<(
        &'static sceneworks_core::dataset_batch_describe::TieredDescriber,
        &'static str,
    )>,
    /// Admitted plan produced when Loop resolved its weights inside `AdmissionPipeline` (`SW-7421`).
    pub(super) loop_admitted: Option<crate::admission::utility::LlmVlmAdmitted>,
    /// Any tiered describer and resolved tier loaded by this refine job (`SW-7363`), so BF16
    /// Candle/CUDA TP=2 upgrade and warm TP=2 cache reuse apply to all Qwen3.8/Qwen4 refine tasks
    /// (including `ImageDescribe`, `ImageCaption`, `VideoMotionDescribe`, `FilmPlan`, and `Rewrite`).
    pub(super) describer_tier: Option<(
        &'static sceneworks_core::dataset_batch_describe::TieredDescriber,
        &'static str,
    )>,
}

/// A MiniMax-H3-Image expansion: the request `core_llm::minimax_h3_image_pe` assembled from the
/// model's verified prompt files, and the reply contract.
pub(super) struct H3Expand {
    pub(super) request: gen_core::core_llm::TextLlmRequest,
    pub(super) reply: H3ExpandReply,
    /// The installed Qwen3.8-27B block draft the expander's load names (SW-7204), at its tier's
    /// precision; `None` when none is installed.
    pub(super) block_draft: Option<crate::block_draft::BlockDraftChoice>,
}

/// What an expansion reply is parsed against.
pub(crate) struct H3ExpandReply {
    pub(crate) workflow: crate::minimax_h3_image_prompt_expand::Workflow,
    pub(crate) aspect: gen_core::core_llm::minimax_h3_image_pe::AspectSelection,
    pub(crate) allowed_ratios: Vec<String>,
    /// The expander model that runs (SW-7208), recorded on the result.
    pub(crate) model_id: &'static str,
    pub(crate) tier: Option<&'static str>,
    /// The `LoadSpec` source the expander was loaded from (set by the job once it builds the load
    /// spec), recorded on the result's `executionIdentity.weightsDir`.
    pub(crate) weights_source: String,
    /// What the expansion decoded with (SW-7204, set by the job after the generation): proposer,
    /// block draft and per-pass counts, recorded on `executionIdentity.decode`. `Null` until set.
    pub(crate) decode: Value,
    /// Whether the job had to ask again with reasoning off because the first reply's reasoning
    /// used up the budget (set by the job after the generation).
    pub(crate) recovery: crate::minimax_h3_image_prompt_expand::Recovery,
}

type DecodedVisionReference = (gen_core::core_llm::ImageRef, (u32, u32));

fn load_video_motion_frames(
    data_dir: &Path,
    paths: &[String],
) -> WorkerResult<Vec<DecodedVisionReference>> {
    use sceneworks_core::catalog_local_sources::CatalogDirectory;
    use sceneworks_core::image_decode::{decode_image_bounded, ImageDecodeLimits};

    const LIMITS: ImageDecodeLimits = ImageDecodeLimits {
        max_bytes: 16 * 1024 * 1024,
        max_width: 2048,
        max_height: 2048,
        max_pixels: 2048 * 2048,
        max_alloc: 32 * 1024 * 1024,
        catalog_formats_only: true,
    };
    let root_relative = Path::new("cache").join(VIDEO_MOTION_FRAME_CACHE_DIR);
    let canonical_data_dir = data_dir
        .canonicalize()
        .map_err(|error| WorkerError::InvalidPayload(format!("Catalog video samples: {error}")))?;
    let rooted = CatalogDirectory::open(&canonical_data_dir)
        .and_then(|dir| dir.directory(&root_relative, false))
        .map_err(|error| WorkerError::InvalidPayload(format!("Catalog video samples: {error}")))?;
    let authored_root = data_dir.join(&root_relative);
    let canonical_root = canonical_data_dir.join(&root_relative);
    paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let invalid = |detail: &str| {
                WorkerError::InvalidPayload(format!("Catalog video frame {}: {detail}", index + 1))
            };
            let path = Path::new(path);
            let relative = path
                .strip_prefix(&authored_root)
                .or_else(|_| path.strip_prefix(&canonical_root))
                .map_err(|_| invalid("must be inside the catalog video frame cache"))?;
            let name = relative
                .file_name()
                .and_then(std::ffi::OsStr::to_str)
                .ok_or_else(|| invalid("missing frame filename"))?;
            let parent = relative
                .parent()
                .ok_or_else(|| invalid("missing frame directory"))?;
            let bytes = rooted
                .directory(parent, false)
                .and_then(|dir| dir.read(name, LIMITS.max_bytes as u64))
                .map_err(|error| invalid(&error.to_string()))?;
            if image::guess_format(&bytes).ok() != Some(image::ImageFormat::Jpeg) {
                return Err(invalid("expected a JPEG sample"));
            }
            let (decoded, _) = decode_image_bounded(&bytes, LIMITS)
                .map_err(|error| invalid(&error.to_string()))?;
            let size = (decoded.width(), decoded.height());
            let image = vision_image_ref(decoded).map_err(|error| invalid(&error))?;
            Ok((image, size))
        })
        .collect()
}

pub(super) async fn parse_refine_request(
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<RefineRequest> {
    let effective = sceneworks_core::request_validation::resolve(
        "promptRefine",
        &job.payload,
        &JsonObject::new(),
    )
    .map_err(WorkerError::Validation)?;
    let payload = &effective;
    // The job is dispatched by the `task` discriminator: `magic_prompt` (text idea → JSON caption,
    // sc-5997), `image_caption` (reference image → JSON caption, sc-8105 — the `core_llm` VISION path),
    // or the default free-text rewrite. The two caption tasks both emit a JSON-constrained Ideogram
    // caption; `image_caption` additionally carries an image and needs no text prompt.
    // Classify the job into ONE `RefineTask` value from the `task` discriminator, instead of the five
    // scattered booleans re-derived per ladder that this refactor replaced (sc-8921, F-119). Every
    // per-task property (vision? caption? temperature, messages) is now a method on the enum or a single
    // `match` below, so no incoherent boolean combination is representable.
    let task = RefineTask::from_payload(payload.get("task").and_then(Value::as_str));
    if task == RefineTask::VideoMotionDescribe {
        let model = crate::payload::trimmed_string(payload.get("model"));
        if sceneworks_core::dataset_batch_describe::tiered_describer(model).is_none()
            && !matches!(
                model,
                Some(
                    sceneworks_core::dataset_batch_describe::VISION_CAPTIONER_REPO
                        | sceneworks_core::loop_utility::MODEL_REPO
                )
            )
        {
            return Err(WorkerError::InvalidPayload(
                "Video motion description requires a registered native vision describer."
                    .to_owned(),
            ));
        }
    }
    let original_prompt = payload
        .get("prompt")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
        .to_owned();
    // The vision tasks resolve + decode a reference image (the JoyCaption `load_caption_image` pattern →
    // RGB8) into the vision contract's `ImageRef`. Accept either `imagePath` or `referencePath`. The path
    // is UNTRUSTED (it arrives on the job payload over the LAN-remote API boundary, epic 4484), so — like
    // every other on-disk image/model input (JoyCaption via `resolve_dataset_item_path`, the
    // InstantID/captioner reference reads, the LoRA load path) — confine it to an app-managed root via
    // `normalize_app_managed_model_path` BEFORE opening it. That rejects `..` traversal and any absolute
    // path outside the app data dir / HF hub cache, closing the arbitrary-file-read gap.
    // A vision task carries one OR MORE reference images. The plural `imagePaths` array (a mood board,
    // sc-8595) takes precedence; otherwise the single `imagePath`/`referencePath` (unchanged single-image
    // path). Every path is UNTRUSTED (it arrives on the job payload over the LAN-remote API boundary,
    // epic 4484), so each is confined to an app-managed root via `normalize_app_managed_model_path`
    // BEFORE opening it — rejecting `..` traversal and any absolute path outside the app data dir / HF
    // hub cache. The order of `imagePaths` is preserved so the model reads the board in the order the
    // user assembled it. N is bounded API-side (`MAX_MOOD_BOARD_IMAGES`).
    let image_refs: Vec<DecodedVisionReference> = if task.takes_reference_images() {
        let paths: Vec<String> = match payload.get("imagePaths").and_then(Value::as_array) {
            Some(items) => items
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .collect(),
            None => payload
                .get("imagePath")
                .or_else(|| payload.get("referencePath"))
                .and_then(crate::payload::trimmed_value_str)
                .map(str::to_owned)
                .into_iter()
                .collect(),
        };
        // A VISION task has nothing to look at without an image, so an empty list is a payload
        // error. The Qwen rewrite is different by design: zero references is the legitimate
        // text-to-image case, and it is what selects the T2I rewriter below.
        if paths.is_empty() && task.is_vision() {
            return Err(WorkerError::InvalidPayload(
                "This task requires at least one non-empty `imagePath`/`imagePaths` reference image."
                    .to_owned(),
            ));
        }
        // The rewrite must see EXACTLY the ordered list the render will condition on, capped the
        // same way (S3 edit contract: 1–10 ordered references). Over the cap is a refusal rather
        // than a silent truncation: a rewrite whose `<imageN>` numbering does not match the render's
        // references would name the wrong picture.
        if task == RefineTask::QwenImageRewrite
            && paths.len() > crate::qwen_prompt_rewrite::MAX_REWRITE_REFERENCES
        {
            return Err(WorkerError::InvalidPayload(format!(
                "Qwen Image 2.1 prompt rewriting takes at most {} reference images; {} were sent.",
                crate::qwen_prompt_rewrite::MAX_REWRITE_REFERENCES,
                paths.len()
            )));
        }
        // SW-7102: the expander takes the image model's own reference cap, refused rather than
        // truncated for the same reason — `<Picture N>` must name the render's N-th reference.
        let expand_cap = sceneworks_core::contracts::MINIMAX_H3_IMAGE_EXPAND_MAX_REFERENCES;
        if task == RefineTask::MiniMaxH3ImageExpand && paths.len() > expand_cap {
            return Err(WorkerError::InvalidPayload(format!(
                "MiniMax-H3-Image prompt expansion takes at most {expand_cap} reference images; \
                 {} were sent.",
                paths.len()
            )));
        }
        let decoded = if task == RefineTask::VideoMotionDescribe {
            let data_dir = settings.data_dir.clone();
            crate::load_progress::spawn_blocking(move || {
                load_video_motion_frames(&data_dir, &paths)
            })
            .await
        } else {
            let safe_paths = paths
                .iter()
                .map(|path| {
                    normalize_app_managed_model_path(settings, path, "Vision reference image")
                })
                .collect::<WorkerResult<Vec<_>>>()?;
            crate::load_progress::spawn_blocking(move || {
                safe_paths
                    .iter()
                    .map(|path| load_vision_reference(path))
                    .collect()
            })
            .await
        };
        decoded.map_err(|error| task_join_error("vision reference image decode", error))??
    } else {
        Vec::new()
    };
    // The expander labels each reference with its SOURCE ratio; every other task needs only the
    // (downscaled) image.
    let (mut image_refs, reference_sizes): (Vec<gen_core::core_llm::ImageRef>, Vec<(u32, u32)>) =
        image_refs.into_iter().unzip();
    // More than one reference image switches the vision instruction to mood-board SYNTHESIS (one prompt
    // capturing the shared aesthetic) rather than describing a single picture.
    let multi_reference = image_refs.len() > 1;
    // Captured before `image_refs` is moved into the chat turn. The rewrite's `ratio_follow`
    // ("<image2>") is only meaningful against the list it was shown, so the result block needs the
    // count to reject an index past it.
    let image_reference_count = image_refs.len();
    // sc-24113: which of the two published Qwen rewriters this request selects, decided by the
    // REQUEST — references present means the editing rewriter — and never by a user-facing picker.
    // `None` for every other task.
    let qwen_rewriter = (task == RefineTask::QwenImageRewrite)
        .then(|| crate::qwen_prompt_rewrite::Rewriter::for_reference_count(image_refs.len()));
    // SW-7208: the model an expansion runs, MiniMax-H3-Image-PE unless the job names the
    // abliterated describer. `None` for every other task.
    let expander_model = (task == RefineTask::MiniMaxH3ImageExpand)
        .then(|| {
            sceneworks_core::contracts::minimax_h3_image_expander_model(
                payload
                    .get(sceneworks_core::contracts::MINIMAX_H3_IMAGE_EXPANDER_MODEL_KEY)
                    .and_then(Value::as_str),
            )
            .map_err(|unknown| {
                WorkerError::InvalidPayload(format!(
                    "`{unknown}` is not a MiniMax-H3-Image prompt expander model; use {}",
                    sceneworks_core::contracts::MINIMAX_H3_IMAGE_EXPANDER_MODEL_IDS.join(" or ")
                ))
            })
        })
        .transpose()?;
    let model = crate::payload::trimmed_string(payload.get("model"))
        .map(str::to_owned)
        // A rewrite defaults to its own selected checkpoint, not to the generic Anubis refiner.
        // An explicit `payload.model` still wins, which is how the real-weight smoke pins a local
        // snapshot path — the same override the film planner uses.
        .unwrap_or_else(|| {
            if let Some(expander) = expander_model {
                return crate::minimax_h3_image_prompt_expand::default_repo(expander).to_owned();
            }
            qwen_rewriter
                .map(|rewriter| rewriter.repo().to_owned())
                .unwrap_or_else(|| DEFAULT_REFINE_MODEL.to_owned())
        });
    // The TARGET model the refined prompt is destined for (the catalog id the studio has selected),
    // as distinct from `model` above, which is the refiner CHECKPOINT that does the rewriting. The
    // API forwards it as `modelId` for every refine request; sc-17162 is the first reader.
    let target_model_id = payload
        .get("modelId")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let mut thinking_mode = match (task, payload.get("thinkingMode").and_then(Value::as_str)) {
        (RefineTask::VideoMotionDescribe, _) => gen_core::core_llm::ThinkingMode::Disabled,
        (RefineTask::FilmPlan, Some("enabled")) => gen_core::core_llm::ThinkingMode::Enabled,
        (RefineTask::FilmPlan, Some("auto")) => gen_core::core_llm::ThinkingMode::Auto,
        (RefineTask::FilmPlan, _) => gen_core::core_llm::ThinkingMode::Disabled,
        _ => gen_core::core_llm::ThinkingMode::Auto,
    };
    let mut max_new_tokens = resolve_max_new_tokens(payload, task, qwen_rewriter);
    // sc-20682: the job's compressed-KV opt-in (its payload's `kvCompression`, else the worker's
    // `SCENEWORKS_LLM_KV_COMPRESSION`, else off). The engine runs compressed only for a single
    // sequence on a model matching one of its two measured architectures (Llama-3.2-3B-Instruct,
    // dense Qwen3-1.7B) within that row's context range (`crate::llm_kv_cache`); batched, short and
    // other-model requests run dense with a reason. It reports what it ran on.
    let kv_compression = crate::llm_kv_cache::job_policy(payload)?;
    let temperature = task.temperature();
    let work_message = task.work_message();
    let done_message = task.done_message();

    // Resolved BEFORE the message match (it used to sit after it) because one task's system prompt
    // is not a compiled-in asset: the Qwen rewriters ship their published template inside the
    // snapshot as `system_prompt.txt`, so building their turn needs the model directory.
    //
    // SW-7102: the expander resolves its tier directory and its upstream `prompt/` snapshot from its
    // own catalog entry (the API forwards it as `modelManifestEntry`); an explicit `payload.model`
    // is a local snapshot override, as for the other refiners.
    let expander_dirs = if task == RefineTask::MiniMaxH3ImageExpand {
        if let Some(target) = target_model_id.as_deref() {
            if !crate::minimax_h3_image_prompt_expand::is_expand_target_model(target) {
                return Err(WorkerError::InvalidPayload(format!(
                    "The MiniMax-H3-Image prompt expander only applies to `{}`; this request \
                     targets `{target}`.",
                    sceneworks_core::contracts::MINIMAX_H3_IMAGE_MODEL_ID
                )));
            }
        }
        let entry = payload
            .get("modelManifestEntry")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        // The entry is the chosen model's: an expansion never runs one model's weights under the
        // other's name.
        let expander = expander_model.expect("the expand task always names its model");
        let entry_id = entry.get("id").and_then(Value::as_str).unwrap_or_default();
        if entry_id != expander {
            return Err(WorkerError::InvalidPayload(format!(
                "this expansion runs `{expander}` but its `modelManifestEntry` is `{entry_id}`"
            )));
        }
        let override_dir = crate::payload::trimmed_string(payload.get("model"))
            .map(|path| resolve_app_managed_model_dir(settings, path, "prompt-refine model path"))
            .transpose()?;
        Some(crate::minimax_h3_image_prompt_expand::resolve_dirs(
            settings,
            &entry,
            crate::payload::trimmed_string(
                payload.get(sceneworks_core::contracts::MINIMAX_H3_IMAGE_PE_TIER_KEY),
            ),
            override_dir,
        )?)
    } else {
        None
    };
    let mut describer_block_draft = None;
    let mut floor_check = None;
    let mut describer_tier = None;
    let mut describer_load = None;
    let mut loop_admitted = None;
    // Image and clip description can run any tiered describer. The film planner and the refiner
    // use only the Qwen3.8 27B checkpoint among the tiered describers.
    let describer = sceneworks_core::dataset_batch_describe::tiered_describer(Some(&model)).filter(
        |describer| match task {
            RefineTask::ImageDescribe
            | RefineTask::ImageCaption
            | RefineTask::VideoMotionDescribe => true,
            RefineTask::FilmPlan | RefineTask::Rewrite => {
                **describer == sceneworks_core::dataset_batch_describe::QWEN38_27B_DESCRIBER
            }
            _ => false,
        },
    );
    let weights_dir = match (&expander_dirs, describer) {
        (Some(dirs), _) => dirs.weights.clone(),
        // A describer's tiers are `<tier>/` folders of a per-engine re-host, not the upstream
        // repository's snapshot root, so it loads through the describer's tier resolution (the API
        // froze the tier as `variant`).
        (None, Some(describer)) => {
            // A caption is decoded under the JSON mask, which needs thinking off.
            if matches!(task, RefineTask::Rewrite | RefineTask::ImageCaption) {
                thinking_mode = gen_core::core_llm::ThinkingMode::Disabled;
            } else if task == RefineTask::ImageDescribe {
                thinking_mode = gen_core::core_llm::ThinkingMode::Enabled;
                max_new_tokens =
                    explicit_max_new_tokens(payload).unwrap_or(REASONING_DESCRIBE_MAX_NEW_TOKENS);
            }
            // A non-string tier is refused, never read as "no tier": that would run the default.
            let requested = match payload.get("variant") {
                None | Some(Value::Null) => None,
                Some(Value::String(tier)) => Some(tier.as_str()),
                Some(other) => {
                    return Err(WorkerError::InvalidPayload(format!(
                        "{} variant (the model tier) must be a string, got {other}.",
                        describer.family
                    )))
                }
            };
            let tier = describer
                .resolve_tier(requested)
                .map_err(WorkerError::InvalidPayload)?;
            describer_tier = Some((describer, tier));
            if task.is_vision() && describer.floor_checked_from_image {
                floor_check = Some((describer, tier));
            }
            describer_block_draft = crate::block_draft::installed_block_draft(
                &settings.data_dir,
                describer.model_id,
                Some(tier),
            );
            describer_load = Some(crate::batch_describe_jobs::DescribeModel::Tiered(describer));
            crate::batch_describe_jobs::tiered_describer_weights_dir(settings, describer, tier)?
        }
        (None, None) if model == sceneworks_core::loop_utility::MODEL_REPO => {
            thinking_mode = gen_core::core_llm::ThinkingMode::Disabled;
            describer_load = Some(crate::batch_describe_jobs::DescribeModel::Loop);
            let (dir, admitted) =
                crate::loop_utility::weights_dir_with_admission(settings, &job.job_type, payload)
                    .await?;
            loop_admitted = Some(admitted);
            dir
        }
        (None, None) => {
            if model == sceneworks_core::dataset_batch_describe::VISION_CAPTIONER_REPO {
                describer_load = Some(crate::batch_describe_jobs::DescribeModel::VisionCaptioner);
            }
            resolve_app_managed_model_dir(settings, &model, "prompt-refine model path")?
        }
    };
    let mut h3_expand = None;

    // Build the `(system, user)` chat text per task: the caption tasks swap Ideogram's caption system
    // prompt in for the rewrite rules, describe supplies the prose/tags describe asset, and the default
    // rewrite assembles its guide/workflow system prompt with the user's prompt as the turn.
    let (mut system, mut user_message) = match task {
        RefineTask::ImageCaption => build_image_caption_messages(multi_reference),
        RefineTask::VideoMotionDescribe => build_video_motion_describe_messages(),
        RefineTask::ImageDescribe => {
            // sc-8205: the describe style (prose vs booru tags) is selected per-model by the
            // `captionStyle` payload field the web forwards from the catalog; absent/unknown → prose.
            let style =
                DescribeStyle::from_payload(payload.get("captionStyle").and_then(Value::as_str));
            build_image_describe_messages(style, multi_reference)
        }
        RefineTask::MagicPrompt => {
            let aspect_ratio = crate::payload::trimmed_string(payload.get("aspectRatio"))
                .expect("shared magic-prompt default");
            build_magic_prompt_messages(&original_prompt, aspect_ratio)
        }
        // sc-22713: the composed planning request IS the user turn; the embedded asset carries the
        // JSON contract. No guide/workflow assembly — a plan is not a prompt rewrite.
        RefineTask::FilmPlan => build_film_plan_messages(&original_prompt),
        // sc-24113. The system prompt is Qwen's OWN published template, read out of the installed
        // snapshot and verified against the frozen revision's SHA-256 — not a SceneWorks rewrite
        // and not vendored into this repo (`qwen_prompt_rewrite`'s module docs give the licence and
        // freshness reasons). The user turn is the brief verbatim; for an edit the ordered
        // references ride alongside it as `Content::Image` blocks, attached below exactly as the
        // caption tasks attach theirs.
        RefineTask::QwenImageRewrite => {
            let rewriter = qwen_rewriter.expect("the rewrite task always selects a rewriter");
            // The rewriters are keyed to ONE image model. Serving a different target's request with
            // Qwen's template would hand the user a rewrite tuned for a model they are not running.
            if let Some(target) = target_model_id.as_deref() {
                if !crate::qwen_prompt_rewrite::is_rewrite_target_model(target) {
                    return Err(WorkerError::InvalidPayload(format!(
                        "The Qwen Image 2.1 prompt rewriters only apply to {}; this request \
                         targets `{target}`.",
                        crate::qwen_prompt_rewrite::rewrite_target_models_label()
                    )));
                }
            }
            (
                crate::qwen_prompt_rewrite::load_system_prompt(&weights_dir, rewriter)?,
                original_prompt.clone(),
            )
        }
        // SW-7102. The engine assembles the whole request from the model's own prompt files, read
        // from the upstream snapshot and checked against `prompt/manifest.json`; nothing licensed
        // is compiled in. An edit's references ride inside that request as `<Picture N>` parts,
        // in order, each labelled with its source ratio.
        RefineTask::MiniMaxH3ImageExpand => {
            use crate::minimax_h3_image_prompt_expand as expand;
            let dirs = expander_dirs
                .as_ref()
                .expect("the expand task always resolves its directories");
            let files = expand::load_prompt_files(&dirs.prompt_root)?;
            let aspect =
                expand::aspect_selection(payload.get("aspectRatio").and_then(Value::as_str))?;
            let references: Vec<_> = image_refs
                .drain(..)
                .zip(reference_sizes.iter().copied())
                .map(|(image, size)| expand::edit_reference(image, size))
                .collect();
            let mut request =
                expand::build_request(&files, &original_prompt, &references, &aspect)?;
            // The published budget unless the payload overrides it.
            if payload
                .get("maxNewTokens")
                .and_then(Value::as_u64)
                .is_none_or(|value| value == 0)
            {
                max_new_tokens = request.max_new_tokens;
            }
            request.max_new_tokens = max_new_tokens;
            h3_expand = Some(H3Expand {
                request,
                reply: H3ExpandReply {
                    workflow: expand::Workflow::for_reference_count(references.len()),
                    aspect,
                    allowed_ratios: files.params().aspect_ratios.clone(),
                    model_id: dirs.model_id,
                    tier: dirs.tier,
                    weights_source: String::new(),
                    decode: Value::Null,
                    recovery: expand::Recovery::None,
                },
                block_draft: crate::block_draft::installed_block_draft(
                    &settings.data_dir,
                    dirs.model_id,
                    dirs.tier,
                ),
            });
            (String::new(), String::new())
        }
        RefineTask::Rewrite => {
            let guide = payload
                .get("guide")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let workflow = payload
                .get("workflow")
                .and_then(Value::as_str)
                .map(str::to_owned);
            (
                // sc-17162: an H3 target model swaps in the tailored Context-IR-shaped system
                // prompt; every other model keeps the generic medium-keyed rewrite rules.
                build_rewrite_system_prompt(
                    guide.as_deref(),
                    workflow.as_deref(),
                    target_model_id.as_deref(),
                ),
                original_prompt.clone(),
            )
        }
    };
    let exclusions: Vec<sceneworks_core::options::prompt_content::PromptExclusion> =
        serde_json::from_value(
            payload
                .get("promptExclusions")
                .cloned()
                .unwrap_or_else(|| json!([])),
        )
        .map_err(|error| {
            WorkerError::InvalidPayload(format!("Invalid prompt exclusions: {error}"))
        })?;
    let instruction = sceneworks_core::options::prompt_content::exclusion_instruction(&exclusions);
    if !instruction.is_empty() {
        system =
            sceneworks_core::options::prompt_content::select_content_sections(&system, &exclusions);
        user_message = if task == RefineTask::Rewrite {
            user_message
        } else {
            sceneworks_core::options::prompt_content::select_content_sections(
                &user_message,
                &exclusions,
            )
        };
        system.push_str("\n\n");
        system.push_str(&instruction);
        user_message = if task == RefineTask::Rewrite {
            format!("Rewrite the original prompt below, removing every excluded detail. The exclusions explicitly change the original request: do not preserve or paraphrase excluded details, even when they occur in pose or lighting descriptions. Return only the rewritten prompt.\n\nOriginal prompt:\n{user_message}\n\n{instruction}")
        } else {
            format!("{user_message}\n\n{instruction}")
        };
    }
    // The expansion runs the recipe's own reasoning mode (`enable_thinking` in its
    // `request_params.json`), which the engine put on the request.
    if let Some(expand) = &h3_expand {
        thinking_mode = expand.request.thinking;
    }
    let thinking_mode_name = match thinking_mode {
        gen_core::core_llm::ThinkingMode::Enabled => "enabled",
        gen_core::core_llm::ThinkingMode::Auto => "auto",
        gen_core::core_llm::ThinkingMode::Disabled => "disabled",
    };
    Ok(RefineRequest {
        prompt_exclusions: exclusions,
        task,
        original_prompt,
        image_refs,
        image_reference_count,
        qwen_rewriter,
        model,
        target_model_id,
        thinking_mode,
        thinking_mode_name,
        max_new_tokens,
        kv_compression,
        temperature,
        work_message,
        done_message,
        weights_dir,
        system,
        user_message,
        h3_expand,
        describer_block_draft,
        describer_load,
        floor_check,
        loop_admitted,
        describer_tier,
    })
}
