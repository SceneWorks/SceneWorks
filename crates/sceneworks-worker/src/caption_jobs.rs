//! Native dataset captioning (epic 3550, sc-3556 MLX; epic 5095 sc-5098 candle).
//!
//! SceneWorks keeps the existing `training_caption` job contract and result shape,
//! but the in-process Rust worker can serve `captioner=joy_caption` through the
//! backend-neutral `crate::inference_runtime::load_captioner` seam: the macOS `mlx` worker via mlx-gen's
//! JoyCaption provider, and the Windows/CUDA candle worker via candle-gen-joycaption
//! (`--features backend-candle`). `cfg(target_os)` only decides which provider crate registers the
//! captioner; the job flow below is identical. Without either native provider the capability is not
//! advertised and captioning jobs remain queued.

use super::*;

#[cfg(native_lane)]
const JOY_CAPTION_MODEL: &str = "fancyfeast/llama-joycaption-beta-one-hf-llava";
#[cfg(native_lane)]
const CANCEL_MESSAGE: &str = "Training captioning canceled by user.";

// Coalesced per-step progress-post cadence (sc-11189, F-016 — the sc-8840 F-038 pattern the refine
// path already uses). The token callback publishes every decoded token into a latest-wins watch
// channel (never blocking decode); the job loop drains only the newest value on this tick, so a
// multi-image dataset emits a handful of `update_job` POSTs per second instead of hundreds of
// sequential per-token POSTs (which also throttled decode to API latency). 250 ms keeps the progress
// bar visibly smooth while bounding API load and decoupling decode speed from API latency.
#[cfg(native_lane)]
const PROGRESS_POST_INTERVAL: Duration = Duration::from_millis(250);

// epic 3720 (sc-3724): the backend-neutral captioner contract types come from `gen_core`; the
// selected runtime bundle explicitly includes its JoyCaption implementation.
#[cfg(all(test, native_lane))]
use gen_core::CAPTION_TRIGGER_WORD_CONFORMANCE;
#[cfg(native_lane)]
use gen_core::{
    apply_caption_trigger_words, CancelFlag, CaptionOptions, CaptionRequest, CaptionSampling,
    Captioner, Image, LoadSpec, Progress,
};
#[cfg(native_lane)]
use sceneworks_core::training::CaptionMode;

/// The JoyCaption prompt a `subjectOnly` caption job sends (epic 2123, sc-24829). It keeps the
/// caption to what changes between images of one character (clothing, expression, pose,
/// accessories) and leaves out the background and the fixed identity traits, so a character LoRA
/// binds that identity to the trigger words (still prepended after generation) instead of to
/// caption tokens.
#[cfg(native_lane)]
pub(crate) const SUBJECT_ONLY_CAPTION_PROMPT: &str = "Write a short caption that describes only \
the changeable parts of the main subject in this image: their clothing, facial expression, pose, \
and any accessories they wear or hold. Do not describe the background, setting, location, \
lighting, or camera. Do not describe fixed identity traits such as facial features or face \
shape, eye color, hair (color, length, or style), skin tone, ethnicity, age, or body type. Do not \
name the subject.";
#[cfg(native_lane)]
#[derive(Clone, Debug)]
struct CaptionItem {
    item_id: String,
    image_path: PathBuf,
    trigger_words: Vec<String>,
}

#[cfg(native_lane)]
#[derive(Clone, Debug)]
struct CaptionJobOptions {
    options: CaptionOptions,
    sampling: CaptionSampling,
}

/// The job's caption mode (sc-24829). An absent `mode` is `default` (jobs queued before modes
/// existed); an unrecognised one is refused rather than captioned as `default`.
#[cfg(native_lane)]
fn caption_job_mode(payload: &JsonObject) -> WorkerResult<CaptionMode> {
    match payload.get("mode") {
        None | Some(Value::Null) => Ok(CaptionMode::Default),
        Some(Value::String(mode)) => match mode.as_str() {
            "default" => Ok(CaptionMode::Default),
            "subjectOnly" => Ok(CaptionMode::SubjectOnly),
            "triggerOnly" => Ok(CaptionMode::TriggerOnly),
            other => Err(WorkerError::InvalidPayload(format!(
                "Unsupported training caption mode {other:?}; use default, subjectOnly, or triggerOnly."
            ))),
        },
        Some(other) => Err(WorkerError::InvalidPayload(format!(
            "Training caption mode must be a string, got {other}."
        ))),
    }
}

/// The Loop tier a training caption job loads, read from the payload as its handler reads it: the
/// SenseNova-Loop captioner on its own model, in any mode but `triggerOnly` (which loads nothing).
/// `None` for every other job, and for a payload the handler refuses anyway.
#[cfg(native_lane)]
#[allow(dead_code)]
pub(crate) fn loop_caption_tier(payload: &JsonObject) -> Option<&'static str> {
    use sceneworks_core::loop_utility;
    let captioner = payload.get("captioner").and_then(Value::as_str);
    let model = crate::payload::trimmed_string(payload.get("modelNameOrPath"));
    if captioner != Some(loop_utility::CAPTIONER)
        || model != Some(loop_utility::MODEL_REPO)
        || caption_job_mode(payload).ok()? == CaptionMode::TriggerOnly
    {
        return None;
    }
    crate::loop_utility::job_tier(payload).ok()
}

/// The prompt actually sent to the captioner for `mode`: the subject-only prompt for
/// `subjectOnly`, otherwise the caller's prompt override (empty means the provider renders its
/// type/length template, today's behaviour). `triggerOnly` never reaches a captioner.
#[cfg(native_lane)]
fn caption_prompt_for_mode(mode: &CaptionMode, options: &CaptionOptions) -> String {
    match mode {
        CaptionMode::SubjectOnly => SUBJECT_ONLY_CAPTION_PROMPT.to_owned(),
        _ => options.custom_prompt.clone(),
    }
}

/// One stored caption as the `/caption-sidecars` route takes it: auto-sourced, stamped with the
/// mode that produced it.
#[cfg(native_lane)]
fn caption_sidecar_item(
    item_id: &str,
    text: &str,
    trigger_words: &[String],
    mode: &CaptionMode,
) -> Value {
    json!({
        "itemId": item_id,
        "caption": {
            "text": text,
            "source": "auto",
            "triggerWords": trigger_words,
            "mode": mode,
        }
    })
}

#[cfg(native_lane)]
// The meaningful per-image result streamed on the bounded mpsc channel (sc-11189, F-016). Per-STEP
// token progress no longer rides this channel — it is coalesced through a latest-wins watch channel
// (see `run_training_caption_job`) — so only the finished caption for each image is sent here, one
// send per image, back-pressured by design.
#[derive(Debug)]
struct CaptionedItem {
    index: usize,
    item_id: String,
    text: String,
    trigger_words: Vec<String>,
}

#[cfg(native_lane)]
fn caption_destination(payload: &JsonObject) -> WorkerResult<(String, String)> {
    Ok((
        required_payload_string(payload, "projectId")?.to_owned(),
        required_payload_string(payload, "datasetId")?.to_owned(),
    ))
}

#[cfg(native_lane)]
pub(crate) async fn run_training_caption_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
) -> WorkerResult<()> {
    run_training_caption_job_using(api, settings, job, crate::inference_runtime::load_captioner)
        .await
}

/// [`run_training_caption_job`] with the captioner loader injected (sc-24829), so a test drives the
/// REAL job path against a stub [`Captioner`] and can prove a `triggerOnly` job never calls it.
#[cfg(native_lane)]
async fn run_training_caption_job_using(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    load_captioner: impl FnOnce(&str, &LoadSpec) -> gen_core::Result<Box<dyn Captioner>>
        + Send
        + 'static,
) -> WorkerResult<()> {
    use sceneworks_core::loop_utility;
    let captioner_id = job
        .payload
        .get("captioner")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !matches!(captioner_id, "joy_caption" | loop_utility::CAPTIONER) {
        return Err(WorkerError::InvalidPayload(
            "Unsupported training captioner for the native worker.".to_owned(),
        ));
    }

    // Validate the persistence destination before reserving the GPU or loading weights.
    // These fields used to be checked only after inference had completed, wasting a full
    // caption run for a request that could never save its results.
    let (project_id, dataset_id) = caption_destination(&job.payload)?;
    let items = caption_items(settings, &job.payload)?;
    if items.is_empty() {
        return Err(WorkerError::InvalidPayload(
            "Training caption job has no items to caption.".to_owned(),
        ));
    }
    let mode = caption_job_mode(&job.payload)?;
    if mode == CaptionMode::TriggerOnly {
        return run_trigger_only_caption_job(api, settings, job, &project_id, &dataset_id, &items)
            .await;
    }
    let options = caption_job_options(&job.payload);
    let model_name_or_path = crate::payload::trimmed_string(job.payload.get("modelNameOrPath"))
        .unwrap_or(JOY_CAPTION_MODEL)
        .to_owned();
    let loop_model = captioner_id == loop_utility::CAPTIONER;
    let (weights_dir, admitted_memory) = match (loop_model, model_name_or_path.as_str()) {
        (true, loop_utility::MODEL_REPO) => {
            crate::loop_utility::weights_dir_with_admission(settings, &job.job_type, &job.payload)
                .await?
        }
        (false, name) if name != loop_utility::MODEL_REPO => {
            let weights = resolve_caption_weights_dir(settings, name)?;
            let admitted = crate::batch_describe_jobs::admit_non_refusing_llm_vlm_job(
                settings,
                &job.job_type,
                &job.payload,
                "joycaption_beta_one",
                "joycaption_load",
                true,
            )
            .await;
            (weights, admitted)
        }
        _ => {
            return Err(WorkerError::InvalidPayload(
                "Training captioner and source model do not match.".to_owned(),
            ))
        }
    };
    if let Some(warning) = admitted_memory.warning.as_ref() {
        crate::progress::report_memory_warning(api, settings, &job.id, warning).await;
    }
    let admitted_composition = admitted_memory.composition;
    let loop_kv_compression = admitted_composition.kv_compression;
    let loop_allow_speculation = admitted_composition.allow_block_draft;
    let joy_layer_residency = admitted_composition.layer_residency;
    let admitted_plan = Some(admitted_memory.plan);
    let backend = backend_label(&settings.gpu_id);

    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        caption_progress(
            JobStatus::Preparing,
            ProgressStage::Preparing,
            0.04,
            "Preparing training caption job.",
            None,
            backend,
        ),
    )
    .await?;

    check_cancel(api, &job.id, CANCEL_MESSAGE).await?;
    update_job(
        api,
        &job.id,
        caption_progress(
            JobStatus::LoadingModel,
            ProgressStage::LoadingModel,
            0.08,
            crate::load_progress::PREPARING_MODEL,
            None,
            backend,
        ),
    )
    .await?;

    let cancel = CancelFlag::new();
    // Per-item captions ride a bounded mpsc (the meaningful per-image results — kept, one send per
    // image, back-pressured by design). Per-STEP token progress is coalesced through a latest-wins
    // **watch** channel instead of a POST per token (sc-11189, F-016 — the sc-8840 F-038 pattern the
    // refine path already uses): the callback publishes `(index, current, total)` non-blocking and
    // latest-wins (`send` never blocks decode and never drops the LATEST value), and the loop below
    // posts only the newest snapshot on a fixed tick. Decode is fully decoupled from API latency and
    // intermediate ticks are coalesced away.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<CaptionedItem>(64);
    let (progress_tx, progress_rx) = tokio::sync::watch::channel::<(usize, u32, u32)>((0, 0, 0));
    let blocking_cancel = cancel.clone();
    let load_cancel = cancel.clone();
    let blocking_items = items.clone();
    let blocking_options = options.clone();
    let blocking_backend = backend.to_owned();
    let load_backend = backend.to_ascii_uppercase();
    let blocking_mode = mode.clone();
    let job_id = job.id.clone();
    let engine = if loop_model {
        loop_utility::MODEL_REPO
    } else {
        JOY_CAPTION_MODEL
    };
    let run_captions = move |captioner: CaptionInvocation<'_>| -> WorkerResult<()> {
        emit_event(
            "caption_pipeline_load_complete",
            json!({ "jobId": job_id, "engine": engine }),
        );

        for (index, item) in blocking_items.into_iter().enumerate() {
            if blocking_cancel.is_cancelled() {
                return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
            }
            let image = load_caption_image(&item.image_path)?;
            let mut request = CaptionRequest {
                image,
                options: blocking_options.options.clone(),
                sampling: blocking_options.sampling,
                trigger_words: item.trigger_words.clone(),
                cancel: blocking_cancel.clone(),
                ..Default::default()
            };
            // The prompt that produced the caption is the mode's; the options' override field
            // mirrors it, as the gen-core contract asks (`custom_prompt` is `prompt`'s source).
            request.prompt = caption_prompt_for_mode(&blocking_mode, &request.options);
            request.options.custom_prompt = request.prompt.clone();
            // sc-24029: JoyCaption decodes up to 4096 tokens on the same mlx-llm KV cache, which
            // grows per token. Scoped to ONE item so each caption's terminal clear runs before the
            // next item's decode begins. MLX's freed-buffer cache is PROCESS-GLOBAL, not per-thread,
            // so that clear also discards buffers a concurrent image render had cached.
            //
            // KNOWN GAP (sc-24029): the interval bound is INERT here today. MLX JoyCaption's
            // `caption()` (inference `crates/media/mlx-gen/mlx-gen-joycaption/src/model.rs`) emits
            // exactly TWO `Progress::Step` events per item — `1/2` before `generate` and `2/2` after
            // it returns — so `note_event` is called twice per item and the 16-event interval is
            // never reached. This site therefore gets ONLY the terminal drop clear, and JoyCaption's
            // cache growth WITHIN one item is bounded by nothing but that end-of-item clear. Closing
            // the gap needs `mlx-gen-joycaption` to emit per-token progress from its own stream
            // callback — an inference-side change plus a pin bump, tracked and being done separately.
            // The wiring stays here so the bound starts working the moment that pin lands.
            let mut cache_bound = crate::mlx_decode_cache::DecodeCacheBound::mlx();
            let mut on_progress = |progress: Progress| {
                if let Progress::Step { current, total } = progress {
                    cache_bound.note_event();
                    // Publish the latest `(index, current, total)` token count into the coalescing
                    // watch channel the loop below reads. `send` is non-blocking and latest-wins —
                    // token decode is NEVER back-pressured by API latency (the F-016 fix). A send
                    // error means every receiver was dropped (the consumer loop returned early on a
                    // POST failure / 409): trip the engine flag so the captioner bails instead of
                    // running unheard (sc-8804, F-003 — the swallowed-closed-channel leak, preserved
                    // verbatim from the old bounded-channel behavior).
                    if progress_tx.send((index, current, total)).is_err() {
                        blocking_cancel.cancel();
                    }
                }
            };
            let output = captioner.caption(&request, &mut on_progress, &blocking_backend)?;
            if loop_model && output.trim().is_empty() {
                return Err(WorkerError::Engine(
                    "SenseNova-Loop-9B returned an empty caption.".to_owned(),
                ));
            }
            let text = apply_caption_trigger_words(&output, &item.trigger_words);
            tx.blocking_send(CaptionedItem {
                index,
                item_id: item.item_id,
                text,
                trigger_words: item.trigger_words,
            })
            .map_err(|_| WorkerError::Canceled(CANCEL_MESSAGE.to_owned()))?;
        }
        Ok(())
    };
    emit_event(
        "caption_pipeline_load_start",
        json!({ "jobId": job.id, "engine": engine }),
    );
    let blocking = if loop_model {
        // Loop loads as batch describe loads it, so a switch between the two reuses it (SW-F394).
        let (spec, requirements) =
            crate::loop_utility::load(&weights_dir, &settings.data_dir, &job.payload);
        let mut spec = crate::loop_utility::apply_composition(spec, &admitted_composition);
        spec.cancel = Some(load_cancel);
        crate::load_progress::spawn(crate::refine_model_cache::with_cached_refiner(
            spec,
            requirements,
            "SenseNova-Loop-9B caption model load failed",
            move |refiner| {
                run_captions(CaptionInvocation::Loop(
                    refiner,
                    loop_kv_compression,
                    loop_allow_speculation,
                ))
            },
        ))
    } else {
        crate::load_progress::spawn_blocking(move || {
            let captioner = load_captioner(
                JOY_CAPTION_MODEL,
                &crate::batch_describe_jobs::joycaption_load_spec(weights_dir, joy_layer_residency),
            )
            .map_err(|error| {
                crate::provider_error(error, |error| {
                    WorkerError::Engine(format!("JoyCaption {load_backend} load failed: {error}"))
                })
            })?;
            run_captions(CaptionInvocation::Joy(captioner.as_ref()))
        })
    };

    let mut supervisor = StreamSupervisor::new(
        cancel,
        blocking,
        progress_report_interval(settings),
        Some(PROGRESS_POST_INTERVAL),
    );
    let mut last_posted: Option<(usize, u32, u32)> = None;
    let mut captions = Vec::with_capacity(items.len());
    let handling: WorkerResult<()> = async {
        loop {
            match supervisor
                .next(api, settings, &job.id, Some(&mut rx))
                .await?
            {
                StreamSignal::Event(CaptionedItem {
                    index,
                    item_id,
                    text,
                    trigger_words,
                }) => {
                    captions.push(caption_sidecar_item(&item_id, &text, &trigger_words, &mode));
                    let progress = 0.12 + 0.76 * ((index + 1) as f64 / items.len() as f64);
                    update_job(
                        api,
                        &job.id,
                        caption_progress(
                            JobStatus::Running,
                            ProgressStage::Running,
                            progress,
                            &format!("Captioned image {} of {}.", index + 1, items.len()),
                            None,
                            backend,
                        ),
                    )
                    .await?;
                }
                StreamSignal::ProgressTick => {
                    // Coalesced per-step progress: post ONLY the latest `(index, current, total)`, and
                    // only if it moved since the last post (a stalled decode holds the same value between
                    // ticks → no redundant re-POST). Copy the `(usize, u32, u32)` out of the borrow first
                    // so the non-`Send` `watch::Ref` is not held across the `.await` (keeps the enclosing
                    // job future `Send` for rust-api's `tokio::spawn`).
                    let latest = *progress_rx.borrow();
                    if let Some((index, current, total)) =
                        next_caption_step_post(latest, last_posted)
                    {
                        update_job(
                            api,
                            &job.id,
                            caption_progress(
                                JobStatus::Running,
                                ProgressStage::Running,
                                caption_step_progress(index, current, total, items.len()),
                                &format!("Captioning image {} of {}.", index + 1, items.len()),
                                None,
                                backend,
                            ),
                        )
                        .await?;
                        last_posted = Some((index, current, total));
                    }
                }
                StreamSignal::CancelRequested => {}
                StreamSignal::Finished => break,
            }
        }
        Ok(())
    }
    .await;
    let (canceled, result) = supervisor.finish_stream(handling, &mut rx).await?;
    let result = result.map_err(|error| task_join_error("caption task join", error))?;
    if let Some(fatal) = crate::process_fault(&result) {
        return Err(fatal);
    }
    if canceled || matches!(&result, Err(WorkerError::Canceled(_))) {
        mark_job_canceled(api, &job.id, CANCEL_MESSAGE).await?;
        return Err(WorkerError::Canceled(CANCEL_MESSAGE.to_owned()));
    }
    result?;

    save_caption_results(
        api,
        job,
        CaptionSave {
            project_id: &project_id,
            dataset_id: &dataset_id,
            model_name_or_path: &model_name_or_path,
            mode: &mode,
            backend,
            admitted_plan: admitted_plan.as_ref(),
        },
        captions,
    )
    .await
}

#[cfg(native_lane)]
enum CaptionInvocation<'a> {
    Joy(&'a dyn Captioner),
    Loop(
        &'a dyn gen_core::core_llm::TextLlm,
        gen_core::core_llm::KvCompressionPolicy,
        bool,
    ),
}

#[cfg(native_lane)]
impl CaptionInvocation<'_> {
    fn caption(
        &self,
        request: &CaptionRequest,
        progress: &mut dyn FnMut(Progress),
        backend: &str,
    ) -> WorkerResult<String> {
        match self {
            Self::Joy(captioner) => captioner
                .caption(request, progress)
                .map(|output| output.text)
                .map_err(|error| {
                    crate::provider_error(error, |error| {
                        WorkerError::Engine(format!(
                            "JoyCaption {} generation failed: {error}",
                            backend.to_uppercase()
                        ))
                    })
                }),
            Self::Loop(refiner, kv_compression, allow_speculation) => loop_caption(
                *refiner,
                request,
                *kv_compression,
                *allow_speculation,
                progress,
            ),
        }
    }
}

#[cfg(native_lane)]
fn loop_caption(
    refiner: &dyn gen_core::core_llm::TextLlm,
    caption: &CaptionRequest,
    kv_compression: gen_core::core_llm::KvCompressionPolicy,
    allow_speculation: bool,
    progress: &mut dyn FnMut(Progress),
) -> WorkerResult<String> {
    use gen_core::core_llm::{
        Content, Message, Role, Sampling, Speculative, StreamEvent, TextLlmRequest, ThinkingMode,
    };
    let rgb = image::RgbImage::from_raw(
        caption.image.width,
        caption.image.height,
        caption.image.pixels.clone(),
    )
    .ok_or_else(|| WorkerError::InvalidPayload("Invalid caption image dimensions.".to_owned()))?;
    let image = crate::prompt_refine_jobs::vision_image_ref(image::DynamicImage::ImageRgb8(rgb))
        .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;
    let prompt = if caption.prompt.trim().is_empty() {
        let options = &caption.options;
        let length = options.caption_length.trim();
        let format = options.caption_type.trim();
        let mut prompt = format!("Caption this image. Style: {format}. Caption length: {length}.");
        if !options.name_input.trim().is_empty() {
            prompt.push_str(&format!(
                " Name the main subject {}.",
                options.name_input.trim()
            ));
        }
        for instruction in &options.extra_options {
            prompt.push(' ');
            prompt.push_str(instruction);
        }
        prompt
    } else {
        caption.prompt.clone()
    };
    let sampling = caption.sampling;
    let (speculative, speculative_verify) =
        crate::block_draft::request_speculation(Some(Speculative::Auto), None, allow_speculation);
    let request = TextLlmRequest {
        progress: Some(crate::load_progress::text_observer()),
        messages: vec![
            Message::system("Write only the requested caption. Ground it in the supplied image."),
            Message {
                role: Role::User,
                content: vec![Content::Image(image), Content::text(prompt)],
                thinking: None,
                tool_calls: Vec::new(),
            },
        ],
        sampling: Sampling {
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            repetition_penalty: sampling.repetition_penalty,
            repetition_context: sampling.repetition_context,
            ..Default::default()
        },
        max_new_tokens: sampling.max_new_tokens,
        seed: sampling.seed,
        cancel: caption.cancel.clone(),
        thinking: ThinkingMode::Disabled,
        speculative,
        speculative_verify,
        kv_compression,
        ..Default::default()
    };
    let output = crate::load_progress::generate_text(refiner, &request, &mut |event| {
        if let StreamEvent::Token { index, .. } = event {
            progress(Progress::Step {
                current: index as u32 + 1,
                total: sampling.max_new_tokens,
            });
        }
    })
    .map_err(|error| {
        if caption.cancel.is_cancelled() {
            WorkerError::Canceled(CANCEL_MESSAGE.to_owned())
        } else {
            crate::llm_admission_refusal("SenseNova-Loop-9B caption generation failed", &error)
                .unwrap_or_else(|| {
                    WorkerError::Engine(format!(
                        "SenseNova-Loop-9B caption generation failed: {error}"
                    ))
                })
        }
    })?;
    Ok(output.text.trim().to_owned())
}

/// Where and how a finished caption job's captions are saved.
#[cfg(native_lane)]
struct CaptionSave<'a> {
    project_id: &'a str,
    dataset_id: &'a str,
    model_name_or_path: &'a str,
    mode: &'a CaptionMode,
    backend: &'a str,
    admitted_plan: Option<&'a crate::admission::AdmittedPlan>,
}

/// POST the captions to the dataset's `/caption-sidecars` route and complete the job: the shared
/// tail of the captioner and trigger-only paths.
#[cfg(native_lane)]
async fn save_caption_results(
    api: &ApiClient,
    job: &JobSnapshot,
    save: CaptionSave<'_>,
    captions: Vec<Value>,
) -> WorkerResult<()> {
    let CaptionSave {
        project_id,
        dataset_id,
        model_name_or_path,
        mode,
        backend,
        admitted_plan,
    } = save;
    let captioned_count = captions.len();
    update_job(
        api,
        &job.id,
        caption_progress(
            JobStatus::Saving,
            ProgressStage::Saving,
            0.94,
            "Saving generated captions.",
            None,
            backend,
        ),
    )
    .await?;
    let sidecars: Value = api
        .post_json(
            &format!(
                "/api/v1/projects/{project_id}/training/datasets/{dataset_id}/caption-sidecars"
            ),
            &json!({ "items": captions }),
        )
        .await?;
    let mut result = caption_result(
        model_name_or_path,
        dataset_id,
        mode,
        &job.payload,
        captioned_count,
        sidecars,
    );
    if let Some(plan) = admitted_plan {
        sceneworks_core::admission::stamp_memory_decision(&mut result, plan);
    }
    update_job(
        api,
        &job.id,
        caption_progress(
            JobStatus::Completed,
            ProgressStage::Completed,
            1.0,
            &format!("Created captions for {captioned_count} training item(s)."),
            Some(result),
            backend,
        ),
    )
    .await?;
    Ok(())
}

/// A `triggerOnly` caption job (sc-24829): every image's caption is exactly its trigger words,
/// written without resolving weights or loading a captioner.
#[cfg(native_lane)]
async fn run_trigger_only_caption_job(
    api: &ApiClient,
    settings: &Settings,
    job: &JobSnapshot,
    project_id: &str,
    dataset_id: &str,
    items: &[CaptionItem],
) -> WorkerResult<()> {
    let mode = CaptionMode::TriggerOnly;
    let captions = trigger_only_captions(items, &mode)?;
    let backend = backend_label(&settings.gpu_id);
    heartbeat(api, settings, WorkerStatus::Busy, Some(&job.id)).await?;
    update_job(
        api,
        &job.id,
        caption_progress(
            JobStatus::Running,
            ProgressStage::Running,
            0.5,
            &format!(
                "Writing trigger-word captions for {} image(s).",
                items.len()
            ),
            None,
            backend,
        ),
    )
    .await?;
    check_cancel(api, &job.id, CANCEL_MESSAGE).await?;
    save_caption_results(
        api,
        job,
        CaptionSave {
            project_id,
            dataset_id,
            model_name_or_path: "",
            mode: &mode,
            backend,
            admitted_plan: None,
        },
        captions,
    )
    .await
}

/// The trigger-only sidecar items: each caption is the item's trigger words joined by the shared
/// gen-core trigger policy over an empty caption. An item with no trigger words would get an empty
/// caption, so it is refused (the API refuses the same job before queuing it).
#[cfg(native_lane)]
fn trigger_only_captions(items: &[CaptionItem], mode: &CaptionMode) -> WorkerResult<Vec<Value>> {
    items
        .iter()
        .map(|item| {
            let text = apply_caption_trigger_words("", &item.trigger_words);
            if text.is_empty() {
                return Err(WorkerError::InvalidPayload(format!(
                    "Caption item {} has no trigger words for a triggerOnly caption.",
                    item.item_id
                )));
            }
            Ok(caption_sidecar_item(
                &item.item_id,
                &text,
                &item.trigger_words,
                mode,
            ))
        })
        .collect()
}

#[cfg(not(native_lane))]
pub(crate) async fn run_training_caption_job(
    _api: &ApiClient,
    _settings: &Settings,
    _job: &JobSnapshot,
) -> WorkerResult<()> {
    Err(WorkerError::InvalidPayload(
        "The in-process JoyCaption worker needs the macOS MLX backend or the candle backend \
         (build with --features backend-candle); use the Python torch captioner on this platform."
            .to_owned(),
    ))
}

#[cfg(native_lane)]
fn caption_progress(
    status: JobStatus,
    stage: ProgressStage,
    progress: f64,
    message: &str,
    result: Option<JsonObject>,
    backend: &str,
) -> ProgressRequest {
    progress_payload_for_backend(status, stage, progress, message, result, backend)
}

#[cfg(native_lane)]
fn caption_result(
    model_name_or_path: &str,
    dataset_id: &str,
    mode: &CaptionMode,
    payload: &JsonObject,
    captioned_count: usize,
    sidecars: Value,
) -> JsonObject {
    let mut result = JsonObject::new();
    let captioner = payload
        .get("captioner")
        .and_then(Value::as_str)
        .unwrap_or("joy_caption");
    result.insert("captioner".to_owned(), json!(captioner));
    result.insert("mode".to_owned(), json!(mode));
    // A trigger-only job loads no model, so it names none.
    if !model_name_or_path.is_empty() {
        result.insert("modelNameOrPath".to_owned(), json!(model_name_or_path));
        if let Some(tier) = payload.get("variant") {
            result.insert("variant".to_owned(), tier.clone());
        }
    }
    result.insert("datasetId".to_owned(), json!(dataset_id));
    result.insert(
        "datasetVersion".to_owned(),
        sidecars
            .get("dataset")
            .and_then(|dataset| dataset.get("version"))
            .cloned()
            .unwrap_or(Value::Null),
    );
    result.insert("captionedItemCount".to_owned(), json!(captioned_count));
    result.insert(
        "sidecars".to_owned(),
        sidecars
            .get("sidecars")
            .cloned()
            .unwrap_or_else(|| json!([])),
    );
    result
}

#[cfg(native_lane)]
fn caption_items(settings: &Settings, payload: &JsonObject) -> WorkerResult<Vec<CaptionItem>> {
    parse_dataset_items(
        settings,
        payload,
        "Caption",
        DatasetItemPolicy::Strict,
        |item| {
            let trigger_words = item
                .object
                .get("triggerWords")
                .and_then(Value::as_array)
                .map(|values| {
                    values
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            Ok(CaptionItem {
                item_id: item.item_id.to_owned(),
                image_path: item.image_path()?,
                trigger_words,
            })
        },
    )
}

#[cfg(native_lane)]
fn caption_job_options(payload: &JsonObject) -> CaptionJobOptions {
    let options = payload
        .get("options")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    CaptionJobOptions {
        options: CaptionOptions {
            caption_type: option_string(&options, "captionType", "Descriptive"),
            caption_length: option_string(&options, "captionLength", "long"),
            extra_options: options
                .get("extraOptions")
                .and_then(Value::as_array)
                .map(|values| {
                    values
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect()
                })
                .unwrap_or_default(),
            name_input: option_string(&options, "nameInput", ""),
            custom_prompt: option_string(&options, "captionPrompt", ""),
            low_vram: options
                .get("lowVram")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        },
        sampling: CaptionSampling {
            temperature: value_f64(options.get("temperature").unwrap_or(&Value::Null), 0.6) as f32,
            top_p: value_f64(options.get("topP").unwrap_or(&Value::Null), 0.9) as f32,
            max_new_tokens: options
                .get("maxNewTokens")
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .unwrap_or(256),
            // sc-3963 engine knob: `None` keeps the per-call fresh seed (captions vary across
            // runs, the pre-bump behavior); an explicit `options.seed` reproduces a caption.
            seed: options.get("seed").and_then(Value::as_u64),
            // gen-core d8038beb (sc-7176 pin sync) exposed the JoyCaption repetition penalty that was
            // previously an internal engine constant. `..Default::default()` fills the new
            // `repetition_penalty` (1.05) + `repetition_context` (256) with the shipped values, so
            // captions stay byte-identical to the pre-bump behavior (and any future additive sampling
            // fields keep their engine defaults until the worker wires them).
            ..CaptionSampling::default()
        },
    }
}

#[cfg(native_lane)]
fn option_string(options: &JsonObject, key: &str, default: &str) -> String {
    options
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or(default)
        .to_owned()
}

#[cfg(native_lane)]
fn resolve_caption_weights_dir(
    settings: &Settings,
    model_name_or_path: &str,
) -> WorkerResult<PathBuf> {
    resolve_app_managed_model_dir(settings, model_name_or_path, "JoyCaption model path")
}

#[cfg(native_lane)]
fn load_caption_image(path: &Path) -> WorkerResult<Image> {
    let decoded = crate::image_decode::decode_image_any(path)
        .map_err(|error| {
            WorkerError::InvalidPayload(format!("caption image {}: {error}", path.display()))
        })?
        .to_rgb8();
    Ok(Image {
        width: decoded.width(),
        height: decoded.height(),
        pixels: decoded.into_raw(),
    })
}

/// The coalescing decision (sc-11189, F-016; mirrors `prompt_refine_jobs::next_progress_post`):
/// given the LATEST `(index, current, total)` token count from the watch channel and the value
/// already posted, return `Some(latest)` when it should be posted (it moved) or `None` when it is a
/// redundant repeat (a stalled decode holds the same value between ticks, so we don't re-POST
/// identical progress). Pure so the coalescing invariant — intermediate repeats dropped, every
/// distinct value posted exactly once — is unit-testable without an API or real weights (the caption
/// test module, like the whole caption path, is gated on the macOS/candle backends).
#[cfg(native_lane)]
fn next_caption_step_post(
    latest: (usize, u32, u32),
    last_posted: Option<(usize, u32, u32)>,
) -> Option<(usize, u32, u32)> {
    (last_posted != Some(latest)).then_some(latest)
}

#[cfg(native_lane)]
fn caption_step_progress(index: usize, current: u32, total: u32, item_count: usize) -> f64 {
    let item_count = item_count.max(1) as f64;
    let within = if total > 0 {
        (current as f64 / total as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (0.12 + 0.76 * ((index as f64 + within) / item_count)).min(0.9)
}

#[cfg(all(test, native_lane))]
mod tests {
    use super::*;

    fn test_settings(data_dir: &Path) -> Settings {
        Settings {
            api_url: "http://127.0.0.1".to_owned(),
            config_dir: data_dir.join("config"),
            worker_id: "test-worker".to_owned(),
            gpu_id: "gpu-0".to_owned(),
            huggingface_base_url: DEFAULT_HUGGINGFACE_BASE_URL.to_owned(),
            max_lora_url_bytes: DEFAULT_MAX_LORA_URL_BYTES,
            max_model_url_bytes: DEFAULT_MAX_MODEL_URL_BYTES,
            backend_mlx_enabled: true,
            ..crate::Settings::for_test(data_dir.to_path_buf())
        }
    }

    #[test]
    fn caption_job_options_preserve_training_surface() {
        let options = caption_job_options(&serde_json::Map::from_iter([(
            "options".to_owned(),
            json!({
                "captionType": "Straightforward",
                "captionLength": "40",
                "extraOptions": ["Mention lighting."],
                "nameInput": "Mira",
                "captionPrompt": "Use the custom prompt.",
                "temperature": 0.5,
                "topP": 0.8,
                "maxNewTokens": 128,
                "lowVram": true
            }),
        )]));
        assert_eq!(options.options.caption_type, "Straightforward");
        assert_eq!(options.options.caption_length, "40");
        assert_eq!(options.options.extra_options, vec!["Mention lighting."]);
        assert_eq!(options.options.name_input, "Mira");
        assert_eq!(options.options.custom_prompt, "Use the custom prompt.");
        assert!(options.options.low_vram);
        assert_eq!(options.sampling.temperature, 0.5);
        assert_eq!(options.sampling.top_p, 0.8);
        assert_eq!(options.sampling.max_new_tokens, 128);
    }

    #[test]
    fn caption_destination_rejects_missing_ids_before_inference() {
        let complete = serde_json::Map::from_iter([
            ("projectId".to_owned(), json!("project-1")),
            ("datasetId".to_owned(), json!("dataset-1")),
        ]);
        assert_eq!(
            caption_destination(&complete).expect("destination"),
            ("project-1".to_owned(), "dataset-1".to_owned())
        );
        assert!(caption_destination(&serde_json::Map::new()).is_err());
    }

    // ── sc-11189 (F-016): per-step token-progress coalescing (ported from the refine path) ────────

    // The coalescing decision: a value that MOVED is posted; a repeat of the last-posted value is
    // dropped (a stalled decode between ticks does not re-POST identical progress). Mirrors
    // `prompt_refine_jobs::next_progress_post_drops_repeats_and_emits_movement`, extended to the
    // `(index, current, total)` triple the caption path tracks (progress advances across images too).
    #[test]
    fn next_caption_step_post_drops_repeats_and_emits_movement() {
        // First observation (nothing posted yet) is always emitted.
        assert_eq!(next_caption_step_post((0, 5, 256), None), Some((0, 5, 256)));
        // An unchanged value after it was posted is a redundant repeat → dropped.
        assert_eq!(next_caption_step_post((0, 5, 256), Some((0, 5, 256))), None);
        // Token movement within the same image is emitted.
        assert_eq!(
            next_caption_step_post((0, 6, 256), Some((0, 5, 256))),
            Some((0, 6, 256))
        );
        // Advancing to the next image (index moved, token count reset) is emitted.
        assert_eq!(
            next_caption_step_post((1, 1, 256), Some((0, 6, 256))),
            Some((1, 1, 256))
        );
    }

    // The watch channel is latest-wins and non-blocking (the F-016 core): a fast token callback that
    // writes thousands of counts NEVER blocks decode, the consumer reading on a tick sees only the
    // newest value (intermediate ticks coalesced away), and the FINAL value is always readable after
    // the producer finishes — so the terminal per-image step progress can never be lost. Mirrors the
    // refine `watch_channel_coalesces_and_preserves_final_value` test.
    #[test]
    fn caption_step_watch_channel_coalesces_and_preserves_final_value() {
        let (tx, rx) = tokio::sync::watch::channel::<(usize, u32, u32)>((0, 0, 0));
        // Simulate the token callback for image 0: publish every token. `send` is non-blocking and
        // never drops the LATEST value, so a burst faster than any consumer cannot back-pressure it.
        for current in 1..=256u32 {
            tx.send((0, current, 256))
                .expect("receiver alive → send never errors");
        }
        // A consumer reading between bursts sees only the newest value, not each intermediate one.
        assert_eq!(*rx.borrow(), (0, 256, 256));

        // The final value survives the producer dropping (this image finished decoding).
        drop(tx);
        assert_eq!(*rx.borrow(), (0, 256, 256));

        // Feeding the resident value through the coalescing gate emits it once, then drops the repeat.
        let final_value = *rx.borrow();
        assert_eq!(
            next_caption_step_post(final_value, None),
            Some((0, 256, 256))
        );
        assert_eq!(next_caption_step_post(final_value, Some(final_value)), None);
    }

    // `send` signals a closed consumer (all receivers dropped): the token callback maps this to
    // tripping the engine cancel flag (sc-8804, F-003 — the captioner must not run unheard). Prove the
    // error surfaces when the receiver is gone, which is exactly the condition the callback keys on.
    #[test]
    fn caption_step_watch_send_errors_when_all_receivers_dropped() {
        let (tx, rx) = tokio::sync::watch::channel::<(usize, u32, u32)>((0, 0, 0));
        assert!(
            tx.send((0, 1, 256)).is_ok(),
            "send succeeds while a receiver lives"
        );
        drop(rx);
        assert!(
            tx.send((0, 2, 256)).is_err(),
            "send must error once every receiver is dropped (the consumer-gone signal)"
        );
    }

    #[test]
    fn caption_trigger_words_follow_gen_core_conformance_matrix() {
        for case in CAPTION_TRIGGER_WORD_CONFORMANCE {
            let triggers = case
                .trigger_words
                .iter()
                .map(|word| (*word).to_owned())
                .collect::<Vec<_>>();
            assert_eq!(
                apply_caption_trigger_words(case.caption, &triggers),
                case.expected
            );
        }
    }

    #[test]
    fn caption_items_require_ids_and_paths() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        let image_path = dataset_root.join("image.png");
        let payload = serde_json::Map::from_iter([
            (
                "datasetRoot".to_owned(),
                json!(dataset_root.display().to_string()),
            ),
            (
                "items".to_owned(),
                json!([{
                    "itemId": "item_1",
                    "imagePath": image_path.display().to_string(),
                    "triggerWords": ["miraStyle", ""]
                }]),
            ),
        ]);
        let items = caption_items(&settings, &payload).expect("items parse");
        assert_eq!(items[0].item_id, "item_1");
        // sc-9812: path confinement now canonicalizes the deepest existing ancestor
        // before re-appending the (not-yet-created) tail, so the resolved image path
        // is expressed via the canonical tempdir root (on macOS `/var` -> `/private/var`).
        let expected = dir
            .path()
            .canonicalize()
            .expect("tempdir canonicalizes")
            .join("datasets")
            .join("ds-1")
            .join("image.png");
        assert_eq!(items[0].image_path, expected);
        assert_eq!(items[0].trigger_words, vec!["miraStyle"]);
    }

    #[test]
    fn caption_items_reject_paths_outside_dataset_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        let settings = test_settings(dir.path());
        let dataset_root = dir.path().join("datasets").join("ds-1");
        let payload = serde_json::Map::from_iter([
            (
                "datasetRoot".to_owned(),
                json!(dataset_root.display().to_string()),
            ),
            (
                "items".to_owned(),
                json!([{
                    "itemId": "item_1",
                    "imagePath": dir.path().join("other.png").display().to_string()
                }]),
            ),
        ]);
        let error = caption_items(&settings, &payload).expect_err("unsafe image path rejected");
        assert!(
            error.to_string().contains("Caption item item_1 imagePath"),
            "{error}"
        );
    }

    #[test]
    fn subject_only_prompt_excludes_background_and_every_fixed_identity_trait() {
        for clause in [
            "background",
            "facial features or face shape",
            "eye color",
            "hair (color, length, or style)",
            "skin tone",
            "ethnicity",
            "age",
            "body type",
        ] {
            assert!(
                SUBJECT_ONLY_CAPTION_PROMPT.contains(clause),
                "subject-only prompt must exclude {clause:?}: {SUBJECT_ONLY_CAPTION_PROMPT}"
            );
        }
    }

    // ── sc-24829: subject-only and trigger-only caption modes, driven through the REAL job path ──

    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use axum::{
        extract::State,
        response::{IntoResponse, Response},
        routing::post,
        Json,
    };
    use gen_core::{CaptionCapabilities, CaptionOutput, CaptionerDescriptor};

    /// What the stub API saw: every progress POST and every `/caption-sidecars` body.
    #[derive(Clone, Default)]
    struct CaptionApi {
        progress: Arc<Mutex<Vec<Value>>>,
        sidecars: Arc<Mutex<Vec<Value>>>,
    }

    fn caption_job_value(job_id: &str, payload: Value) -> Value {
        json!({
            "id": job_id, "type": "training_caption", "status": "running",
            "projectId": null, "projectName": null, "payload": payload, "result": {},
            "requestedGpu": "auto", "assignedGpu": null, "workerId": "test-worker",
            "progress": 0.0, "stage": "queued", "message": "queued", "error": null,
            "etaSeconds": null, "elapsedSeconds": null, "attempts": 1,
            "sourceJobId": null, "duplicateOfJobId": null, "cancelRequested": false,
            "createdAt": "2026-10-04T00:00:00Z", "updatedAt": "2026-10-04T00:00:00Z",
            "startedAt": null, "completedAt": null, "canceledAt": null, "lastHeartbeatAt": null
        })
    }

    async fn spawn_caption_api() -> (String, CaptionApi) {
        async fn sidecars_route(
            State(state): State<CaptionApi>,
            Json(body): Json<Value>,
        ) -> Response {
            state.sidecars.lock().expect("sidecars lock").push(body);
            Json(json!({ "dataset": { "version": 2 }, "sidecars": [] })).into_response()
        }
        let state = CaptionApi::default();
        let app = crate::test_api_stub::routes(
            |_: &CaptionApi, id, _| caption_job_value(id, json!({})),
            |state, _, body| state.progress.lock().expect("progress lock").push(body),
            |_, _| json!({}),
        )
        .route(
            "/api/v1/projects/:project_id/training/datasets/:dataset_id/caption-sidecars",
            post(sidecars_route),
        )
        .with_state(state.clone());
        (crate::test_api_stub::serve(app).await, state)
    }

    /// A captioner that records the prompt of every request and answers a fixed caption.
    struct RecordingCaptioner {
        descriptor: CaptionerDescriptor,
        prompts: Arc<Mutex<Vec<String>>>,
    }

    impl Captioner for RecordingCaptioner {
        fn descriptor(&self) -> &CaptionerDescriptor {
            &self.descriptor
        }
        fn validate(&self, _req: &CaptionRequest) -> gen_core::Result<()> {
            Ok(())
        }
        fn caption(
            &self,
            req: &CaptionRequest,
            _on_progress: &mut dyn FnMut(Progress),
        ) -> gen_core::Result<CaptionOutput> {
            self.prompts
                .lock()
                .expect("prompts lock")
                .push(req.prompt.clone());
            Ok(CaptionOutput {
                text: "a red jacket".to_owned(),
                generated_tokens: None,
                finish_reason: None,
            })
        }
    }

    /// A data dir holding one dataset image and a JoyCaption weights dir the loader is pointed at.
    struct CaptionStage {
        _dir: tempfile::TempDir,
        settings: Settings,
        dataset_root: PathBuf,
        weights_dir: PathBuf,
    }

    fn caption_stage(api_url: String) -> CaptionStage {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut settings = test_settings(dir.path());
        settings.api_url = api_url;
        let dataset_root = dir.path().join("datasets").join("ds-1");
        std::fs::create_dir_all(&dataset_root).expect("dataset root");
        image::RgbImage::from_pixel(8, 8, image::Rgb([200, 40, 40]))
            .save(dataset_root.join("item_1.png"))
            .expect("dataset image writes");
        let weights_dir = dir.path().join("models").join("joycaption");
        std::fs::create_dir_all(&weights_dir).expect("weights dir");
        CaptionStage {
            _dir: dir,
            settings,
            dataset_root,
            weights_dir,
        }
    }

    fn caption_payload(stage: &CaptionStage, mode: Option<&str>, items: Value) -> Value {
        let mut payload = json!({
            "captioner": "joy_caption",
            "modelNameOrPath": stage.weights_dir.display().to_string(),
            "projectId": "project-1",
            "datasetId": "ds-1",
            "datasetRoot": stage.dataset_root.display().to_string(),
            "options": { "captionPrompt": "Describe everything you see." },
            "items": items,
        });
        if let Some(mode) = mode {
            payload["mode"] = json!(mode);
        }
        payload
    }

    fn one_item(stage: &CaptionStage) -> Value {
        json!([{
            "itemId": "item_1",
            "imagePath": stage.dataset_root.join("item_1.png").display().to_string(),
            "triggerWords": ["miraStyle"],
        }])
    }

    /// Run a caption job through the real path with a recording loader. Returns the job result,
    /// the prompts the captioner received, and whether the loader ran at all.
    async fn run_caption(
        api: &ApiClient,
        stage: &CaptionStage,
        payload: Value,
    ) -> (WorkerResult<()>, Vec<String>, bool) {
        let job: JobSnapshot =
            serde_json::from_value(caption_job_value("caption-job", payload)).expect("job");
        let prompts = Arc::new(Mutex::new(Vec::new()));
        let loaded = Arc::new(AtomicBool::new(false));
        let (loader_prompts, loader_flag) = (prompts.clone(), loaded.clone());
        let result = run_training_caption_job_using(api, &stage.settings, &job, move |_, _| {
            loader_flag.store(true, Ordering::SeqCst);
            Ok(Box::new(RecordingCaptioner {
                descriptor: CaptionerDescriptor {
                    id: "joy_caption",
                    family: "joycaption",
                    backend: "stub",
                    capabilities: CaptionCapabilities::default(),
                },
                prompts: loader_prompts,
            }) as Box<dyn Captioner>)
        })
        .await;
        let prompts = prompts.lock().expect("prompts lock").clone();
        (result, prompts, loaded.load(Ordering::SeqCst))
    }

    fn posted_captions(api: &CaptionApi) -> Vec<Value> {
        let sidecars = api.sidecars.lock().expect("sidecars lock");
        assert_eq!(sidecars.len(), 1, "exactly one caption-sidecars POST");
        sidecars[0]["items"].as_array().expect("items").clone()
    }

    fn completed_result(api: &CaptionApi) -> Value {
        api.progress
            .lock()
            .expect("progress lock")
            .iter()
            .find(|body| body["status"] == "completed")
            .expect("job completed")["result"]
            .clone()
    }

    #[tokio::test]
    async fn subject_only_mode_sends_the_subject_only_prompt_and_records_the_mode() {
        let (url, api_state) = spawn_caption_api().await;
        let stage = caption_stage(url);
        let api = ApiClient::new(&stage.settings);
        let payload = caption_payload(&stage, Some("subjectOnly"), one_item(&stage));
        let (result, prompts, loaded) = run_caption(&api, &stage, payload).await;
        result.expect("subject-only caption job succeeds");
        assert!(loaded, "subject-only captions run JoyCaption");
        // The captioner saw the subject-only prompt, not the caller's full-scene prompt.
        assert_eq!(prompts, vec![SUBJECT_ONLY_CAPTION_PROMPT.to_owned()]);
        let captions = posted_captions(&api_state);
        assert_eq!(captions.len(), 1);
        assert_eq!(captions[0]["itemId"], "item_1");
        assert_eq!(captions[0]["caption"]["mode"], "subjectOnly");
        assert_eq!(captions[0]["caption"]["source"], "auto");
        // Trigger words are still prepended to the generated caption.
        assert_eq!(captions[0]["caption"]["text"], "miraStyle, a red jacket");
        assert_eq!(completed_result(&api_state)["mode"], "subjectOnly");
    }

    #[tokio::test]
    async fn default_mode_keeps_the_callers_prompt_and_records_default() {
        let (url, api_state) = spawn_caption_api().await;
        let stage = caption_stage(url);
        let api = ApiClient::new(&stage.settings);
        // No `mode` at all: a job queued before modes existed is captioned exactly as before.
        let payload = caption_payload(&stage, None, one_item(&stage));
        let (result, prompts, loaded) = run_caption(&api, &stage, payload).await;
        result.expect("default caption job succeeds");
        assert!(loaded);
        assert_eq!(prompts, vec!["Describe everything you see.".to_owned()]);
        let captions = posted_captions(&api_state);
        assert_eq!(captions[0]["caption"]["mode"], "default");
        assert_eq!(captions[0]["caption"]["text"], "miraStyle, a red jacket");
    }

    #[tokio::test]
    async fn trigger_only_mode_writes_exactly_the_trigger_words_without_loading_the_captioner() {
        let (url, api_state) = spawn_caption_api().await;
        let stage = caption_stage(url);
        let api = ApiClient::new(&stage.settings);
        let mut payload = caption_payload(
            &stage,
            Some("triggerOnly"),
            json!([
                {
                    "itemId": "item_1",
                    "imagePath": stage.dataset_root.join("item_1.png").display().to_string(),
                    "triggerWords": ["miraStyle", "red coat"],
                },
                {
                    // No image on disk: trigger-only never opens the image either.
                    "itemId": "item_2",
                    "imagePath": stage.dataset_root.join("item_2.png").display().to_string(),
                    "triggerWords": ["miraStyle"],
                },
            ]),
        );
        // A model that is not installed: trigger-only must not resolve weights.
        payload["modelNameOrPath"] = json!("missing/joycaption-not-cached");
        let (result, prompts, loaded) = run_caption(&api, &stage, payload).await;
        result.expect("trigger-only caption job succeeds");
        assert!(!loaded, "trigger-only must never load the captioner");
        assert!(prompts.is_empty());
        let captions = posted_captions(&api_state);
        let texts: Vec<_> = captions
            .iter()
            .map(|item| {
                (
                    item["itemId"].as_str().unwrap().to_owned(),
                    item["caption"]["text"].as_str().unwrap().to_owned(),
                    item["caption"]["mode"].as_str().unwrap().to_owned(),
                )
            })
            .collect();
        assert_eq!(
            texts,
            vec![
                (
                    "item_1".to_owned(),
                    "miraStyle, red coat".to_owned(),
                    "triggerOnly".to_owned()
                ),
                (
                    "item_2".to_owned(),
                    "miraStyle".to_owned(),
                    "triggerOnly".to_owned()
                ),
            ]
        );
        let result = completed_result(&api_state);
        assert_eq!(result["mode"], "triggerOnly");
        assert!(result.get("modelNameOrPath").is_none(), "{result}");
    }

    #[tokio::test]
    async fn trigger_only_mode_refuses_an_image_without_trigger_words() {
        let (url, api_state) = spawn_caption_api().await;
        let stage = caption_stage(url);
        let api = ApiClient::new(&stage.settings);
        let payload = caption_payload(
            &stage,
            Some("triggerOnly"),
            json!([{
                "itemId": "item_1",
                "imagePath": stage.dataset_root.join("item_1.png").display().to_string(),
                "triggerWords": ["  "],
            }]),
        );
        let (result, _, loaded) = run_caption(&api, &stage, payload).await;
        let error = result.expect_err("an empty trigger-only caption is refused");
        assert!(error.to_string().contains("no trigger words"), "{error}");
        assert!(!loaded);
        assert!(
            api_state.sidecars.lock().unwrap().is_empty(),
            "nothing saved"
        );
    }

    #[tokio::test]
    async fn an_unknown_caption_mode_is_refused_before_loading() {
        let (url, api_state) = spawn_caption_api().await;
        let stage = caption_stage(url);
        let api = ApiClient::new(&stage.settings);
        let payload = caption_payload(&stage, Some("faceOnly"), one_item(&stage));
        let (result, _, loaded) = run_caption(&api, &stage, payload).await;
        let error = result.expect_err("unknown mode refused");
        assert!(matches!(error, WorkerError::InvalidPayload(_)), "{error}");
        assert!(error.to_string().contains("faceOnly"), "{error}");
        assert!(!loaded);
        assert!(api_state.sidecars.lock().unwrap().is_empty());
    }

    #[test]
    fn loop_caption_load_spec_selects_sequential_layer_residency_in_optimized_composition() {
        use crate::admission::utility::LlmVlmComposition;
        use gen_core::core_llm::{KvCompressionPolicy, LayerResidency, LoadSpec};

        let mut base = LoadSpec::dense("/hub/loop-q4");
        base.mtp_head_source = Some("/hub/loop-mtp".to_owned());

        let resident = crate::loop_utility::apply_composition(
            base.clone(),
            &LlmVlmComposition::resident(KvCompressionPolicy::Off),
        );
        assert_eq!(resident.layer_residency, LayerResidency::Resident);
        assert_eq!(resident.mtp_head_source.as_deref(), Some("/hub/loop-mtp"));

        let optimized =
            crate::loop_utility::apply_composition(base, &LlmVlmComposition::optimized(false));
        assert_eq!(optimized.layer_residency, LayerResidency::Sequential);
        assert_eq!(optimized.mtp_head_source, None);
    }

    /// SW-7428 (OPT-1): JoyCaption selects `OffloadPolicy::Sequential` under optimized
    /// composition (when budget is between optimized and resident anchors) and
    /// `OffloadPolicy::Resident` under resident composition.
    #[test]
    fn joycaption_load_spec_selects_sequential_offload_policy_in_optimized_composition() {
        use crate::admission::utility::{
            select_llm_vlm_admission, LlmVlmAdmissionInputs, LlmVlmComposition,
        };
        use crate::admission::{
            BudgetDomain, ComputedMinimum, EvidenceBasis, MemoryWarningPhase, MinimumJobKind,
            MinimumReserveRule,
        };
        use gen_core::core_llm::{KvCompressionPolicy, LayerResidency};
        use gen_core::OffloadPolicy;

        const GIB: u64 = 1024 * 1024 * 1024;
        let minimum = ComputedMinimum {
            job_kind: MinimumJobKind::LlmVlm,
            model_id: "joycaption_beta_one".to_owned(),
            backend: "mlx".to_owned(),
            tier: "default".to_owned(),
            domain: BudgetDomain::UnifiedMemory,
            minimum_bytes: 6 * GIB,
            basis: EvidenceBasis::Measured,
            source_anchor_id: Some("joycaption_beta_one:mlx:default:optimized".to_owned()),
            reserve_rule: MinimumReserveRule::BackendDefault,
            exact_replay_pinned: false,
            unpriced_overlay: false,
            optimized_strategy: gen_core::MemoryStrategy::StagedResidency,
            optimized_parameters: gen_core::MemoryStrategyParameters::default(),
        };

        let tight = select_llm_vlm_admission(LlmVlmAdmissionInputs {
            route_id: "joycaption_beta_one",
            stage_id: "joycaption_load",
            backend: "mlx",
            tier: "default",
            minimum: Some(&minimum),
            resident_peak_bytes: Some(16 * GIB),
            live_budget_bytes: Some(10 * GIB),
            implements_optimization: true,
            default_kv_compression: KvCompressionPolicy::Off,
            explicit_kv_off: false,
            legacy_refusal: None,
            warning_phase: MemoryWarningPhase::Run,
        })
        .expect("non-refusing JoyCaption admission");
        assert!(tight.composition.optimized);
        assert_eq!(
            tight.composition.layer_residency,
            LayerResidency::Sequential
        );
        let tight_spec = crate::batch_describe_jobs::joycaption_load_spec(
            PathBuf::from("/hub/joycaption"),
            tight.composition.layer_residency,
        );
        assert_eq!(tight_spec.offload_policy, OffloadPolicy::Sequential);

        let ample = select_llm_vlm_admission(LlmVlmAdmissionInputs {
            route_id: "joycaption_beta_one",
            stage_id: "joycaption_load",
            backend: "mlx",
            tier: "default",
            minimum: Some(&minimum),
            resident_peak_bytes: Some(16 * GIB),
            live_budget_bytes: Some(20 * GIB),
            implements_optimization: true,
            default_kv_compression: KvCompressionPolicy::Off,
            explicit_kv_off: false,
            legacy_refusal: None,
            warning_phase: MemoryWarningPhase::Run,
        })
        .expect("non-refusing JoyCaption resident admission");
        assert!(!ample.composition.optimized);
        assert_eq!(ample.composition.layer_residency, LayerResidency::Resident);
        let ample_spec = crate::batch_describe_jobs::joycaption_load_spec(
            PathBuf::from("/hub/joycaption"),
            ample.composition.layer_residency,
        );
        assert_eq!(ample_spec.offload_policy, OffloadPolicy::Resident);

        // Direct composition sanity checks matching Loop / StarVector.
        assert_eq!(
            crate::batch_describe_jobs::joycaption_load_spec(
                PathBuf::from("/hub/joycaption"),
                LlmVlmComposition::optimized(false).layer_residency,
            )
            .offload_policy,
            OffloadPolicy::Sequential
        );
        assert_eq!(
            crate::batch_describe_jobs::joycaption_load_spec(
                PathBuf::from("/hub/joycaption"),
                LlmVlmComposition::resident(KvCompressionPolicy::Off).layer_residency,
            )
            .offload_policy,
            OffloadPolicy::Resident
        );
    }

    /// SW-7430 (OPT-3 / E11): `loop_caption` threads `allow_block_draft` through
    /// `block_draft::request_speculation` so optimized composition drops speculation cleanly.
    #[test]
    fn loop_caption_drops_speculation_in_optimized_composition() {
        use gen_core::core_llm::{
            KvCompressionPolicy, Speculative, SpeculativeVerify, StreamEvent, TextLlm,
            TextLlmCapabilities, TextLlmDescriptor, TextLlmOutput, TextLlmRequest,
        };
        use std::sync::{Mutex, OnceLock};

        struct CapturingLoopLlm {
            seen: Mutex<Vec<(Option<Speculative>, SpeculativeVerify)>>,
        }

        impl TextLlm for CapturingLoopLlm {
            fn descriptor(&self) -> &TextLlmDescriptor {
                static DESC: OnceLock<TextLlmDescriptor> = OnceLock::new();
                DESC.get_or_init(|| TextLlmDescriptor {
                    id: "loop-stub".to_owned(),
                    family: "loop".to_owned(),
                    backend: "stub".to_owned(),
                    capabilities: TextLlmCapabilities::default(),
                })
            }

            fn validate(&self, _req: &TextLlmRequest) -> gen_core::core_llm::Result<()> {
                Ok(())
            }

            fn generate(
                &self,
                req: &TextLlmRequest,
                _on_event: &mut dyn FnMut(StreamEvent),
            ) -> gen_core::core_llm::Result<TextLlmOutput> {
                self.seen
                    .lock()
                    .unwrap()
                    .push((req.speculative, req.speculative_verify));
                Ok(TextLlmOutput {
                    text: "a red jacket".to_owned(),
                    ..Default::default()
                })
            }
        }

        let llm = CapturingLoopLlm {
            seen: Mutex::new(Vec::new()),
        };
        let caption_req = CaptionRequest {
            image: Image {
                width: 2,
                height: 2,
                pixels: vec![128; 2 * 2 * 3],
            },
            prompt: "Caption this image.".to_owned(),
            ..Default::default()
        };
        let mut noop = |_: Progress| {};

        let resident_out = loop_caption(
            &llm,
            &caption_req,
            KvCompressionPolicy::Off,
            true,
            &mut noop,
        )
        .expect("resident loop caption");
        assert_eq!(resident_out, "a red jacket");

        let optimized_out = loop_caption(
            &llm,
            &caption_req,
            KvCompressionPolicy::Qualified,
            false,
            &mut noop,
        )
        .expect("optimized loop caption");
        assert_eq!(optimized_out, "a red jacket");

        assert_eq!(
            *llm.seen.lock().unwrap(),
            vec![
                (Some(Speculative::Auto), SpeculativeVerify::Linear),
                (Some(Speculative::Off), SpeculativeVerify::Linear),
            ],
            "resident keeps Speculative::Auto, optimized drops to Speculative::Off + Linear"
        );
    }
}
