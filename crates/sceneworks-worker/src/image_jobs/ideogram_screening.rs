//! Ideogram 4.6 inference screening. Content and credentials stay out of job errors.

use super::ImageRequest;

#[cfg(native_lane)]
const AUTHORED_PROMPT_KEY: &str = "ideogram46AuthoredPrompt";
pub(super) fn required(request: &ImageRequest) -> bool {
    sceneworks_core::image_request::requires_ideogram_46_screening(
        &request.model,
        Some(&request.model_manifest_entry),
    )
}

#[cfg(any(native_lane, test))]
#[path = "ideogram_screening/hive.rs"]
mod hive;

#[cfg(native_lane)]
mod native {
    use super::{hive::*, ImageRequest, AUTHORED_PROMPT_KEY};
    use crate::generation_lane::staging::SharedAttemptStager;
    use crate::{
        ApiClient, CredentialScheme, JobSnapshot, Path, ProjectStore, Settings, Value, WorkerError,
        WorkerResult,
    };
    use gen_core::{CancelFlag, Image, PromptEnhancementSink};
    use image::{DynamicImage, ImageEncoder, ImageFormat};
    use sceneworks_core::hashing::sha256_bytes;
    use std::io::{Cursor, Read};
    use std::sync::Arc;

    const TEXT_SLOT: &str = "hive-text-moderation.invalid";
    const VISUAL_SLOT: &str = "hive-visual-moderation.invalid";
    const MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
    // A lossless 16 megapixel RGBA image plus PNG overhead fits within this bound.
    const MAX_STAGED_PNG_BYTES: usize = 128 * 1024 * 1024;

    #[derive(Clone)]
    pub(in crate::image_jobs) struct ScreenedInputs {
        pub(in crate::image_jobs) moderation: Arc<Screening>,
        pub(in crate::image_jobs) references: Arc<[Image]>,
    }

    pub(in crate::image_jobs) struct Screening {
        client: reqwest::Client,
        text_key: String,
        visual_key: String,
        runtime: tokio::runtime::Handle,
    }

    enum Subject {
        AuthoredPrompt,
        EffectivePrompt,
        Reference(usize),
        Output(usize),
    }

    impl std::fmt::Display for Subject {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            match self {
                Self::AuthoredPrompt => f.write_str("the authored prompt"),
                Self::EffectivePrompt => f.write_str("the effective prompt"),
                Self::Reference(index) => write!(f, "reference image {index}"),
                Self::Output(index) => write!(f, "generated image {index}"),
            }
        }
    }

    fn screening_failure(subject: &Subject, error: ScreeningError) -> WorkerError {
        WorkerError::InvalidPayload(format!("Ideogram 4.6 could not screen {subject}. {error}"))
    }

    async fn moderation_key(
        settings: &Settings,
        env: &str,
        slot: &str,
        purpose: &str,
    ) -> WorkerResult<String> {
        if let Ok(value) = std::env::var(env) {
            if !value.trim().is_empty() {
                return Ok(value.trim().to_owned());
            }
        }
        if let Some(credential) =
            crate::credentials_ipc::resolve_service_credential(settings, slot).await
        {
            if credential.scheme == CredentialScheme::Bearer {
                return Ok(credential.token);
            }
        }
        Err(WorkerError::InvalidPayload(format!(
            "Ideogram 4.6 requires a Hive {purpose} moderation credential. Add a Bearer service credential for {slot} in Settings or set {env} on the worker."
        )))
    }

    impl Screening {
        pub(in crate::image_jobs) async fn new(settings: &Settings) -> WorkerResult<Self> {
            let text_key = moderation_key(settings, TEXT_KEY_ENV, TEXT_SLOT, "text").await?;
            let visual_key =
                moderation_key(settings, VISUAL_KEY_ENV, VISUAL_SLOT, "visual").await?;
            let client = reqwest::Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .https_only(true)
                .connect_timeout(crate::downloads::HTTP_CONNECT_TIMEOUT)
                .build()
                .map_err(|_| {
                    WorkerError::InvalidPayload(ScreeningError::Unavailable.to_string())
                })?;
            Ok(Self {
                client,
                text_key,
                visual_key,
                runtime: tokio::runtime::Handle::current(),
            })
        }

        async fn assess(
            request: reqwest::RequestBuilder,
            kind: ModerationKind,
            subject: Subject,
        ) -> WorkerResult<()> {
            let mut response = request
                .send()
                .await
                .map_err(|_| screening_failure(&subject, ScreeningError::Unavailable))?;
            check_http_status(response.status().as_u16())
                .map_err(|error| screening_failure(&subject, error))?;
            let mut body = Vec::new();
            while let Some(chunk) = response
                .chunk()
                .await
                .map_err(|_| screening_failure(&subject, ScreeningError::Unavailable))?
            {
                if body.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
                    return Err(screening_failure(&subject, ScreeningError::InvalidResponse));
                }
                body.extend_from_slice(&chunk);
            }
            match evaluate(kind, &body).map_err(|error| screening_failure(&subject, error))? {
                Decision::Clear => Ok(()),
                Decision::Blocked => Err(WorkerError::InvalidPayload(format!(
                    "Hive rejected {subject} for Ideogram 4.6. Change the prompt or references before retrying."
                ))),
            }
        }

        async fn screen_text(&self, text: &str, subject: Subject) -> WorkerResult<()> {
            Self::assess(
                self.client
                    .post(TEXT_URL)
                    .bearer_auth(&self.text_key)
                    .timeout(TEXT_TIMEOUT)
                    .json(&TextRequest::new(text)),
                ModerationKind::Text,
                subject,
            )
            .await
        }

        // The fallible native prompt-enhancement hook must call this on the actual caption
        // before tokenization/sampling. A provenance/report sink cannot enforce that ordering.
        pub(in crate::image_jobs) async fn screen_effective_prompt(
            &self,
            text: &str,
        ) -> WorkerResult<()> {
            self.screen_text(text, Subject::EffectivePrompt).await
        }

        pub(in crate::image_jobs) fn guard_enhancement(
            self: &Arc<Self>,
            cancel: &CancelFlag,
            recording: PromptEnhancementSink,
        ) -> PromptEnhancementSink {
            let moderation = Arc::clone(self);
            let cancel = cancel.clone();
            PromptEnhancementSink::new_fallible(move |report| {
                if cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                moderation.runtime.block_on(async {
                    let request = moderation.screen_effective_prompt(&report.effective_prompt);
                    tokio::pin!(request);
                    loop {
                        tokio::select! {
                            result = &mut request => break result
                                .map_err(|error| gen_core::Error::Msg(error.to_string())),
                            _ = tokio::time::sleep(std::time::Duration::from_millis(250)) => {
                                if cancel.is_cancelled() {
                                    break Err(gen_core::Error::Canceled);
                                }
                            }
                        }
                    }
                })?;
                if cancel.is_cancelled() {
                    return Err(gen_core::Error::Canceled);
                }
                recording.emit(report)
            })
        }

        async fn screen_png(&self, png: Vec<u8>, subject: Subject) -> WorkerResult<()> {
            let media = reqwest::multipart::Part::bytes(png)
                .file_name(IMAGE_FILENAME)
                .mime_str(IMAGE_MIME)
                .map_err(|_| screening_failure(&subject, ScreeningError::Unavailable))?;
            Self::assess(
                self.client
                    .post(VISUAL_URL)
                    .bearer_auth(&self.visual_key)
                    .timeout(VISUAL_TIMEOUT)
                    .multipart(reqwest::multipart::Form::new().part(IMAGE_FIELD, media)),
                ModerationKind::Visual,
                subject,
            )
            .await
        }

        pub(in crate::image_jobs) async fn screen_inputs(
            &self,
            api: &ApiClient,
            settings: &Settings,
            job: &JobSnapshot,
            request: &ImageRequest,
            project_path: &Path,
        ) -> WorkerResult<Arc<[Image]>> {
            let references_to_screen = super::reference_ids(request)?;
            check_canceled(api, &job.id).await?;
            let mut screened = std::collections::HashSet::new();
            if let Some(original) = job.payload.get(AUTHORED_PROMPT_KEY).and_then(Value::as_str) {
                if !original.trim().is_empty() {
                    self.screen_text(original, Subject::AuthoredPrompt).await?;
                    screened.insert(original);
                }
            }
            if request.prompt.trim().is_empty()
                && request
                    .prompts
                    .iter()
                    .all(|prompt| prompt.trim().is_empty())
            {
                return Err(WorkerError::InvalidPayload(
                    "Ideogram 4.6 requires a prompt to screen.".to_owned(),
                ));
            }
            for prompt in std::iter::once(&request.prompt).chain(&request.prompts) {
                check_canceled(api, &job.id).await?;
                if !prompt.trim().is_empty() && screened.insert(prompt.as_str()) {
                    self.screen_text(
                        prompt,
                        if screened.len() == 1 {
                            Subject::AuthoredPrompt
                        } else {
                            Subject::EffectivePrompt
                        },
                    )
                    .await?;
                }
            }

            let store = ProjectStore::new(settings.data_dir.clone(), "worker");
            let sizes = references_to_screen
                .iter()
                .map(|id| {
                    let path = store
                        .resolve_asset_media_path(&request.project_id, id)
                        .map_err(|error| {
                            WorkerError::InvalidPayload(format!("Reference {id}: {error}"))
                        })?;
                    sceneworks_core::media_convert::raster_dimensions(&path).ok_or_else(|| {
                        WorkerError::InvalidPayload(format!(
                            "Cannot read dimensions of reference {id}"
                        ))
                    })
                })
                .collect::<WorkerResult<Vec<_>>>()?;
            sceneworks_core::image_request::ideogram46_geometry(
                (request.width, request.height),
                &sizes,
            )
            .map_err(|error| WorkerError::InvalidPayload(error.to_string()))?;

            let mut references = Vec::with_capacity(sizes.len());
            for (index, (id, size)) in references_to_screen.into_iter().zip(sizes).enumerate() {
                check_canceled(api, &job.id).await?;
                let data_dir = settings.data_dir.clone();
                let project_id = request.project_id.clone();
                let project_path = project_path.to_owned();
                let index = index + 1;
                let (reference, png) = crate::load_progress::spawn_blocking(move || {
                    let reference = crate::image_jobs::conditioning::load_reference_image(
                        &data_dir, &project_id, &id, &project_path,
                    ).map_err(|_| WorkerError::InvalidPayload(format!(
                        "Ideogram 4.6 could not read reference image {index}. Reselect the reference before retrying."
                    )))?;
                    if (reference.width, reference.height) != size {
                        return Err(WorkerError::InvalidPayload(format!(
                            "Ideogram 4.6 reference image {index} changed during preparation. Reselect it before retrying."
                        )));
                    }
                    let mut png = Vec::new();
                    image::codecs::png::PngEncoder::new(&mut png)
                        .write_image(&reference.pixels, reference.width, reference.height, image::ExtendedColorType::Rgb8)
                        .map_err(|_| screening_failure(&Subject::Reference(index), ScreeningError::InvalidResponse))?;
                    Ok::<_, WorkerError>((reference, png))
                })
                .await
                .map_err(|_| screening_failure(&Subject::Reference(index), ScreeningError::Unavailable))??;
                check_canceled(api, &job.id).await?;
                self.screen_png(png, Subject::Reference(index)).await?;
                references.push(reference);
            }
            check_canceled(api, &job.id).await?;
            Ok(references.into())
        }

        pub(in crate::image_jobs) async fn screen_staged_outputs(
            &self,
            api: &ApiClient,
            job_id: &str,
            stager: &SharedAttemptStager,
            assets: &[Value],
        ) -> WorkerResult<Vec<(String, String)>> {
            if assets.is_empty() {
                return Err(WorkerError::InvalidPayload(
                    "Ideogram 4.6 produced no staged images to screen.".to_owned(),
                ));
            }
            let mut screened = Vec::with_capacity(assets.len());
            for (index, asset) in assets.iter().enumerate() {
                check_canceled(api, job_id).await?;
                let index = index + 1;
                let asset_id = asset
                    .get("assetId")
                    .and_then(Value::as_str)
                    .filter(|id| !id.trim().is_empty())
                    .ok_or_else(|| {
                        screening_failure(&Subject::Output(index), ScreeningError::InvalidResponse)
                    })?;
                let path = stager
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .staged_media_path(asset)
                    .map_err(|_| {
                        screening_failure(&Subject::Output(index), ScreeningError::InvalidResponse)
                    })?;
                let (png, digest) = crate::load_progress::spawn_blocking(move || {
                    let subject = Subject::Output(index);
                    let invalid = |_| screening_failure(&subject, ScreeningError::InvalidResponse);
                    let mut bytes = Vec::new();
                    std::fs::File::open(path)
                        .map_err(invalid)?
                        .take((MAX_STAGED_PNG_BYTES + 1) as u64)
                        .read_to_end(&mut bytes)
                        .map_err(invalid)?;
                    if bytes.len() > MAX_STAGED_PNG_BYTES {
                        return Err(screening_failure(&subject, ScreeningError::InvalidResponse));
                    }
                    let image = image::load_from_memory_with_format(&bytes, ImageFormat::Png)
                        .map_err(|_| {
                            screening_failure(&subject, ScreeningError::InvalidResponse)
                        })?;
                    let digest = sha256_bytes(&bytes);
                    // The staged PNG can carry embedded workflow metadata. Only send its pixels.
                    Ok::<_, WorkerError>((encode_image(image, &subject)?, digest))
                })
                .await
                .map_err(|_| {
                    screening_failure(&Subject::Output(index), ScreeningError::Unavailable)
                })??;
                check_canceled(api, job_id).await?;
                self.screen_png(png, Subject::Output(index)).await?;
                screened.push((asset_id.to_owned(), digest));
            }
            check_canceled(api, job_id).await?;
            Ok(screened)
        }
    }

    fn encode_image(image: DynamicImage, subject: &Subject) -> WorkerResult<Vec<u8>> {
        let mut output = Cursor::new(Vec::new());
        image
            .write_to(&mut output, ImageFormat::Png)
            .map_err(|_| screening_failure(subject, ScreeningError::InvalidResponse))?;
        Ok(output.into_inner())
    }

    async fn check_canceled(api: &ApiClient, job_id: &str) -> WorkerResult<()> {
        if crate::progress::cancel_requested_peek(api, job_id).await {
            return Err(WorkerError::Canceled(
                "Ideogram 4.6 screening canceled.".to_owned(),
            ));
        }
        Ok(())
    }
}

#[cfg(native_lane)]
pub(super) use native::{ScreenedInputs, Screening};

/// The plural carrier owns ordinals, including deliberate repeated asset IDs. Image Editor also
/// sends its working image as sourceAssetId, so a first-slot mirror must not occupy a second slot.
#[cfg(any(native_lane, test))]
fn reference_ids(request: &ImageRequest) -> crate::WorkerResult<Vec<String>> {
    if request.mask_asset_id.is_some() {
        return Err(crate::WorkerError::InvalidPayload(
            "Ideogram 4.6 edits use instruction prompts and ordered reference images. Remove the mask before retrying.".to_owned(),
        ));
    }
    let mut scalar_ids = [
        request.source_asset_id.as_ref(),
        request.reference_asset_id.as_ref(),
    ]
    .into_iter()
    .flatten();
    // A mirrored scalar may coexist with the list. Conflicting carriers cannot be silently lost.
    let first = request
        .reference_asset_ids
        .first()
        .or_else(|| scalar_ids.next());
    if scalar_ids.any(|id| Some(id) != first) {
        return Err(crate::WorkerError::InvalidPayload(
            "Ideogram 4.6 received conflicting reference images. Supply one ordered reference list.".to_owned(),
        ));
    }
    Ok(if request.reference_asset_ids.is_empty() {
        first.cloned().into_iter().collect()
    } else {
        request.reference_asset_ids.clone()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request(payload: serde_json::Value) -> ImageRequest {
        ImageRequest::from_payload(payload.as_object().unwrap())
    }

    #[test]
    fn required_only_for_ideogram_46_and_bound_derivatives() {
        for payload in [
            json!({"model":"ideogram_4_6_dev"}),
            json!({"model":"derived", "modelManifestEntry":{"policyModel":"ideogram_4_6_dev"}}),
            json!({"model":"derived", "modelManifestEntry":{"family":"ideogram-4-6-dev"}}),
        ] {
            assert!(required(&request(payload)));
        }
        for model in ["ideogram_4", "ideogram_4_turbo", "flux3_klein"] {
            assert!(!required(&request(json!({"model":model}))));
        }
    }

    #[test]
    fn source_mirror_keeps_explicit_reference_ordinals() {
        let edit = request(json!({
            "model": "ideogram_4_6_dev",
            "sourceAssetId": "working",
            "referenceAssetIds": ["working", "extra", "extra"]
        }));
        assert_eq!(reference_ids(&edit).unwrap(), ["working", "extra", "extra"]);
        let single = request(json!({"sourceAssetId":"working", "model":"ideogram_4_6_dev"}));
        assert_eq!(reference_ids(&single).unwrap(), ["working"]);
    }

    #[test]
    fn unconsumed_mask_or_conflicting_reference_carriers_are_refused() {
        for payload in [
            json!({"maskAssetId":"unsupported-mask"}),
            json!({"sourceAssetId":"working", "referenceAssetIds":["different"]}),
            json!({"sourceAssetId":"working", "referenceAssetId":"different"}),
        ] {
            assert!(reference_ids(&request(payload)).is_err());
        }
    }
}
