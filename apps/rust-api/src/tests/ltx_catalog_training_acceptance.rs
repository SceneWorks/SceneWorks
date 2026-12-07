//! SW-7458. One real catalog-to-training retry on an explicitly dispatched native runner.
use super::*;
use sceneworks_core::model_artifacts::{
    portable_binding::{resolve_pinned_hf_files, PortableRouteBinding, PortableSourceIdentity},
    ArtifactMemberRole,
};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};

pub(super) const CASE: &str = "ltx25_catalog_training";
const TARGET: &str = "ltx_2_5_video_lora";
const MODEL: &str = "ltx_2_5";
const WORKFLOW: &str = "t2v_lora";
const AUDIO_COMPONENT: &str = "ltx25_clip_audio_encoder";
const AUDIO_SHA: &str = "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5";
const STEPS: u64 = 200;
const RANK: u64 = 4;
const PREPARED_FIRST: &str = "Prepared clip 1 of 3.";
const REUSED_FIRST: &str = "Reused prepared clip 1 of 3.";
const FIXTURES: [(&str, &str, &str, &str, &str); 3] = [
    (
        "one.mp4",
        "red",
        "24+180*t",
        "440",
        "A red square moves right across a dark field.",
    ),
    (
        "two.mp4",
        "blue",
        "180-180*t",
        "525",
        "A blue square moves left across a dark field.",
    ),
    (
        "three.mp4",
        "green",
        "45+110*t",
        "600",
        "A green square moves right across a dark field.",
    ),
];

async fn fixture(path: &Path, color: &str, x: &str, pitch: &str) -> Result<()> {
    let foreground = format!("color={color}:s=64x64:r=24:d=0.5");
    let filter = format!("[0:v][1:v]overlay=x='{x}':y=64:eval=frame:shortest=1[out]");
    let stereo = format!("aevalsrc=0.22*sin(2*PI*{pitch}*t)|0.19*sin(2*PI*710*t):s=48000:d=0.5");
    let encoded =
        tokio::process::Command::new(sceneworks_core::media_process::ffmpeg_program("ffmpeg"))
            .args([
                "-v",
                "error",
                "-nostdin",
                "-filter_complex_threads",
                "1",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x181b23:s=256x192:r=24:d=0.5",
                "-f",
                "lavfi",
                "-i",
                &foreground,
                "-f",
                "lavfi",
                "-i",
                &stereo,
                "-filter_complex",
                &filter,
                "-map",
                "[out]",
                "-map",
                "2:a:0",
                "-c:v",
                "mpeg4",
                "-g",
                "1",
                "-threads",
                "1",
                "-q:v",
                "2",
                "-c:a",
                "aac",
                "-ac",
                "2",
                "-ar",
                "48000",
            ])
            .arg(path)
            .output()
            .await
            .map_err(|error| error.to_string())?;
    require(
        encoded.status.success(),
        format!(
            "fixture encoder: {}",
            String::from_utf8_lossy(&encoded.stderr)
        ),
    )
}

async fn require_saved_stereo(path: &Path) -> Result<()> {
    let audio =
        tokio::process::Command::new(sceneworks_core::media_process::ffmpeg_program("ffmpeg"))
            .args(["-v", "error", "-nostdin", "-i"])
            .arg(path)
            .args([
                "-map", "0:a:0", "-t", "0.375", "-ac", "2", "-ar", "48000", "-f", "f32le", "pipe:1",
            ])
            .output()
            .await
            .map_err(|error| error.to_string())?;
    let mut peak = [0.0_f32; 2];
    let mut channels_differ = false;
    let (pairs, remainder) = audio.stdout.as_chunks::<8>();
    for pair in pairs {
        let left = f32::from_le_bytes(pair[..4].try_into().expect("four bytes"));
        let right = f32::from_le_bytes(pair[4..].try_into().expect("four bytes"));
        peak[0] = peak[0].max(left.abs());
        peak[1] = peak[1].max(right.abs());
        channels_differ |= (left - right).abs() > 0.05;
    }
    require(
        audio.status.success()
            && remainder.is_empty()
            && audio.stdout.len() >= 16_000 * 8
            && peak.into_iter().all(|value| value > 0.1)
            && channels_differ,
        format!(
            "saved MP4 lacks distinct non-silent stereo: {}",
            path.display()
        ),
    )
}

async fn catalog_dataset(
    api: &Api,
    state: &crate::AppState,
    root: &Path,
    project: &str,
) -> Result<Value> {
    let geometry = json!({"width":512,"height":512,"frames":9,"fps":24});
    let profile = json!({"target":"ltx25", "geometry":geometry, "trimEnd":true, "perSourceCap":1});
    let source = root.join("source-video");
    std::fs::create_dir(&source).map_err(|error| error.to_string())?;
    for (name, color, position, pitch, _) in FIXTURES {
        fixture(&source.join(name), color, position, pitch).await?;
    }
    let catalog = api.json("POST", "/api/v1/catalogs", json!({
        "name":"LTX-2.5 catalog training acceptance", "path":state.settings.data_dir.join("clip-catalog"),
        "sourceConfig":{"kind":"local_videos","paths":[source],"options":{}},
    })).await?;
    let catalog_route = format!("/api/v1/catalogs/{}", field(&catalog, "id")?);
    require_fixture_scan(api, state, &catalog_route, root, FIXTURES.len() as u64).await?;
    let page = api
        .json(
            "POST",
            &format!("{catalog_route}/curation/query"),
            json!({"limit":10}),
        )
        .await?;
    let records = page["items"].as_array().ok_or("missing catalog shots")?;
    require(
        records.len() == FIXTURES.len(),
        format!("expected one shot from each training fixture: {page}"),
    )?;
    for (name, _, _, _, caption) in FIXTURES {
        let record = records
            .iter()
            .find(|record| record["metadata"]["localSource"]["relativePath"] == name)
            .ok_or_else(|| format!("missing fixture shot {name}"))?;
        let route = format!("{catalog_route}/records/{}", field(record, "id")?);
        let hash = field(&record["metadata"]["acquisition"], "contentHash")?;
        api.json(
            "PUT",
            &format!("{route}/review"),
            json!({"decision":"include","expectedContentHash":hash}),
        )
        .await?;
        let saved = api
            .json(
                "PUT",
                &format!("{route}/video-caption"),
                json!({"text":caption,"expectedContentHash":hash}),
            )
            .await?;
        require(
            saved["manual"] == caption,
            format!("caption was not stored for {name}"),
        )?;
    }
    let preview = api
        .json(
            "POST",
            &format!("{catalog_route}/video-dataset/preview"),
            profile.clone(),
        )
        .await?;
    let rows = preview["rows"]
        .as_array()
        .ok_or("missing dataset preview rows")?;
    require(
        rows.len() == FIXTURES.len()
            && rows.iter().all(|row| {
                row["omission"].is_null()
                    && row["hasAudio"] == true
                    && row["outputRange"]["frameCount"] == 9
            }),
        format!("preview lost audio, range, or membership: {preview}"),
    )?;
    let built = api.json("POST", &format!("{catalog_route}/video-dataset/build"), json!({
        "projectId":project, "name":"Kept LTX-2.5 clips", "profile":profile, "fingerprint":preview["fingerprint"],
        "acknowledgeOmissions":false, "acknowledgeUncaptioned":false, "idempotencyKey":"ltx25-catalog-training-proof",
    })).await?;
    require(
        built["materializedCount"] == FIXTURES.len() && built["dataset"]["modality"] == "video",
        format!("wrong dataset: {built}"),
    )?;
    let dataset = built["dataset"].clone();
    let dataset_route = format!(
        "/api/v1/projects/{project}/training/datasets/{}",
        field(&dataset, "id")?
    );
    std::fs::rename(&source, root.join("source-offline")).map_err(|error| error.to_string())?;
    let reopened = api.json("GET", &dataset_route, Value::Null).await?;
    require(
        !source.exists() && reopened["items"] == dataset["items"],
        "dataset did not reopen with the source offline",
    )?;
    save(
        root,
        "catalog-selection.json",
        &json!({"preview":preview,"dataset":reopened,"sourceOffline":true}),
    )?;
    Ok(reopened)
}

async fn training_request(api: &Api, dataset: &Value) -> Result<Value> {
    let registry = api
        .json("GET", "/api/v1/training/targets", Value::Null)
        .await?;
    let target = registry["targets"]
        .as_array()
        .and_then(|entries| entries.iter().find(|entry| entry["id"] == TARGET))
        .ok_or("LTX-2.5 training target missing")?;
    let mut config = target["defaults"].clone();
    config["steps"] = json!(STEPS);
    config["rank"] = json!(RANK);
    config["alpha"] = json!(RANK);
    config["resolution"] = json!(512);
    config["batchSize"] = json!(1);
    config["gradientAccumulation"] = json!(1);
    config["saveEvery"] = json!(STEPS);
    config["seed"] = json!(1789);
    config["advanced"]["numFrames"] = json!(9);
    config["advanced"]["ltxWorkflow"] = json!(WORKFLOW);
    config["advanced"]["mixedPrecision"] = json!("f32");
    config["advanced"]["gradientCheckpointing"] = json!(false);
    config["advanced"]["samplePrompts"] = json!([]);
    Ok(
        json!({"targetId":TARGET,"datasetId":dataset["id"],"datasetVersion":dataset["version"],
        "config":config,"outputName":"LTX-2.5 Catalog LoRA","dryRun":false}),
    )
}

fn pinned_rows<'a>(entry: &'a Value, os: &str) -> Result<[&'a Value; 2]> {
    let rows = entry["downloads"]
        .as_array()
        .ok_or("missing LTX model rows")?;
    let platform_q4 = |row: &&Value| {
        row["variant"] == "q4"
            && row["platforms"]
                .as_array()
                .is_none_or(|platforms| platforms.iter().any(|platform| platform == os))
    };
    let primary = rows
        .iter()
        .filter(platform_q4)
        .find(|row| row["coRequisite"] != true)
        .ok_or("pinned LTX-2.5 q4 base missing")?;
    let audio = rows
        .iter()
        .filter(platform_q4)
        .find(|row| row["componentId"] == AUDIO_COMPONENT)
        .ok_or("pinned LTX-2.5 audio encoder missing")?;
    Ok([primary, audio])
}

pub(super) async fn publisher_metadata(root: &Path) -> Result<qwen4_describer::PublisherLedger> {
    let entry = model_entry(MODEL)?;
    let mut sources = BTreeMap::<_, Vec<String>>::new();
    for row in pinned_rows(&entry, std::env::consts::OS)? {
        let key = (
            field(row, "repo")?.to_owned(),
            field(row, "revision")?.to_owned(),
        );
        let selectors: Vec<String> =
            serde_json::from_value(row["files"].clone()).map_err(|error| error.to_string())?;
        sources.entry(key).or_default().extend(selectors);
    }
    let client = reqwest::Client::new();
    let mut ledger = qwen4_describer::PublisherLedger::new();
    for ((repo, revision), selectors) in sources {
        let files = resolve_pinned_hf_files(
            &client,
            "https://huggingface.co",
            None,
            &repo,
            &revision,
            &selectors,
        )
        .await
        .map_err(|error| format!("{repo}@{revision}: {error}"))?;
        ledger.insert((repo, revision), files);
    }
    let evidence: Vec<_> = ledger
        .iter()
        .map(|((repo, revision), files)| json!({"repo":repo,"revision":revision,"files":files}))
        .collect();
    save(root, "publisher-metadata-ltx25.json", &json!(evidence))?;
    Ok(ledger)
}

fn check_binding(route: &PortableRouteBinding, backend: &str) -> Result<()> {
    let os = std::env::consts::OS;
    require(
        route.platform == os && route.backend == backend,
        "worker did not claim the native LTX route",
    )?;
    let model = route
        .models
        .iter()
        .find(|model| model.model_id == MODEL && model.variant == "q4")
        .ok_or("worker binding lacks the LTX-2.5 q4 base")?;
    let entry = model_entry(MODEL)?;
    let [primary, audio] = pinned_rows(&entry, os)?;
    for (role, component, declaration) in [
        (ArtifactMemberRole::Primary, None, primary),
        (
            ArtifactMemberRole::RequiredComponent,
            Some(AUDIO_COMPONENT),
            audio,
        ),
    ] {
        let member = model
            .members
            .iter()
            .find(|member| {
                member.role == role
                    && (component.is_none() || member.component_id.as_deref() == component)
            })
            .ok_or_else(|| format!("bound LTX source missing: {component:?}"))?;
        let PortableSourceIdentity::Revision { identity } = &member.source else {
            return Err("expected pinned LTX revision".into());
        };
        require(
            declaration["repo"] == identity.repository
                && declaration["revision"] == identity.revision,
            "worker selected a different LTX snapshot",
        )?;
        if component.is_some() {
            require(
                member.files.len() == 1
                    && member.files[0].sha256.strip_prefix("sha256:") == Some(AUDIO_SHA)
                    && member.files[0]
                        .relative_path
                        .to_string_lossy()
                        .replace('\\', "/")
                        == declaration["files"][0].as_str().unwrap_or_default(),
                "worker binding lacks the full audio encoder artifact",
            )?;
        } else {
            for tree in ["dev", "distilled"] {
                let transformer = format!("{tree}/q4/transformer.safetensors");
                require(
                    member.files.iter().any(|file| {
                        file.relative_path.to_string_lossy().replace('\\', "/") == transformer
                    }),
                    format!("bound q4 installation lost its {tree} transformer"),
                )?;
            }
        }
    }
    Ok(())
}

async fn execute(
    api: &Api,
    worker: &TestWorkerSettings,
    root: &Path,
    job_id: &str,
    status: &str,
    tag: &str,
) -> Result<Value> {
    let backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    native::run_bound_acceptance_job(worker, job_id, |binding| {
        let route = binding.ok_or("no portable binding for LTX training")?;
        check_binding(route, backend)?;
        save(
            root,
            &format!("{tag}-binding.json"),
            &serde_json::to_value(route).map_err(|error| error.to_string())?,
        )
    })
    .await
    .map_err(|error| error.to_string())?;
    let job = api
        .json("GET", &format!("/api/v1/jobs/{job_id}"), Value::Null)
        .await?;
    save(root, &format!("{tag}-job.json"), &job)?;
    require(
        job["status"] == status,
        format!(
            "{tag}: expected {status}; got {} {} {}",
            job["status"], job["message"], job["error"]
        ),
    )?;
    Ok(job)
}

fn adapter_proof(path: &Path) -> Result<Value> {
    use sceneworks_core::safetensors::{
        file_is_structurally_valid, read_file_header, HeaderJsonPolicy, MAX_ADAPTER_HEADER_BYTES,
    };
    require(
        file_is_structurally_valid(path),
        "invalid trained safetensors",
    )?;
    let header = read_file_header(path, MAX_ADAPTER_HEADER_BYTES, HeaderJsonPolicy::Standard)
        .map_err(|error| error.to_string())?;
    let entries = header
        .value
        .as_object()
        .ok_or("missing adapter tensor header")?;
    let metadata = &header.value["__metadata__"];
    require(
        metadata["lora_rank"]
            .as_str()
            .and_then(|rank| rank.parse().ok())
            == Some(RANK)
            && metadata["lora_alpha"]
                .as_str()
                .and_then(|alpha| alpha.parse().ok())
                == Some(RANK as f32),
        "adapter lost its LTX-2.5 rank or alpha",
    )?;
    let mut file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mut pairs = 0;
    let mut nonzero_b = 0;
    for (key, a) in entries {
        let Some(stem) = key.strip_suffix(".lora_A.weight") else {
            continue;
        };
        let b = entries
            .get(&format!("{stem}.lora_B.weight"))
            .ok_or_else(|| format!("missing B factor for {stem}"))?;
        let a_shape = a["shape"].as_array().ok_or("missing A dimensions")?;
        let b_shape = b["shape"].as_array().ok_or("missing B dimensions")?;
        require(
            a_shape.len() == 2
                && b_shape.len() == 2
                && a_shape[0] == RANK
                && b_shape[1] == RANK
                && a_shape[1].as_u64().is_some_and(|v| v > 0)
                && b_shape[0].as_u64().is_some_and(|v| v > 0),
            format!("invalid A/B shapes: {stem}"),
        )?;
        let start = b["data_offsets"][0].as_u64().ok_or("invalid B start")?;
        let end = b["data_offsets"][1].as_u64().ok_or("invalid B end")?;
        let size = usize::try_from(end - start).map_err(|error| error.to_string())?;
        require(
            size <= 16 * 1024 * 1024,
            "B factor is larger than the expected rank-4 shape",
        )?;
        let mut bytes = vec![0; size];
        file.seek(SeekFrom::Start(header.data_start + start))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|error| error.to_string())?;
        let (stride, sign, exponent) = match b["dtype"].as_str() {
            Some("F32") => (4, 0x8000_0000, 0x7f80_0000),
            Some("BF16") => (2, 0x8000, 0x7f80),
            Some("F16") => (2, 0x8000, 0x7c00),
            _ => return Err("unexpected LoRA B precision".into()),
        };
        let mut updated = false;
        for element in bytes.chunks_exact(stride) {
            let mut bits = [0_u8; 4];
            bits[..stride].copy_from_slice(element);
            let bits = u32::from_le_bytes(bits);
            require(
                bits & exponent != exponent,
                format!("nonfinite B factor: {stem}"),
            )?;
            updated |= bits & !sign != 0;
        }
        pairs += 1;
        nonzero_b += usize::from(updated);
    }
    require(
        pairs > 0
            && nonzero_b > 0
            && pairs
                == entries
                    .keys()
                    .filter(|key| key.ends_with(".lora_B.weight"))
                    .count(),
        "adapter must have complete A/B pairs and at least one optimizer-updated B factor",
    )?;
    Ok(
        json!({"file":path.file_name(),"bytes":header.file_len,"pairs":pairs,"nonzeroB":nonzero_b,
        "sha256":super::super::moss_training_acceptance::file_sha(path)?}),
    )
}

pub(super) async fn exercise(
    api: &Api,
    state: &crate::AppState,
    worker: &TestWorkerSettings,
    ledger: &HttpLedger,
    root: &Path,
    project: &str,
    receipt: &mut Value,
) -> Result<()> {
    let device = field(&receipt["worker"], "gpuName")?.to_owned();
    let dataset = catalog_dataset(api, state, root, project).await?;
    let items = dataset["items"]
        .as_array()
        .ok_or("dataset lost its clips")?;
    require(
        items.len() == FIXTURES.len()
            && items
                .iter()
                .filter_map(|item| item["contentHash"].as_str())
                .collect::<BTreeSet<_>>()
                .len()
                == FIXTURES.len(),
        "produced clips must have distinct content",
    )?;
    let request = training_request(api, &dataset).await?;
    let submitted = api
        .json(
            "POST",
            &format!("/api/v1/projects/{project}/training/jobs"),
            request.clone(),
        )
        .await?;
    require(
        submitted["status"] == "queued",
        format!("normal LTX submit did not queue: {submitted}"),
    )?;
    let first_id = field(&submitted, "id")?;
    let private = state
        .jobs_store
        .get_job(first_id)
        .map_err(|error| error.to_string())?;
    let plan = private.payload.get("plan").ok_or("training plan missing")?;
    let base = Path::new(field(&plan["target"], "baseModelPath")?);
    require(
        base.ends_with(Path::new("dev").join("q4")),
        "server selected a base other than the installed Dev q4 tier",
    )?;
    let plan_items = plan["dataset"]["items"]
        .as_array()
        .ok_or("missing frozen plan items")?;
    require(
        plan_items.len() == items.len(),
        "the plan changed dataset membership",
    )?;
    for (saved, frozen) in items.iter().zip(plan_items) {
        let path = Path::new(field(frozen, "imagePath")?);
        let hash = super::super::moss_training_acceptance::file_sha(path)?;
        require(
            path.extension().is_some_and(|ext| ext == "mp4")
                && saved["contentHash"] == hash
                && saved["caption"]["text"] == frozen["caption"],
            "frozen plan changed the MP4 or caption",
        )?;
        require_saved_stereo(path).await?;
    }
    save(root, "training-request.json", &request)?;

    *ledger.cancel_after_post.lock().unwrap() = Some(CancelOnPost {
        route: format!("/api/v1/jobs/{first_id}/progress"),
        message: Some(PREPARED_FIRST),
        cancel_url: format!("{}/api/v1/jobs/{first_id}/cancel", api.url),
    });
    let canceled = execute(
        api,
        worker,
        root,
        first_id,
        "canceled",
        "canceled-preparation",
    )
    .await?;
    let first_messages = progress_messages(&ledger.rows.lock().unwrap(), first_id);
    require(
        ledger.cancel_after_post.lock().unwrap().is_none()
            && first_messages.iter().any(|msg| msg == PREPARED_FIRST)
            && !first_messages
                .iter()
                .any(|msg| msg == "Prepared clip 2 of 3." || msg.starts_with("Training step "))
            && canceled["result"]["loraId"].is_null(),
        "cancel did not stop after the first durable preparation and before optimization",
    )?;

    let retried = api
        .json(
            "POST",
            &format!("/api/v1/jobs/{first_id}/retry"),
            json!({"resume":false}),
        )
        .await?;
    let retry_id = field(&retried, "id")?;
    require(
        retry_id != first_id && retried["sourceJobId"] == first_id && retried["status"] == "queued",
        "normal retry did not queue the same run",
    )?;
    let completed = execute(api, worker, root, retry_id, "completed", "trained").await?;
    let result = &completed["result"];
    let retry_messages = progress_messages(&ledger.rows.lock().unwrap(), retry_id);
    // The completed result reports the exact step count. Progress delivery can coalesce
    // the last optimizer update with the adapter save, so look for an actual training update.
    let step_total = format!(" of {STEPS} (loss ");
    let reported_training_step = retry_messages.iter().any(|message| {
        message
            .strip_prefix("Training step ")
            .and_then(|message| message.split_once(&step_total))
            .and_then(|(step, _)| step.parse::<u64>().ok())
            .is_some_and(|step| (1..=STEPS).contains(&step))
    });
    let final_loss = result["finalLoss"]
        .as_f64()
        .filter(|loss| loss.is_finite())
        .ok_or("native trainer did not report finite loss")?;
    require(
        retry_messages.iter().any(|msg| msg == REUSED_FIRST)
            && reported_training_step
            && result["stepsCompleted"] == STEPS
            && result["backend"] == worker.gpu_id
            && result["trainingSamples"]
                .as_array()
                .is_none_or(Vec::is_empty)
            && completed["workerId"] == worker.worker_id,
        "missing device-bound optimizer or cache reuse progress",
    )?;
    let clips = result["ltxPreparedClips"]
        .as_array()
        .ok_or("clip provenance missing")?;
    require(
        clips.len() == items.len()
            && clips[0]["reused"] == true
            && clips[1..].iter().all(|clip| clip["reused"] == false),
        "retry did not reuse exactly the prepared first clip",
    )?;
    require(
        clips[0]["memoryAdmission"].is_null()
            && clips[1]["memoryAdmission"]["residentCreditBytes"] == 0
            && clips[2]["memoryAdmission"]["residentCreditBytes"].as_u64().is_some_and(|bytes| bytes > 0),
        "memory admission must skip the cache hit and credit only weights held from the preceding encode",
    )?;
    let encoder_backend = if cfg!(target_os = "macos") {
        "mlx"
    } else {
        "candle"
    };
    for clip in &clips[1..] {
        let admission = &clip["memoryAdmission"];
        let estimate = &admission["estimate"];
        require(
            admission["backend"] == encoder_backend
                && admission["requiredBytes"]
                    .as_u64()
                    .zip(admission["availableBytes"].as_u64())
                    .is_some_and(|(required, available)| required > 0 && required <= available)
                && estimate["estimatedBytes"]
                    .as_u64()
                    .zip(estimate["observedAnchorBytes"].as_u64())
                    .is_some_and(|(estimate, observed)| estimate >= observed && observed > 0)
                && estimate["evidenceUrl"].as_str().is_some_and(|url| {
                    url.starts_with("https://github.com/SceneWorks/inference/actions/runs/")
                }),
            "real encodes must cite their measured anchor and live device budget",
        )?;
    }
    for (clip, item) in clips.iter().zip(items) {
        let digest = |key| {
            clip[key].as_str().is_some_and(|value| {
                value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
            })
        };
        require(clip["itemId"] == item["id"] && clip["mediaSha256"] == item["contentHash"]
            && clip["caption"] == item["caption"]["text"] && clip["workflow"] == WORKFLOW
            && clip["geometry"] == json!({"width":512,"height":512,"frames":9,"fpsNumerator":24,"fpsDenominator":1})
            && clip["audioEncoderSha256"] == AUDIO_SHA
            && ["fingerprint", "bundleSha256", "videoEncoderSha256", "videoConfigSha256"].into_iter().all(digest),
            format!("clip receipt is not bound to the saved MP4, caption, encoders and workflow: {clip}"))?;
    }
    require(
        ["fingerprint", "bundleSha256"].into_iter().all(|field| {
            clips
                .iter()
                .filter_map(|clip| clip[field].as_str())
                .collect::<BTreeSet<_>>()
                .len()
                == FIXTURES.len()
        }),
        "distinct saved clips must have distinct prepared bundles",
    )?;

    let lora_id = field(result, "loraId")?;
    let library = api
        .json(
            "GET",
            &format!("/api/v1/loras?projectId={project}"),
            Value::Null,
        )
        .await?;
    let entry = library
        .as_array()
        .and_then(|entries| entries.iter().find(|entry| entry["id"] == lora_id))
        .ok_or("trained adapter missing from Library")?;
    let provenance = &entry["provenance"];
    require(
        entry["baseModel"] == MODEL
            && entry["networkType"] == "lora"
            && entry["source"]["provider"] == "training"
            && provenance["trainingJobId"] == retry_id
            && provenance["targetId"] == TARGET
            && provenance["datasetId"] == dataset["id"]
            && provenance["datasetVersion"] == dataset["version"]
            && provenance["configSnapshot"]["rank"] == RANK
            && provenance["configSnapshot"]["alpha"] == RANK
            && provenance["configSnapshot"]["steps"] == STEPS
            && provenance["configSnapshot"]["advanced"]["ltxWorkflow"] == WORKFLOW
            && provenance["ltxPreparedClips"] == result["ltxPreparedClips"],
        "Library provenance does not identify the completed native run",
    )?;
    let output = Path::new(field(result, "outputPath")?);
    let installed = Path::new(field(entry, "installedPath")?);
    let declared = entry["files"][0].as_str();
    let selected = if installed.is_dir() {
        sceneworks_core::lora_family::resolve_adapter_in_dir(installed, declared)
            .ok_or("Library adapter file missing")?
    } else {
        installed.to_path_buf()
    };
    require(
        selected.canonicalize().map_err(|error| error.to_string())?
            == output.canonicalize().map_err(|error| error.to_string())?,
        "Library did not register the final native adapter",
    )?;
    let adapter = adapter_proof(output)?;
    save(root, "trained-library-entry.json", entry)?;
    receipt["training"] = json!({"backend":if cfg!(target_os = "macos") { "mlx" } else { "cuda" },
        "device":device,"workerId":worker.worker_id,"canceledJobId":first_id,"jobId":retry_id,
        "stepsCompleted":STEPS,"finalLoss":final_loss,"loraId":lora_id,"clips":clips,"adapter":adapter});
    Ok(())
}
