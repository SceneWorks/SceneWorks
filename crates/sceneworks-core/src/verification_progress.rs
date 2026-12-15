//! Byte progress of model-file verification, shared by the worker (before it loads a job's frozen
//! files) and the API (while it verifies the files a new job binds, SW-7527): one load-progress
//! context per verification, one component name, and one message format.
use gen_core::{LoadActivity, LoadActivityContext, LoadActivityObserver, LoadActivityPhase};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

/// The component every verified model file is reported under, so progress reads
/// `Verifying model files — read / total`.
pub const MODEL_FILES_COMPONENT: &str = "model files";

/// The name each file being verified is shown under, by real path, while its verification runs.
/// Progress observes the real path the hash reads, which in a Hugging Face cache is a
/// content-addressed `blobs/<sha>` file, so the name a user knows is registered beside it. A count
/// keeps a name while any verification of that file is still running.
static FILE_LABELS: LazyLock<Mutex<HashMap<PathBuf, (String, usize)>>> =
    LazyLock::new(Mutex::default);

/// The registered names of one verification's files, removed when it ends (also on unwinding).
struct FileLabels(Vec<PathBuf>);

impl FileLabels {
    fn register(files: &[(PathBuf, u64, PathBuf)]) -> Self {
        let mut labels = FILE_LABELS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut keys = Vec::with_capacity(files.len());
        for (real, _, label) in files {
            let key = label_key(real);
            let label = display_label(real, label);
            // First name wins: two revisions sharing one blob share its bytes, so either name is
            // true until the last verification of that blob ends.
            labels.entry(key.clone()).or_insert((label, 0)).1 += 1;
            keys.push(key);
        }
        Self(keys)
    }
}

impl Drop for FileLabels {
    fn drop(&mut self) {
        let mut labels = FILE_LABELS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for key in &self.0 {
            if let Some((_, count)) = labels.get_mut(key) {
                *count -= 1;
                if *count == 0 {
                    labels.remove(key);
                }
            }
        }
    }
}

/// `relative` as a `/`-separated path within the model. A path that is not relative (a root or
/// drive prefix) shows only its file name, so no host directory reaches the line; with no name at
/// all, the file's own name.
fn display_label(real: &Path, relative: &Path) -> String {
    let rooted = relative.components().any(|part| {
        matches!(
            part,
            std::path::Component::RootDir | std::path::Component::Prefix(_)
        )
    });
    let parts = relative
        .components()
        .filter_map(|part| match part {
            std::path::Component::Normal(name) => Some(name.to_string_lossy()),
            _ => None,
        })
        .collect::<Vec<_>>();
    if rooted {
        if let Some(name) = parts.last() {
            return name.to_string();
        }
    }
    if parts.is_empty() {
        real.file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default()
    } else {
        parts.join("/")
    }
}

/// Load progress reports every file by its absolute path.
fn label_key(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

/// The name a user knows `file` by: the name registered for it by the verification reading it
/// (its path within the model), otherwise its own file name.
fn file_label(file: &Path) -> Option<String> {
    let registered = FILE_LABELS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(&label_key(file))
        .map(|(label, _)| label.clone());
    registered.or_else(|| file.file_name()?.to_str().map(str::to_owned))
}

/// Run `body` with a load-progress context that reports `Verifying model files — read / total`
/// over `files` (real path, size, and the path a user knows it by, relative to its model root),
/// so a long first verification is never silent. The files join the totals of the context
/// installed on this thread, so several batches verified under one context add up.
pub fn with_verification_progress<T>(
    files: &[(PathBuf, u64, PathBuf)],
    body: impl FnOnce(&LoadActivityContext) -> T,
) -> T {
    let progress = LoadActivityContext::capture().with_components(
        files
            .iter()
            .map(|(path, _, _)| (path.clone(), MODEL_FILES_COMPONENT.to_owned())),
    );
    progress.register_files(files.iter().map(|(path, size, _)| (path.clone(), *size)));
    let _labels = FileLabels::register(files);
    let _installed = progress.install();
    body(&progress)
}

/// Count a file whose verdict was reused (none of its bytes read here) as fully verified.
pub fn note_verified_without_reading(progress: &LoadActivityContext, real: &Path, size_bytes: u64) {
    let done = progress.file(LoadActivityPhase::Verifying, real, Some(size_bytes));
    done.update(size_bytes);
    done.finish();
}

/// One user-facing line for a load-progress observation, e.g.
/// `Verifying model files — 4.6 / 38.0 GB`.
pub fn load_activity_message(activity: Option<&LoadActivity>) -> String {
    let Some(activity) = activity else {
        return "Preparing model.".to_owned();
    };
    let verb = match activity.phase {
        LoadActivityPhase::Checking => {
            return match activity.total_files {
                Some(total) => {
                    format!("Checking model files ({}/{total}).", activity.files_checked)
                }
                None => "Checking model files.".to_owned(),
            };
        }
        LoadActivityPhase::Verifying => "Verifying",
        LoadActivityPhase::Loading => "Loading",
    };
    let mut component = activity.component.replace(['_', '-'], " ");
    if activity.component_total_bytes.is_none() {
        if let Some(file) = file_label(&activity.file) {
            if file != activity.component {
                component.push_str(&format!(" ({file})"));
            }
        }
    }
    let (read, total) = activity_bytes(activity);
    let bytes = total.map_or_else(
        || byte_count(read),
        |total| {
            let unit = byte_unit(total);
            format!(
                "{:.1} / {:.1} {}",
                read as f64 / unit.0,
                total as f64 / unit.0,
                unit.1
            )
        },
    );
    format!("{verb} {component} — {bytes}")
}

/// Bytes read and the known total: the component's when its file inventory was registered,
/// otherwise the current file's.
fn activity_bytes(activity: &LoadActivity) -> (u64, Option<u64>) {
    if activity.component_total_bytes.is_some() {
        (
            activity.component_bytes_read,
            activity.component_total_bytes,
        )
    } else {
        (activity.bytes_read, activity.total_bytes)
    }
}

fn byte_unit(bytes: u64) -> (f64, &'static str) {
    if bytes >= 1_000_000_000 {
        (1_000_000_000.0, "GB")
    } else if bytes >= 1_000_000 {
        (1_000_000.0, "MB")
    } else if bytes >= 1_000 {
        (1_000.0, "KB")
    } else {
        (1.0, "bytes")
    }
}

fn byte_count(bytes: u64) -> String {
    let (divisor, unit) = byte_unit(bytes);
    format!("{:.1} {unit}", bytes as f64 / divisor)
}

/// A verification progress observation: the fraction of the known bytes verified, and the line a
/// job shows for it (the shared message plus the file being read).
#[derive(Clone, Debug, PartialEq)]
pub struct VerificationProgress {
    pub fraction: f64,
    pub message: String,
}

impl VerificationProgress {
    /// `None` for anything but a verification observation.
    pub fn from_activity(activity: &LoadActivity) -> Option<Self> {
        if activity.phase != LoadActivityPhase::Verifying {
            return None;
        }
        let (read, total) = activity_bytes(activity);
        let fraction = match total {
            Some(total) if total > 0 => (read as f64 / total as f64).clamp(0.0, 1.0),
            _ => 0.0,
        };
        let mut message = load_activity_message(Some(activity));
        if activity.component_total_bytes.is_some() {
            if let Some(file) = file_label(&activity.file) {
                message.push_str(&format!(" ({file})"));
            }
        }
        Some(Self { fraction, message })
    }
}

/// A load-progress context that hands every verification observation to `observe`. Install it on
/// each thread that verifies files for one job ([`Self::install`]); every installation shares the
/// same totals. The reported fraction never decreases: a later batch of files joins the totals
/// after an earlier batch finished, and a file verified outside a batch reports its own bytes, so
/// the raw ratio can drop between two observations of one verification.
#[derive(Clone)]
pub struct VerificationProgressSink {
    context: LoadActivityContext,
}

impl VerificationProgressSink {
    pub fn new(observe: impl Fn(VerificationProgress) + Send + Sync + 'static) -> Self {
        let reported = std::sync::Mutex::new(0.0_f64);
        let installed = LoadActivityObserver::new(move |activity| {
            if let Some(mut progress) = activity
                .as_ref()
                .and_then(VerificationProgress::from_activity)
            {
                let mut reported = reported
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *reported = reported.max(progress.fraction);
                progress.fraction = *reported;
                observe(progress);
            }
        });
        let context = LoadActivityContext::capture();
        drop(installed);
        Self { context }
    }

    /// Report this thread's verification reads to the sink until the guard drops.
    pub fn install(&self) -> LoadActivityObserver {
        self.context.install()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn registered_files_report_one_total_and_the_file_being_read() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = VerificationProgressSink::new({
            let seen = seen.clone();
            move |progress| seen.lock().unwrap().push(progress)
        });
        let _installed = sink.install();
        let first = PathBuf::from("/models/a/model-1.safetensors");
        let second = PathBuf::from("/models/a/model-2.safetensors");
        with_verification_progress(
            &[
                (first.clone(), 3_000_000_000, "model-1.safetensors".into()),
                (second.clone(), 1_000_000_000, "model-2.safetensors".into()),
            ],
            |progress| {
                note_verified_without_reading(progress, &first, 3_000_000_000);
                let reading =
                    progress.file(LoadActivityPhase::Verifying, &second, Some(1_000_000_000));
                reading.update(500_000_000);
            },
        );
        let last = seen.lock().unwrap().last().cloned().expect("progress");
        assert_eq!(
            last.message,
            "Verifying model files — 3.5 / 4.0 GB (model-2.safetensors)"
        );
        assert!((last.fraction - 0.875).abs() < 1e-9, "{last:?}");
    }

    /// A Hugging Face snapshot file is a link to a content-addressed blob, and verification reads
    /// the blob: progress names the file by its path in the snapshot, never by the blob's digest,
    /// and the name is released when the verification ends (SW-7528).
    #[test]
    fn a_blob_is_named_by_its_path_in_the_model() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = VerificationProgressSink::new({
            let seen = seen.clone();
            move |progress| seen.lock().unwrap().push(progress)
        });
        let _installed = sink.install();
        let blob = PathBuf::from(format!(
            "/hf/models--owner--model/blobs/{}",
            "1b".repeat(32)
        ));
        with_verification_progress(
            &[(
                blob.clone(),
                2_000_000_000,
                PathBuf::from("transformer")
                    .join("diffusion_pytorch_model-00001-of-00004.safetensors"),
            )],
            |progress| {
                progress
                    .file(LoadActivityPhase::Verifying, &blob, Some(2_000_000_000))
                    .update(1_000_000_000);
            },
        );
        let last = seen.lock().unwrap().last().cloned().expect("progress");
        assert_eq!(
            last.message,
            "Verifying model files — 1.0 / 2.0 GB \
             (transformer/diffusion_pytorch_model-00001-of-00004.safetensors)"
        );
        assert_eq!(
            file_label(&blob),
            Some("1b".repeat(32)),
            "the name outlived its verification"
        );
        // A path that is not relative shows only its file name, so no host directory reaches the
        // line; no name at all falls back to the file's own.
        let absolute = PathBuf::from("/Users/someone/models/transformer/model.safetensors");
        assert_eq!(display_label(&blob, &absolute), "model.safetensors");
        assert_eq!(
            display_label(&blob, Path::new("transformer/model.safetensors")),
            "transformer/model.safetensors"
        );
        assert_eq!(display_label(&blob, Path::new("")), "1b".repeat(32));
    }

    /// A second batch of files joins the totals after the first finished, and a file verified
    /// outside any batch reports its own bytes: neither moves the reported fraction back.
    #[test]
    fn the_reported_fraction_never_decreases() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = VerificationProgressSink::new({
            let seen = seen.clone();
            move |progress: VerificationProgress| seen.lock().unwrap().push(progress.fraction)
        });
        let _installed = sink.install();
        let transformer = PathBuf::from("/models/a/transformer.safetensors");
        let encoder = PathBuf::from("/models/a/text_encoder.safetensors");
        let loose = PathBuf::from("/models/b/vae.safetensors");
        with_verification_progress(&[(transformer.clone(), 1_000, "t".into())], |progress| {
            note_verified_without_reading(progress, &transformer, 1_000);
        });
        with_verification_progress(&[(encoder.clone(), 3_000, "e".into())], |progress| {
            let reading = progress.file(LoadActivityPhase::Verifying, &encoder, Some(3_000));
            reading.update(1_500);
        });
        let context = LoadActivityContext::capture();
        let reading = context.file(LoadActivityPhase::Verifying, &loose, Some(4_000));
        reading.update(1_000);
        let seen = seen.lock().unwrap().clone();
        assert!(seen.contains(&1.0), "the first batch finished: {seen:?}");
        assert!(
            seen.windows(2).all(|pair| pair[1] >= pair[0]),
            "the fraction went back: {seen:?}"
        );
        assert!(seen.len() >= 3, "every observation is reported: {seen:?}");
    }

    #[test]
    fn unregistered_file_reports_its_own_bytes() {
        let activity = LoadActivity {
            phase: LoadActivityPhase::Verifying,
            component: "text_encoder".to_owned(),
            file: PathBuf::from("/m/text_encoder/model.safetensors"),
            bytes_read: 1_500_000,
            total_bytes: Some(3_000_000),
            component_bytes_read: 0,
            component_total_bytes: None,
            files_checked: 0,
            total_files: None,
        };
        let progress = VerificationProgress::from_activity(&activity).unwrap();
        assert_eq!(
            progress.message,
            "Verifying text encoder (model.safetensors) — 1.5 / 3.0 MB"
        );
        assert!((progress.fraction - 0.5).abs() < 1e-9);
        let loading = LoadActivity {
            phase: LoadActivityPhase::Loading,
            ..activity
        };
        assert_eq!(VerificationProgress::from_activity(&loading), None);
    }
}
