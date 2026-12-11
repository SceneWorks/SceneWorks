//! Private source and PNG attachments for on-demand, project-owned image analysis.
use crate::contracts::{JobSnapshot, JobStatus, JobType};
use crate::safe_path::{confine_under, Confinement};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const MODEL_ID: &str = "image_ai_detector_pair";
pub const DETECTOR_VERSION: &str = "frontier-detectra-2026-08-v2";
pub const INSTALL_MESSAGE: &str =
    "Install or repair AI Image Analysis in Model Manager → Utility Models, then try again.";

/// The shipped manifest owns both the install pins and the offline upstream digest ledger.
pub fn detector_weights() -> Option<&'static [crate::managed_file::ManagedFileIdentity; 2]> {
    use crate::managed_file::ManagedFileIdentity;
    static WEIGHTS: std::sync::OnceLock<Option<[ManagedFileIdentity; 2]>> =
        std::sync::OnceLock::new();
    WEIGHTS
        .get_or_init(|| {
            let rows = crate::builtin_manifests::builtin_model_entry(MODEL_ID)?
                .get("downloads")?
                .as_array()?;
            let [first, second] = rows.as_slice() else {
                return None;
            };
            if first.get("coRequisite").is_some()
                || second["componentId"] != "detectra"
                || second["coRequisite"] != true
            {
                return None;
            }
            Some([
                ManagedFileIdentity::from_download(first).ok()??,
                ManagedFileIdentity::from_download(second).ok()??,
            ])
        })
        .as_ref()
}

/// An analysis attempt may only read this exact CPU route and both publisher-verified files.
pub fn is_detector_route(
    route: &crate::model_artifacts::portable_binding::PortableRouteBinding,
) -> bool {
    use crate::model_artifacts::{portable_binding::PortableSourceIdentity, ArtifactMemberRole};
    let [model] = route.models.as_slice() else {
        return false;
    };
    let Some(weights) = detector_weights() else {
        return false;
    };
    if route.backend != "cpu"
        || route.platform != std::env::consts::OS
        || model.model_id != MODEL_ID
        || model.members.len() != weights.len()
    {
        return false;
    }
    let roles = [ArtifactMemberRole::Primary, ArtifactMemberRole::CoRequisite];
    weights.iter().zip(roles).all(|(weight, role)| {
        model.members.iter().any(|member| {
            let [file] = member.files.as_slice() else {
                return false;
            };
            let PortableSourceIdentity::Revision { identity } = &member.source else {
                return false;
            };
            member.role == role
                && identity.repository == weight.repo
                && identity.revision == weight.revision
                && identity.variant == "default"
                && file.relative_path == Path::new(&weight.file)
                && file.size_bytes == weight.bytes
                && file.sha256.strip_prefix("sha256:") == Some(weight.sha256.as_str())
        })
    })
}

pub const IMAGE_AI_ANALYSIS_CACHE_DIR: &str = "image-ai-analysis";
pub const INPUT_KEY: &str = "analysisInputId";
pub const ORIGINAL: &str = "original";
pub const DIGEST_KEY: &str = "analysisOriginalSha256";

/// A random per-submission nonce is scoped to the project and namespace. The client cannot
/// supply a queue job ID or cancel a job of a different kind through this route.
pub fn submission_job_id(project_id: &str, request_id: &str) -> io::Result<String> {
    let nonce = uuid::Uuid::parse_str(request_id)
        .map_err(|_| invalid("requestId must be a random UUIDv4"))?;
    if nonce.get_version_num() != 4 || nonce.get_variant() != uuid::Variant::RFC4122 {
        return Err(invalid("requestId must be a random UUIDv4"));
    }
    let digest = crate::hashing::sha256_bytes(
        format!("image_ai_analysis/{project_id}/{}", nonce.hyphenated()).as_bytes(),
    );
    Ok(format!("job_{}", &digest[..32]))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

pub fn cache_root(data_dir: &Path) -> io::Result<PathBuf> {
    let root = data_dir.canonicalize()?;
    let relative = Path::new("cache").join(IMAGE_AI_ANALYSIS_CACHE_DIR);
    let relative = relative
        .to_str()
        .ok_or_else(|| invalid("Invalid image analysis cache path"))?;
    let cache = confine_under(&root, relative, Confinement::SymlinkSafe)?;
    if cache != root.join("cache").join(IMAGE_AI_ANALYSIS_CACHE_DIR) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Invalid image analysis cache",
        ));
    }
    Ok(cache)
}

/// Create a new private directory with an already-random server-issued name; collisions fail.
pub fn private_directory(root: &Path, directory: &str) -> io::Result<tempfile::TempDir> {
    if !crate::ids::is_safe_id(directory) {
        return Err(invalid("Invalid image analysis directory"));
    }
    let mut builder = tempfile::Builder::new();
    builder.prefix(directory).rand_bytes(0);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        builder.permissions(fs::Permissions::from_mode(0o700));
    }
    builder.tempdir_in(root)
}

fn safe_token(token: &str) -> bool {
    token.len() == 32 && token.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn input_directory_name(token: &str) -> io::Result<String> {
    if !safe_token(token) {
        return Err(invalid("Invalid image analysis input"));
    }
    Ok(format!("upload-input-{token}"))
}

pub fn output_directory_name(job_id: &str) -> io::Result<String> {
    let token = job_id
        .strip_prefix("job_")
        .filter(|s| safe_token(s))
        .ok_or_else(|| invalid("Invalid image analysis job"))?;
    Ok(format!("upload-result-{token}"))
}

/// Reject links between two jobs' attachments even if both link targets stay under the cache.
fn attachment(root: &Path, directory: &str, leaf: &str) -> io::Result<PathBuf> {
    let canonical_root = root.canonicalize()?;
    let relative = format!("{directory}/{leaf}");
    let path = confine_under(&canonical_root, &relative, Confinement::SymlinkSafe)?;
    if path != canonical_root.join(directory).join(leaf) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Invalid image analysis attachment",
        ));
    }
    Ok(path)
}

/// Library selection and editor upload both snapshot their exact encoded bytes before enqueue.
/// A retry reads the same snapshot even when the asset has since changed or been deleted.
pub fn open_original(data_dir: &Path, job: &JobSnapshot, max_bytes: usize) -> io::Result<fs::File> {
    if job.job_type != JobType::ImageAiAnalysis || job.project_id.is_none() {
        return Err(invalid("Expected a project image analysis job"));
    }
    let token = job
        .payload
        .get(INPUT_KEY)
        .and_then(|v| v.as_str())
        .ok_or_else(|| invalid("Image analysis has no original"))?;
    let path = attachment(
        &cache_root(data_dir)?,
        &input_directory_name(token)?,
        ORIGINAL,
    )?;
    if !path.is_file() {
        return Err(invalid("Image analysis original is not a regular file"));
    }
    let file = fs::File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > max_bytes as u64 {
        return Err(invalid(
            "Image analysis original exceeds the supported size or is empty",
        ));
    }
    Ok(file)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Diagnostic {
    Base,
    Residual,
    Spectrum,
    Ela,
    Region,
}

impl Diagnostic {
    fn name(self) -> &'static str {
        match self {
            Self::Base => "base",
            Self::Residual => "residual",
            Self::Spectrum => "spectrum",
            Self::Ela => "ela",
            Self::Region => "region",
        }
    }

    pub fn path(self, data_dir: &Path, job_id: &str) -> io::Result<PathBuf> {
        attachment(
            &cache_root(data_dir)?,
            &output_directory_name(job_id)?,
            &format!("{}.png", self.name()),
        )
    }

    fn url(self, project_id: &str, job_id: &str) -> io::Result<String> {
        // Project identifiers and job identifiers occupy exactly one URL path segment each.
        if !crate::ids::is_safe_id(project_id) {
            return Err(invalid("Invalid image analysis project"));
        }
        output_directory_name(job_id)?;
        Ok(format!(
            "/api/v1/projects/{project_id}/ai-analysis/jobs/{job_id}/diagnostics/{}",
            self.name()
        ))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Interpretation {
    Strong,
    Low,
    Inconclusive,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Diagnostics {
    pub base: String,
    pub residual: String,
    pub spectrum: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ela: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
}

impl Diagnostics {
    pub fn for_job(
        project_id: &str,
        job_id: &str,
        jpeg: bool,
        has_region: bool,
    ) -> io::Result<Self> {
        let url = |kind: Diagnostic| kind.url(project_id, job_id);
        Ok(Self {
            base: url(Diagnostic::Base)?,
            residual: url(Diagnostic::Residual)?,
            spectrum: url(Diagnostic::Spectrum)?,
            ela: jpeg.then(|| url(Diagnostic::Ela)).transpose()?,
            region: has_region.then(|| url(Diagnostic::Region)).transpose()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AnalysisResult {
    pub score: f64,
    pub interpretation: Interpretation,
    pub detector_version: String,
    pub diagnostics: Diagnostics,
}

impl AnalysisResult {
    pub fn validate(&self, project_id: &str, job_id: &str) -> io::Result<()> {
        if !(0.0..=100.0).contains(&self.score) || self.detector_version.trim().is_empty() {
            return Err(invalid("Invalid image analysis score or detector version"));
        }
        let expected = Diagnostics::for_job(
            project_id,
            job_id,
            self.diagnostics.ela.is_some(),
            self.diagnostics.region.is_some(),
        )?;
        if self.diagnostics != expected {
            return Err(invalid("Image analysis references another attachment"));
        }
        Ok(())
    }
}

pub fn published_diagnostic(job: &JobSnapshot, project_id: &str, kind: Diagnostic) -> bool {
    if job.job_type != JobType::ImageAiAnalysis
        || job.status != JobStatus::Completed
        || job.project_id.as_deref() != Some(project_id)
    {
        return false;
    }
    let Ok(result) =
        serde_json::from_value::<AnalysisResult>(serde_json::Value::Object(job.result.clone()))
    else {
        return false;
    };
    result.validate(project_id, &job.id).is_ok()
        && match kind {
            Diagnostic::Ela => result.diagnostics.ela.is_some(),
            Diagnostic::Region => result.diagnostics.region.is_some(),
            _ => true,
        }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs_store::{CreateJob, DuplicateJob, JobsStore, RetryJob};
    use serde_json::json;

    #[test]
    fn canceled_upload_reservations_share_job_retention_and_stay_project_scoped() {
        let temp = tempfile::tempdir().unwrap();
        let store = JobsStore::new(temp.path().join("jobs.sqlite"));
        store.initialize().unwrap();
        let nonce = "c0fe168c-68a9-4652-8264-74bb7dc22534";
        let job = store
            .cancel_analysis_submission("project_a", nonce)
            .unwrap();
        let other = store
            .cancel_analysis_submission("project_b", nonce)
            .unwrap();
        assert_ne!(job.id, other.id);
        assert_eq!(job.status, JobStatus::Canceled);
        assert!(job.completed_at.is_some() && job.canceled_at.is_some());
        assert_eq!(
            store
                .cancel_analysis_submission("project_a", nonce)
                .unwrap()
                .id,
            job.id
        );
        assert!(store.image_analysis_attachments().unwrap().is_empty());
        assert_eq!(
            store
                .purge_terminal_jobs_completed_before("9999-01-01T00:00:00Z")
                .unwrap(),
            2
        );
        assert!(store.get_job(&job.id).is_err());
    }

    #[test]
    fn originals_survive_replay_and_attachments_belong_to_one_completed_job() {
        let temp = tempfile::tempdir().unwrap();
        let store = JobsStore::new(temp.path().join("jobs.sqlite"));
        store.initialize().unwrap();
        let root = cache_root(temp.path()).unwrap();
        fs::create_dir_all(&root).unwrap();
        let input = "12345678123456781234567812345678";
        let dir = private_directory(&root, &input_directory_name(input).unwrap()).unwrap();
        let original = b"original byte stream, including ancillary chunks";
        fs::write(dir.path().join(ORIGINAL), original).unwrap();
        let mut job = store
            .create_job(CreateJob {
                job_type: JobType::ImageAiAnalysis,
                project_id: Some("project_a".into()),
                project_name: None,
                payload: json!({INPUT_KEY:input}).as_object().unwrap().clone(),
                requested_gpu: "cpu".into(),
                source_job_id: None,
                duplicate_of_job_id: None,
                attempts: 1,
                initial_status: None,
                memory_warning: None,
            })
            .unwrap();
        let retry = store
            .retry_job(
                &job.id,
                RetryJob {
                    payload_changes: Default::default(),
                },
            )
            .unwrap();
        let duplicate = store
            .duplicate_job(
                &job.id,
                DuplicateJob {
                    payload_changes: Default::default(),
                    requested_gpu: None,
                },
            )
            .unwrap();
        for j in [&job, &retry, &duplicate] {
            let mut observed = Vec::new();
            let mut file = open_original(temp.path(), j, original.len()).unwrap();
            std::io::Read::read_to_end(&mut file, &mut observed).unwrap();
            assert_eq!(observed, original);
            assert!(open_original(temp.path(), j, original.len() - 1).is_err());
        }
        assert_eq!(store.image_analysis_attachments().unwrap().len(), 3);
        let result = AnalysisResult {
            score: 3.0,
            interpretation: Interpretation::Low,
            detector_version: "fixture".into(),
            diagnostics: Diagnostics::for_job("project_a", &job.id, false, true).unwrap(),
        };
        job.result = serde_json::to_value(&result)
            .unwrap()
            .as_object()
            .unwrap()
            .clone();
        assert!(!published_diagnostic(&job, "project_a", Diagnostic::Base));
        job.status = JobStatus::Completed;
        assert!(published_diagnostic(&job, "project_a", Diagnostic::Region));
        assert!(!published_diagnostic(&job, "project_a", Diagnostic::Ela));
        assert!(!published_diagnostic(&job, "project_b", Diagnostic::Base));
        job.result["diagnostics"]["base"] = json!("https://unrelated.invalid/image");
        assert!(!published_diagnostic(&job, "project_a", Diagnostic::Base));
        assert!(input_directory_name("../x").is_err());
        assert!(Diagnostic::Residual.path(temp.path(), "job_../x").is_err());
        assert!(Diagnostics::for_job("../project", &job.id, true, false).is_err());
        #[cfg(unix)]
        {
            let dst = dir.path().join(ORIGINAL);
            fs::remove_file(&dst).unwrap();
            let outside = temp.path().join("private-other");
            fs::write(&outside, original).unwrap();
            std::os::unix::fs::symlink(&outside, dst).unwrap();
            assert!(open_original(temp.path(), &retry, original.len()).is_err());
        }
    }
}
