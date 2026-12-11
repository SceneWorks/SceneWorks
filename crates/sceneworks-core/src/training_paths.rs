//! Pure host path confinement and training/conversion output-path helpers shared by
//! `sceneworks-rust-api` and `sceneworks-worker`.

use std::path::{Path, PathBuf};

pub const MODEL_CONVERSION_BACKUPS_DIR_NAME: &str = ".sceneworks-finalize-backups";

/// LTX-2.5 training tier subdirectory inside the platform snapshot (`dev/q4` by default, or
/// `dev/q8` under explicit QLoRA opt-in). Returns `None` for any unsupported tier.
pub fn ltx25_training_tier_subdirectory_for(tier: &str) -> Option<PathBuf> {
    match tier {
        "q4" | "q8" => Some(PathBuf::from("dev").join(tier)),
        _ => None,
    }
}

/// LTX-2.5 default training uses the undistilled Q4 bundle inside the platform snapshot.
pub fn ltx25_training_tier_subdirectory() -> PathBuf {
    ltx25_training_tier_subdirectory_for("q4").expect("q4 is a valid LTX-2.5 training tier")
}

pub fn safe_join(base: &Path, relative: &str) -> Result<PathBuf, String> {
    crate::safe_path::confine_under(base, relative, crate::safe_path::Confinement::Lexical)
        .map_err(|_| format!("Unsafe snapshot path: {relative}"))
}

pub fn safe_weight_filename(filename: &str, label: &str) -> Result<String, String> {
    let filename = filename.trim();
    if crate::safe_path::relative_normal_components(filename).is_ok()
        && !filename.contains('/')
        && !filename.contains('\\')
    {
        Ok(filename.to_owned())
    } else {
        Err(format!(
            "{label} must be a plain filename (no path separators or '..'): {filename}"
        ))
    }
}

pub fn normalize_absolute_path(path: &Path) -> Result<PathBuf, std::io::Error> {
    let mut output = if path.is_absolute() {
        PathBuf::new()
    } else {
        std::env::current_dir()?
    };
    for component in path.components() {
        match component {
            std::path::Component::Prefix(prefix) => output.push(prefix.as_os_str()),
            std::path::Component::RootDir => output.push(component.as_os_str()),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !output.pop() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("Unsafe absolute path: {}", path.display()),
                    ));
                }
            }
            std::path::Component::Normal(value) => output.push(value),
        }
    }
    Ok(output)
}

pub fn normalize_existing_or_absolute(path: &Path) -> Result<PathBuf, std::io::Error> {
    match std::fs::canonicalize(path) {
        Ok(canonical) => normalize_absolute_path(&canonical),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            normalize_nonexistent_via_ancestor(path)
        }
        Err(error) => Err(error),
    }
}

fn normalize_nonexistent_via_ancestor(path: &Path) -> Result<PathBuf, std::io::Error> {
    let absolute = normalize_absolute_path(path)?;
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut ancestor = absolute.as_path();
    loop {
        match std::fs::canonicalize(ancestor) {
            Ok(canonical) => {
                let mut resolved = canonical;
                for component in tail.iter().rev() {
                    resolved.push(component);
                }
                return normalize_absolute_path(&resolved);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match (ancestor.file_name(), ancestor.parent()) {
                    (Some(name), Some(parent)) => {
                        tail.push(name.to_owned());
                        ancestor = parent;
                    }
                    _ => return Ok(absolute),
                }
            }
            Err(error) => return Err(error),
        }
    }
}

pub fn ensure_path_under(path: PathBuf, roots: &[PathBuf], label: &str) -> Result<PathBuf, String> {
    if roots.iter().any(|root| path.starts_with(root)) {
        return Ok(path);
    }
    let allowed = roots
        .iter()
        .map(|root| root.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "{label} must be inside an app-managed directory ({allowed})."
    ))
}

/// Confine a training plan's `output.outputDir` under `<data_dir>/{loras,models,projects}`.
pub fn resolve_training_output_dir_under(
    data_dir_root: &Path,
    output_dir: &str,
    label: &str,
) -> Result<PathBuf, String> {
    let output_dir = output_dir.trim();
    if output_dir.is_empty() {
        return Err(format!("{label} is required."));
    }
    let data_dir = normalize_absolute_path(data_dir_root).map_err(|e| e.to_string())?;
    let canonical_data_dir =
        normalize_existing_or_absolute(data_dir_root).map_err(|e| e.to_string())?;
    let path = normalize_existing_or_absolute(Path::new(output_dir)).map_err(|e| e.to_string())?;
    let path = ensure_path_under(path, &[data_dir.clone(), canonical_data_dir], label)?;
    let mut allowed_roots = Vec::with_capacity(6);
    for sub in ["loras", "models", "projects"] {
        allowed_roots.push(data_dir.join(sub));
        allowed_roots.push(
            normalize_existing_or_absolute(&data_dir_root.join(sub)).map_err(|e| e.to_string())?,
        );
    }
    ensure_path_under(path, &allowed_roots, label)
}

/// The engine's checkpoint stem for an adapter `file_name` (`Path::file_stem`, e.g. `style` for
/// `style.safetensors`) — the prefix every resume bundle of that run carries.
pub fn training_resume_stem(file_name: &str) -> &str {
    Path::new(file_name)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("lora")
}

/// The step of a resume bundle of `stem`'s run — `{stem}-step{NNNNNN}.resume.safetensors`, or a Wan
/// MoE expert's `{stem}-{high,low}_noise-step{NNNNNN}.resume.safetensors` — or `None` for any other file.
pub fn training_resume_bundle_step(name: &str, stem: &str) -> Option<u32> {
    let rest = name.strip_prefix(stem)?;
    let rest = ["-step", "-high_noise-step", "-low_noise-step"]
        .iter()
        .find_map(|marker| rest.strip_prefix(marker))?;
    let digits = rest.strip_suffix(".resume.safetensors")?;
    (!digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()))
        .then(|| digits.parse().ok())
        .flatten()
}

/// The highest step of any resume bundle of `stem`'s run in `output_dir`, i.e. the checkpoint a
/// `resume: true` run continues from. `None` when the directory is absent or holds none (sc-25785).
pub fn latest_training_resume_step(output_dir: &Path, stem: &str) -> Option<u32> {
    latest_training_resume_bundle(output_dir, stem).map(|(_, step)| step)
}

/// The path and step of the resume bundle [`latest_training_resume_step`] names.
pub fn latest_training_resume_bundle(output_dir: &Path, stem: &str) -> Option<(PathBuf, u32)> {
    std::fs::read_dir(output_dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let step = training_resume_bundle_step(entry.file_name().to_str()?, stem)?;
            Some((entry.path(), step))
        })
        .max_by_key(|(_, step)| *step)
}

/// Discover a verified native MOSS state, distinguishing an absent checkpoint from
/// a corrupt latest bundle. The caller must first confine the job output directory.
pub fn latest_moss_training_resume_step(
    output_dir: &Path,
    file_name: &str,
) -> Result<Option<u32>, String> {
    gen_core_moss_image::moss_image_training::recovery::resume_state_if_present(
        output_dir, file_name,
    )
    .map(|state| state.map(|state| state.step))
    .map_err(|error| format!("MOSS resume checkpoint verification failed: {error}"))
}

pub fn resolve_model_convert_output(data_dir: &Path, output_dir: &str) -> Result<PathBuf, String> {
    let target =
        normalize_existing_or_absolute(Path::new(output_dir)).map_err(|e| e.to_string())?;
    let conversion_root =
        normalize_existing_or_absolute(&data_dir.join("models/mlx")).map_err(|e| e.to_string())?;
    if target.parent() != Some(conversion_root.as_path()) {
        return Err(format!(
            "Model convert outputDir must be a direct child of {}",
            data_dir.join("models/mlx").display()
        ));
    }
    let target_name = target
        .file_name()
        .ok_or_else(|| "Model convert outputDir must name a model directory".to_owned())?;
    if target_name == std::ffi::OsStr::new(MODEL_CONVERSION_BACKUPS_DIR_NAME) {
        return Err(format!(
            "Model convert outputDir name {} is reserved for conversion recovery",
            MODEL_CONVERSION_BACKUPS_DIR_NAME
        ));
    }
    Ok(target)
}
