//! The InstantID artifact identity shared by generation admission and calibration.

use std::path::Path;

use gen_core::{AdapterSpec, LoadSpec, PidWeights, WeightsSource};
use sha2::{Digest, Sha256};

/// The exact, ordered artifact set InstantID loads. The worker also uses these
/// entries to price the working-set floor.
#[allow(clippy::too_many_arguments)]
pub fn instantid_artifact_entries<'a>(
    sdxl_base: &'a Path,
    identitynet: &'a WeightsSource,
    ip_adapter: &'a Path,
    scrfd: &'a Path,
    arcface: &'a Path,
    openpose: Option<&'a WeightsSource>,
    adapters: &'a [AdapterSpec],
    pid: Option<&'a PidWeights>,
) -> Vec<(&'static str, &'a Path)> {
    let mut entries = vec![
        ("sdxl_base", sdxl_base),
        ("identitynet", weights_path(identitynet)),
        ("ip_adapter", ip_adapter),
        ("scrfd", scrfd),
        ("arcface", arcface),
    ];
    if let Some(openpose) = openpose {
        entries.push(("openpose", weights_path(openpose)));
    }
    entries.extend(
        adapters
            .iter()
            .map(|adapter| ("adapter", adapter.path.as_path())),
    );
    if let Some(pid) = pid {
        entries.push(("pid_checkpoint", weights_path(&pid.checkpoint)));
        entries.push(("pid_gemma", weights_path(&pid.gemma)));
    }
    entries
}

fn weights_path(source: &WeightsSource) -> &Path {
    match source {
        WeightsSource::File(path) | WeightsSource::Dir(path) => path,
    }
}

/// Preserve the worker's ordered, record-separated path digest. The hexadecimal
/// result is the artifact fingerprint axis of the native InstantID overlay key.
pub fn instantid_artifact_fingerprint(entries: &[(&'static str, &Path)]) -> String {
    let mut hasher = Sha256::new();
    for (_role, path) in entries {
        hasher.update(path.to_string_lossy().as_bytes());
        hasher.update(b"\x1e");
    }
    format!("{:x}", hasher.finalize())
}

/// Bind the request-admitted Identity route's load spec to its full artifact set.
pub fn instantid_load_spec_fingerprint(spec: &LoadSpec) -> Result<String, String> {
    let face = spec
        .identity
        .as_ref()
        .and_then(|identity| identity.face_dir.as_ref())
        .map(weights_path)
        .ok_or_else(|| "InstantID requires face analysis weights".to_owned())?;
    let control = spec
        .control
        .as_ref()
        .ok_or_else(|| "InstantID requires IdentityNet".to_owned())?;
    let ip_adapter = spec
        .ip_adapter
        .as_ref()
        .map(weights_path)
        .ok_or_else(|| "InstantID requires the face IP adapter".to_owned())?;
    let scrfd = face.join("scrfd_10g.safetensors");
    let arcface = face.join("arcface_iresnet100.safetensors");
    Ok(instantid_artifact_fingerprint(&instantid_artifact_entries(
        weights_path(&spec.weights),
        control,
        ip_adapter,
        &scrfd,
        &arcface,
        // The request-admitted Identity route carries no OpenPose branch.
        None,
        &spec.adapters,
        spec.pid.as_ref(),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{AdapterKind, IdentityWeights};
    use std::path::PathBuf;

    #[test]
    fn admitted_load_spec_fingerprints_the_ordered_adapter_paths() {
        let control = WeightsSource::Dir(PathBuf::from("/w/identitynet"));
        let face = PathBuf::from("/w/face");
        let adapter = |path| AdapterSpec::new(PathBuf::from(path), 1.0, AdapterKind::Lora);
        let mut spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/w/base")))
            .with_control(control.clone())
            .with_ip_adapter(WeightsSource::File(PathBuf::from("/w/ip.safetensors")))
            .with_adapters(vec![
                adapter("/w/a.safetensors"),
                adapter("/w/b.safetensors"),
            ]);
        spec.identity = Some(IdentityWeights {
            face_dir: Some(WeightsSource::Dir(face.clone())),
            ..IdentityWeights::default()
        });
        let fingerprint = instantid_load_spec_fingerprint(&spec).unwrap();
        let scrfd = face.join("scrfd_10g.safetensors");
        let arcface = face.join("arcface_iresnet100.safetensors");
        let worker_entries = instantid_artifact_entries(
            Path::new("/w/base"),
            &control,
            Path::new("/w/ip.safetensors"),
            &scrfd,
            &arcface,
            None,
            &spec.adapters,
            None,
        );
        assert_eq!(fingerprint, instantid_artifact_fingerprint(&worker_entries));
        let mut changed = spec.clone();
        changed.adapters[1] = adapter("/w/c.safetensors");
        assert_eq!(spec.adapters.len(), changed.adapters.len());
        assert_ne!(
            fingerprint,
            instantid_load_spec_fingerprint(&changed).unwrap()
        );
        let mut reordered = spec.clone();
        reordered.adapters.swap(0, 1);
        assert_ne!(
            fingerprint,
            instantid_load_spec_fingerprint(&reordered).unwrap()
        );
    }
}
