//! Project-owned resolution of a linked H3 branch. A take's scene and end references are
//! conditioning provenance. The motion parent alone defines the clips in the exported path.

use std::collections::{HashMap, HashSet};

use super::*;
use crate::h3_sequence::{H3SequencePlan, H3SequenceTake};

#[derive(Clone, Copy)]
pub enum LinkedVideoFamily {
    H3,
    Ltx23,
}

impl LinkedVideoFamily {
    fn attachment_key(self) -> &'static str {
        match self {
            Self::H3 => H3_CONTINUITY_ATTACHMENT_KEY,
            Self::Ltx23 => LTX_CONTINUITY_ATTACHMENT_KEY,
        }
    }
}

impl ProjectStore {
    /// Preview a path from accepted project metadata. Export can continue to use the media
    /// after the private latent companion has been reclaimed.
    pub fn preview_h3_sequence(
        &self,
        project_id: &str,
        tip_id: &str,
        feather_samples: u32,
    ) -> ProjectStoreResult<(H3SequencePlan, Vec<String>)> {
        self.preview_linked_sequence(project_id, tip_id, feather_samples, LinkedVideoFamily::H3)
    }

    pub fn preview_linked_sequence(
        &self,
        project_id: &str,
        tip_id: &str,
        feather_samples: u32,
        family: LinkedVideoFamily,
    ) -> ProjectStoreResult<(H3SequencePlan, Vec<String>)> {
        let plan = self.linked_sequence(project_id, tip_id, feather_samples, family, false)?;
        let mut children: HashMap<String, Vec<String>> = HashMap::new();
        for asset in self.list_assets(project_id, true, false, AssetScope::All)? {
            if let (Some(id), Some(parent)) = (
                asset.get("id").and_then(Value::as_str),
                asset
                    .get(family.attachment_key())
                    .and_then(|attachment| attachment.get("parentAssetId"))
                    .and_then(Value::as_str),
            ) {
                children
                    .entry(parent.to_owned())
                    .or_default()
                    .push(id.to_owned());
            }
        }
        let mut seen = HashSet::from([tip_id.to_owned()]);
        let mut descendants = Vec::new();
        let mut pending = children.remove(tip_id).unwrap_or_default();
        while let Some(id) = pending.pop() {
            if seen.insert(id.clone()) {
                pending.extend(children.remove(&id).unwrap_or_default());
                descendants.push(id);
            }
        }
        descendants.sort_unstable();
        Ok((plan, descendants))
    }

    /// Resolve the selected path against the project's immutable media before queueing an
    /// export. The worker compares each fingerprint again before reading a source.
    pub fn resolve_h3_sequence(
        &self,
        project_id: &str,
        tip_id: &str,
        feather_samples: u32,
    ) -> ProjectStoreResult<H3SequencePlan> {
        self.resolve_linked_sequence(project_id, tip_id, feather_samples, LinkedVideoFamily::H3)
    }

    pub fn resolve_linked_sequence(
        &self,
        project_id: &str,
        tip_id: &str,
        feather_samples: u32,
        family: LinkedVideoFamily,
    ) -> ProjectStoreResult<H3SequencePlan> {
        self.linked_sequence(project_id, tip_id, feather_samples, family, true)
    }

    /// Open an authorized sequence member through the same path rules at worker execution.
    pub fn resolve_h3_sequence_media(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<PathBuf> {
        let (project_path, _guard) = self.lock_project(project_id)?;
        let (_, asset) = self.read_h3_take(&project_path, project_id, asset_id)?;
        h3_media_path(&project_path, &asset)
    }

    pub fn resolve_ltx_sequence_media(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<PathBuf> {
        let (project_path, _guard) = self.lock_project(project_id)?;
        let (_, asset) = self.read_ltx_take(&project_path, project_id, asset_id)?;
        h3_media_path(&project_path, &asset)
    }

    fn linked_sequence(
        &self,
        project_id: &str,
        tip_id: &str,
        feather_samples: u32,
        family: LinkedVideoFamily,
        freeze_media: bool,
    ) -> ProjectStoreResult<H3SequencePlan> {
        let (project_path, project_guard) = self.lock_project(project_id)?;
        let mut seen = HashSet::new();
        let mut takes = Vec::new();
        let mut fps = None;
        let mut current = Some(tip_id.to_owned());
        while let Some(asset_id) = current {
            if !seen.insert(asset_id.clone()) {
                return Err(ProjectStoreError::BadRequest(
                    "This linked take has cyclic motion ancestry. Select an intact branch."
                        .to_owned(),
                ));
            }
            let (asset, parent, window_frames, has_audio, join) = match family {
                LinkedVideoFamily::H3 => {
                    let (attached, asset) =
                        self.read_h3_take(&project_path, project_id, &asset_id)?;
                    (
                        asset,
                        attached.parent_asset_id,
                        attached.window_frames,
                        attached.has_audio,
                        attached.join,
                    )
                }
                LinkedVideoFamily::Ltx23 => {
                    let (attached, asset) =
                        self.read_ltx_take(&project_path, project_id, &asset_id)?;
                    if fps
                        .replace(attached.fps)
                        .is_some_and(|prior| prior != attached.fps)
                    {
                        return Err(ProjectStoreError::BadRequest(
                            "The selected LTX-2.3 takes must share the same frame rate.".to_owned(),
                        ));
                    }
                    (
                        asset,
                        attached.parent_asset_id,
                        attached.window_frames,
                        attached.has_audio,
                        attached.join,
                    )
                }
            };
            let dimension = |key: &str| {
                asset
                    .get("file")
                    .and_then(|file| file.get(key))
                    .and_then(Value::as_u64)
                    .and_then(|pixels| u32::try_from(pixels).ok())
                    .filter(|pixels| *pixels > 0)
                    .ok_or_else(|| {
                        ProjectStoreError::BadRequest(
                            "A linked take has no recorded output size.".to_owned(),
                        )
                    })
            };
            let media = h3_media_path(&project_path, &asset)?;
            current = parent;
            takes.push((
                H3SequenceTake {
                    asset_id,
                    media_sha256: None,
                    width: dimension("width")?,
                    height: dimension("height")?,
                    window_frames,
                    has_audio,
                    join,
                },
                media,
            ));
        }
        // Avoid holding the project lock while hashing potentially large media files. Any
        // deletion or replacement after this snapshot is rechecked when the worker opens it.
        drop(project_guard);
        takes.reverse();
        let takes = takes
            .into_iter()
            .map(|(mut take, media)| {
                if freeze_media {
                    take.media_sha256 = Some(crate::hashing::sha256_file(&media)?);
                }
                Ok(take)
            })
            .collect::<ProjectStoreResult<Vec<_>>>()?;
        match fps {
            Some(fps) => H3SequencePlan::build_ltx(takes, fps, feather_samples),
            None => H3SequencePlan::build(takes, feather_samples),
        }
        .map_err(ProjectStoreError::BadRequest)
    }
}

fn h3_media_path(project_path: &Path, asset: &Value) -> ProjectStoreResult<PathBuf> {
    let relative = asset
        .pointer("/file/path")
        .and_then(Value::as_str)
        .ok_or_else(|| ProjectStoreError::NotFound("Linked video file is missing.".to_owned()))?;
    let media = super::confined_deletion_target(project_path, relative, "Linked video")?;
    if !media.is_file() {
        return Err(ProjectStoreError::NotFound(
            "A source video is missing. Restore the take or select another branch.".to_owned(),
        ));
    }
    Ok(media)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_take(
        store: &ProjectStore,
        root: &Path,
        project_id: &str,
        asset_id: &str,
        parent: Option<&str>,
        replaced: Option<&str>,
    ) -> PathBuf {
        let media = format!("assets/videos/history/{asset_id}.mp4");
        let media_path = root.join(&media);
        fs::create_dir_all(media_path.parent().unwrap()).unwrap();
        fs::write(&media_path, asset_id).unwrap();
        let carry = root.join(h3_continuity_file_rel(asset_id).unwrap());
        fs::create_dir_all(carry.parent().unwrap()).unwrap();
        // Assembly depends on accepted attachment metadata and source media only.
        fs::write(carry, b"private carry fixture").unwrap();
        let scene_origin = if replaced.is_some() {
            asset_id
        } else {
            parent.unwrap_or(asset_id)
        };
        let join = parent.map(|_| {
            json!({
                "startFrame": 102, "videoJoinFrame":107, "audioJoinFrame":102,
                "dropPreviousFrames":17, "dropIncomingFrames":5, "netAddedFrames":102,
                "previousAudioSamples":[0, 0], "previousSilenceSamples":136000,
                "incomingAudioSamples":[0,165333]
            })
        });
        store.persist_generated_asset(
            project_id, "job", "history", &json!({
                "assetId":asset_id, "type":"video", "model":"minimax_h3", "mimeType":"video/mp4",
                "displayName":asset_id, "createdAt":"2026-12-17T00:00:00Z",
                "mediaPath":media, "width":32, "height":32, "sourceClipAssetId":parent,
                "h3Continuity":{
                    "version":if replaced.is_some() {2} else {1},
                    "digest":"a".repeat(64),
                    "sceneOriginAssetId":scene_origin,"parentAssetId":parent,
                    "tailFrames":22,"windowFrames":124,"hasAudio":parent.is_some(),
                    "hasSceneTail":replaced.is_some(), "replacesAssetId":replaced,"join":join
                }
            }),
        ).unwrap();
        media_path
    }

    #[test]
    fn h3_project_sequence_reopens_each_branch_and_requires_only_its_media() {
        let temp = tempfile::tempdir().unwrap();
        let data = temp.path().join("data");
        let store = ProjectStore::new(&data, "test");
        let project = store.create_project("Linked takes").unwrap();
        let foreign = store.create_project("Other scene").unwrap();
        let root = Path::new(&project.path);
        write_take(&store, root, &project.id, "origin", None, None);
        write_take(
            &store,
            root,
            &project.id,
            "original-link",
            Some("origin"),
            None,
        );
        write_take(
            &store,
            root,
            &project.id,
            "scene-cut",
            Some("origin"),
            Some("original-link"),
        );
        fs::remove_file(root.join(h3_continuity_file_rel("origin").unwrap())).unwrap();
        drop(store);

        let store = ProjectStore::new(&data, "test");
        assert!(store.open_h3_continuity(&project.id, "origin").is_err());
        assert!(store
            .preview_h3_sequence(&foreign.id, "scene-cut", 0)
            .is_err());
        let (_, descendants) = store.preview_h3_sequence(&project.id, "origin", 0).unwrap();
        assert_eq!(descendants, ["original-link", "scene-cut"]);
        let (old, _) = store
            .preview_h3_sequence(&project.id, "original-link", 400)
            .unwrap();
        let replaced = store
            .resolve_h3_sequence(&project.id, "scene-cut", 400)
            .unwrap();
        assert_eq!(old.frame_count, 226);
        assert_eq!(replaced.frame_count, old.frame_count);
        assert_eq!(replaced.audio_sample_count, old.audio_sample_count);
        assert_eq!(old.takes[1].take.asset_id, "original-link");
        assert_eq!(replaced.takes[0].take.asset_id, "origin");
        assert_eq!(replaced.takes[1].take.asset_id, "scene-cut");
        assert!(old
            .takes
            .iter()
            .all(|item| item.take.media_sha256.is_none()));
        assert!(replaced
            .takes
            .iter()
            .all(|item| item.take.media_sha256.is_some()));
        let (cut, _) = store.get_h3_take(&project.id, "scene-cut").unwrap();
        assert_eq!(cut.scene_origin_asset_id, "scene-cut");
        assert_eq!(cut.replaces_asset_id.as_deref(), Some("original-link"));

        let old_video = store
            .resolve_h3_sequence_media(&project.id, "original-link")
            .unwrap();
        fs::remove_file(old_video).unwrap();
        assert!(store
            .preview_h3_sequence(&project.id, "original-link", 0)
            .is_err());
        assert!(store
            .preview_h3_sequence(&project.id, "scene-cut", 0)
            .is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn h3_project_sequence_refuses_aliased_media() {
        let temp = tempfile::tempdir().unwrap();
        let store = ProjectStore::new(temp.path().join("data"), "test");
        let project = store.create_project("Linked video confinement").unwrap();
        let media = write_take(
            &store,
            Path::new(&project.path),
            &project.id,
            "origin",
            None,
            None,
        );
        let outside = temp.path().join("outside.mp4");
        fs::rename(&media, &outside).unwrap();
        std::os::unix::fs::symlink(&outside, &media).unwrap();
        assert!(store.resolve_h3_sequence(&project.id, "origin", 0).is_err());
        assert!(store
            .resolve_h3_sequence_media(&project.id, "origin")
            .is_err());
    }
}
