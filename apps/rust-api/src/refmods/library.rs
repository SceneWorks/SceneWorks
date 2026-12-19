//! The user-global and per-project RefMod libraries (SW-6058), mirroring LoRAs: the global library
//! is `<config>/manifests/user.refmods.jsonc` with artifacts under `<data>/refmods/`; a project's is
//! `<project>/refmods/manifest.jsonc` with artifacts under `<project>/refmods/`. Both use the same
//! `<base>/refmods/<id>/<id>.safetensors` layout, so every artifact operation takes the library's
//! base directory. RefMod ids are unique across all libraries, so an id resolves to at most one.
//!
//! A request that names a project sees that project's library and the global one (the LoRA catalog
//! merge); without a project it sees the global library. Entries written before scopes existed have
//! no `scope` and are global.

use super::*;
use sceneworks_core::refmod::{
    refmod_global_manifest_path, refmod_project_manifest_path, RefModScope,
};

/// One RefMod library: where its catalog and its artifacts live.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RefModLibrary {
    pub scope: RefModScope,
    pub project_id: Option<String>,
    /// `<data>` (global) or `<project>` (project): artifacts are `<base>/refmods/<id>/…`.
    pub base_dir: PathBuf,
    pub manifest_path: PathBuf,
}

impl RefModLibrary {
    pub fn global(state: &AppState) -> Self {
        Self {
            scope: RefModScope::Global,
            project_id: None,
            base_dir: state.settings.data_dir.clone(),
            manifest_path: refmod_global_manifest_path(&state.settings.config_dir),
        }
    }

    /// The library of project `project_id` (404 for an unknown project).
    pub async fn project(state: &AppState, project_id: &str) -> Result<Self, ApiError> {
        let project_path = project_path_for_id(state.clone(), project_id).await?;
        Ok(Self {
            scope: RefModScope::Project,
            project_id: Some(project_id.to_owned()),
            manifest_path: refmod_project_manifest_path(&project_path),
            base_dir: project_path,
        })
    }

    /// The library a write targets: `scope` (`global` / `project`, absent → global) and, for a
    /// project library, the project id.
    pub async fn for_scope(
        state: &AppState,
        scope: Option<&str>,
        project_id: Option<&str>,
    ) -> Result<Self, ApiError> {
        match RefModScope::parse(scope).map_err(refmod_error)? {
            RefModScope::Global => Ok(Self::global(state)),
            RefModScope::Project => {
                let project_id = project_id
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| ApiError::bad_request("Project RefMods require projectId"))?;
                Self::project(state, project_id).await
            }
        }
    }

    /// The catalog entries as stored.
    pub async fn entries(&self, state: &AppState) -> Result<Arc<Vec<Value>>, ApiError> {
        load_manifest_snapshot(state, &self.manifest_path, REFMOD_MANIFEST_FIELD).await
    }

    /// Stamp the library onto an entry (`scope`, `projectId`), so every reader knows where it lives.
    pub fn stamp(&self, entry: &mut Value) {
        if let Some(object) = entry.as_object_mut() {
            object.insert("scope".to_owned(), json!(self.scope.as_str()));
            match &self.project_id {
                Some(project_id) => {
                    object.insert("projectId".to_owned(), json!(project_id));
                }
                None => {
                    object.remove("projectId");
                }
            }
        }
    }
}

/// The libraries a request sees: the project's (when it names one) first, then the global one.
pub(crate) async fn refmod_libraries(
    state: &AppState,
    project_id: Option<&str>,
) -> Result<Vec<RefModLibrary>, ApiError> {
    let mut libraries = Vec::with_capacity(2);
    if let Some(project_id) = project_id.map(str::trim).filter(|id| !id.is_empty()) {
        libraries.push(RefModLibrary::project(state, project_id).await?);
    }
    libraries.push(RefModLibrary::global(state));
    Ok(libraries)
}

/// The library holding RefMod `ref_mod_id` among those `project_id` sees, with its stored entry.
/// `None` when no library catalogs it.
pub(crate) async fn find_ref_mod(
    state: &AppState,
    ref_mod_id: &str,
    project_id: Option<&str>,
) -> Result<Option<(RefModLibrary, Value)>, ApiError> {
    validate_refmod_id(ref_mod_id).map_err(refmod_error)?;
    for library in refmod_libraries(state, project_id).await? {
        let entries = library.entries(state).await?;
        if let Some(entry) = find_refmod_entry(&entries, ref_mod_id) {
            return Ok(Some((library, entry.clone())));
        }
    }
    Ok(None)
}

/// [`find_ref_mod`], or 404.
pub(crate) async fn resolve_ref_mod(
    state: &AppState,
    ref_mod_id: &str,
    project_id: Option<&str>,
) -> Result<(RefModLibrary, Value), ApiError> {
    find_ref_mod(state, ref_mod_id, project_id)
        .await?
        .ok_or_else(|| not_found(format!("RefMod not found: {ref_mod_id}")))
}

/// `?projectId=` on every RefMod catalog route: the project whose library is searched with the
/// global one.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct RefModProjectQuery {
    #[serde(default)]
    pub project_id: Option<String>,
}
