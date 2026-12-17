//! ProjectStore asset mutations aggregate.

use super::*;

impl ProjectStore {
    /// Write the generation-set JSON for a job from the worker-reported facts.
    /// Idempotent — overwrites the same `<id>.json` on re-applied updates.
    pub fn write_generation_set(
        &self,
        project_id: &str,
        job_id: &str,
        generation_set: &Value,
        recipe_fact: Option<&Value>,
    ) -> ProjectStoreResult<()> {
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let id = generation_set
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ProjectStoreError::BadRequest("generation set fact missing id".to_owned())
            })?;
        // The id comes from the worker-reported fact and is joined into the
        // generation-sets path below, so charset-check it before path use — the
        // worker->API boundary must not write outside the project root
        // (sc-13582; mirrors the persist_generated_asset guards, sc-5721/sc-4211).
        if !is_safe_id(id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid generation set id".to_owned(),
            ));
        }
        let get = |key: &str| generation_set.get(key).cloned().unwrap_or(Value::Null);
        let record = json!({
            "schemaVersion": 1,
            "id": id,
            "projectId": project_id,
            "jobId": job_id,
            "mode": get("mode"),
            "model": get("model"),
            "prompt": get("prompt"),
            "negativePrompt": get("negativePrompt"),
            "count": get("count"),
            "createdAt": get("createdAt"),
        });
        let embedded_recipe = generation_set.get("recipe").cloned().or_else(|| {
            recipe_fact.and_then(|fact| {
                build_generated_asset_sidecar(project_id, job_id, id, fact)
                    .get("recipe")
                    .cloned()
            })
        });
        let mut record = record;
        if let Some(recipe) = embedded_recipe {
            if let Some(object) = record.as_object_mut() {
                object.insert("recipe".to_owned(), recipe);
            }
        }
        let index_mutation = AssetIndexMutation::begin(&project_path)?;
        let dir = project_path.join("generation-sets");
        fs::create_dir_all(&dir)?;
        write_json(&dir.join(format!("{id}.json")), &record)?;
        maybe_fail_asset_index_db_mutation()?;
        let mut connection = connect_project_db(&project_path)?;
        apply_project_migrations(&connection)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        transaction.execute(
            "
            insert or replace into generation_sets (id, mode, model, prompt, created_at, job_id)
            values (?1, ?2, ?3, ?4, ?5, ?6)
            ",
            params![
                id,
                optional_str(&record, "mode").unwrap_or("unknown"),
                optional_str(&record, "model").unwrap_or("unknown"),
                optional_str(&record, "prompt").unwrap_or(""),
                optional_str(&record, "createdAt").unwrap_or(""),
                optional_str(&record, "jobId"),
            ],
        )?;
        let indexed_assets = {
            let mut statement = transaction
                .prepare("select id, asset_json from assets where generation_set_id = ?1")?;
            let rows = statement
                .query_map(params![id], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            rows
        };
        for (asset_id, asset_json) in indexed_assets {
            let Some(asset_json) = asset_json else {
                continue;
            };
            let Ok(mut asset) = serde_json::from_str::<Value>(&asset_json) else {
                continue;
            };
            let Some(object) = asset.as_object_mut() else {
                continue;
            };
            object.insert("generationSet".to_owned(), record.clone());
            transaction.execute(
                "update assets set asset_json = ?1 where id = ?2",
                params![serde_json::to_string(&asset)?, asset_id],
            )?;
        }
        transaction.commit()?;
        index_mutation.commit();
        Ok(())
    }

    pub fn update_asset_status(
        &self,
        project_id: &str,
        asset_id: &str,
        patch: AssetStatusPatch,
    ) -> ProjectStoreResult<Value> {
        if patch.rating.is_some_and(|rating| rating > 5) {
            return Err(ProjectStoreError::BadRequest(
                "Rating must be between 0 and 5".to_owned(),
            ));
        }
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let sidecar_path = self.find_asset_sidecar(&project_path, asset_id)?;
        let mut asset = read_json(&sidecar_path)?;
        let status = asset
            .as_object_mut()
            .ok_or_else(|| {
                ProjectStoreError::BadRequest("Asset sidecar must be an object".to_owned())
            })?
            .entry("status")
            .or_insert_with(|| json!({}));
        let status = status.as_object_mut().ok_or_else(|| {
            ProjectStoreError::BadRequest("Asset status must be an object".to_owned())
        })?;
        if let Some(value) = patch.favorite {
            status.insert("favorite".to_owned(), Value::Bool(value));
        }
        if let Some(value) = patch.rating {
            status.insert("rating".to_owned(), json!(value));
        }
        if let Some(value) = patch.rejected {
            status.insert("rejected".to_owned(), Value::Bool(value));
        }
        if let Some(value) = patch.trashed {
            status.insert("trashed".to_owned(), Value::Bool(value));
        }
        let index_mutation = AssetIndexMutation::begin(&project_path)?;
        write_json(&sidecar_path, &asset)?;
        index_asset(project_id, &project_path, &asset, Some(&sidecar_path))?;
        index_mutation.commit();
        normalize_asset(project_id, &project_path, &sidecar_path)
    }

    pub fn update_asset_tags(
        &self,
        project_id: &str,
        asset_id: &str,
        patch: AssetTagsPatch,
    ) -> ProjectStoreResult<Value> {
        let tags = normalize_asset_tags(&patch.tags)?;
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let sidecar_path = self.find_asset_sidecar(&project_path, asset_id)?;
        let mut asset = read_json(&sidecar_path)?;
        let object = asset.as_object_mut().ok_or_else(|| {
            ProjectStoreError::BadRequest("Asset sidecar must be an object".to_owned())
        })?;
        object.insert(
            "tags".to_owned(),
            Value::Array(tags.into_iter().map(Value::String).collect()),
        );
        let index_mutation = AssetIndexMutation::begin(&project_path)?;
        write_json(&sidecar_path, &asset)?;
        index_asset(project_id, &project_path, &asset, Some(&sidecar_path))?;
        index_mutation.commit();
        normalize_asset(project_id, &project_path, &sidecar_path)
    }

    /// Promote a character asset into the Main Asset Library (sc-8341). This is a
    /// true *move*: the asset leaves every character and surfaces in the Library.
    /// Because the Library excludes `origin == "character_studio"` and the Character
    /// Assets grid keys off `recipe.normalizedSettings.characterId` +
    /// `metadata.characterReferences`, all three must change: flip `origin` to a
    /// library-visible studio value, drop the recipe's `characterId`, and strip the
    /// asset's `characterReferences`, then unlink it from every character sidecar.
    ///
    /// The move carries the asset's whole upscale-fold group (sc-10205), so a
    /// folded original/upscaled pair never gets split across collections. Returns
    /// the array of updated normalized assets, the requested one first.
    pub fn move_asset_to_library(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<Value> {
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let character_store = CharacterStore::new(&self.data_dir, project_path.clone());
        let index_mutation = AssetIndexMutation::begin(&project_path)?;
        let mut moved = Vec::new();
        for member_id in upscale_lineage_group(&project_path, asset_id)? {
            let sidecar_path = self.find_asset_sidecar(&project_path, &member_id)?;
            let mut asset = read_json(&sidecar_path)?;
            {
                let object = asset.as_object_mut().ok_or_else(|| {
                    ProjectStoreError::BadRequest("Asset sidecar must be an object".to_owned())
                })?;
                // Promote to a library-visible origin by media type so the
                // `character_studio` exclusion (LibraryScreen) no longer applies.
                let asset_type = object
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let origin = match asset_type {
                    "video" => "video_studio",
                    "document" => "document_studio",
                    _ => "image_studio",
                };
                object.insert("origin".to_owned(), Value::String(origin.to_owned()));
                // Detach the character association the grid filters on.
                if let Some(settings) = object
                    .get_mut("recipe")
                    .and_then(Value::as_object_mut)
                    .and_then(|recipe| recipe.get_mut("normalizedSettings"))
                    .and_then(Value::as_object_mut)
                {
                    settings.remove("characterId");
                }
                if let Some(metadata) = object.get_mut("metadata").and_then(Value::as_object_mut) {
                    metadata.remove("characterReferences");
                }
            }
            write_json(&sidecar_path, &asset)?;
            index_asset(project_id, &project_path, &asset, Some(&sidecar_path))?;
            // Drop the asset from every character's references[] (character sidecars + index).
            character_store.remove_asset_references(&member_id)?;
            moved.push(normalize_asset(project_id, &project_path, &sidecar_path)?);
        }
        index_mutation.commit();
        Ok(Value::Array(moved))
    }

    /// Move a library asset into a character's assets (sc-10200): the true-move
    /// twin of [`Self::move_asset_to_library`]. A character-sidecar `references[]`
    /// entry is NOT the right vehicle for a move — it leaves the asset in the Main
    /// Asset Library (its `origin` stays library-visible) and surfaces it in the
    /// curated "Approved set" panel (which renders every `references[]` entry). So
    /// a move must: flip `origin` to `character_studio` (the Library's allow-list
    /// then excludes it), anchor the target association in
    /// `metadata.characterReferences` only (the Character assets grid and the
    /// `?character=` scope both match on it), and detach the asset from everything
    /// else — the recipe's `characterId` and every character's curated
    /// `references[]` — without adding a curated reference to the target.
    ///
    /// The move carries the asset's whole upscale-fold group (sc-10205): the
    /// Library renders a linked original/upscaled pair as ONE folded tile, so a
    /// move of the visible tile must take the hidden fold-mate along or it stays
    /// stranded in the Library. Returns the array of updated normalized assets,
    /// the requested one first.
    pub fn move_asset_to_character(
        &self,
        project_id: &str,
        asset_id: &str,
        character_id: &str,
    ) -> ProjectStoreResult<Value> {
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let character_store = CharacterStore::new(&self.data_dir, project_path.clone());
        // Reject an unknown/deleted target before mutating anything.
        character_store.get_character(project_id, character_id)?;
        let index_mutation = AssetIndexMutation::begin(&project_path)?;
        let mut moved = Vec::new();
        for member_id in upscale_lineage_group(&project_path, asset_id)? {
            let sidecar_path = self.find_asset_sidecar(&project_path, &member_id)?;
            let mut asset = read_json(&sidecar_path)?;
            {
                let object = asset.as_object_mut().ok_or_else(|| {
                    ProjectStoreError::BadRequest("Asset sidecar must be an object".to_owned())
                })?;
                object.insert(
                    "origin".to_owned(),
                    Value::String("character_studio".to_owned()),
                );
                // The recipe's characterId is a competing association vector (it would
                // keep the asset in the previous character's grid), so clear it and let
                // the metadata anchor own the membership.
                if let Some(settings) = object
                    .get_mut("recipe")
                    .and_then(Value::as_object_mut)
                    .and_then(|recipe| recipe.get_mut("normalizedSettings"))
                    .and_then(Value::as_object_mut)
                {
                    settings.remove("characterId");
                }
                let metadata = object
                    .entry("metadata".to_owned())
                    .or_insert_with(|| json!({}));
                let metadata = metadata.as_object_mut().ok_or_else(|| {
                    ProjectStoreError::BadRequest("Asset metadata must be an object".to_owned())
                })?;
                // `source` distinguishes this move anchor from the "character-sidecar"
                // mirror entries `update_asset_character_link` manages — that rebuild
                // must not drop the anchor when a curated reference is added/removed.
                metadata.insert(
                    "characterReferences".to_owned(),
                    json!([{
                        "characterId": character_id,
                        "source": "library-move",
                        "approved": false,
                        "role": "asset",
                        "linkedAt": utc_now(),
                    }]),
                );
            }
            write_json(&sidecar_path, &asset)?;
            index_asset(project_id, &project_path, &asset, Some(&sidecar_path))?;
            // Leave no curated membership behind: the move detaches the asset from every
            // character's references[] (including the target's — the Approved set is
            // hand-curated and a bulk move must not populate it).
            character_store.remove_asset_references(&member_id)?;
            moved.push(normalize_asset(project_id, &project_path, &sidecar_path)?);
        }
        index_mutation.commit();
        Ok(Value::Array(moved))
    }

    /// Mark the raster produced by a disclosed prompt-to-vector workflow as hidden but retained.
    /// The exact workflow and parent ids are the deletion authority used by cleanup; callers can
    /// never turn an arbitrary project asset into a cleanup target by naming only its id.
    pub fn mark_vector_workflow_intermediate(
        &self,
        project_id: &str,
        asset_id: &str,
        workflow_id: &str,
        parent_job_id: &str,
        child_job_id: &str,
    ) -> ProjectStoreResult<Value> {
        if !is_safe_id(workflow_id) || !is_safe_id(parent_job_id) || !is_safe_id(child_job_id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid vector workflow ownership id".to_owned(),
            ));
        }
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let sidecar_path = self.find_asset_sidecar(&project_path, asset_id)?;
        let mut asset = read_json(&sidecar_path)?;
        let object = asset.as_object_mut().ok_or_else(|| {
            ProjectStoreError::BadRequest("Asset sidecar must be an object".to_owned())
        })?;
        if object.get("type").and_then(Value::as_str) != Some("image") {
            return Err(ProjectStoreError::BadRequest(
                "Vector workflow intermediate must be a raster image".to_owned(),
            ));
        }
        object.insert(
            "origin".to_owned(),
            Value::String("vector_workflow_intermediate".to_owned()),
        );
        let extra = object
            .entry("extra")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| {
                ProjectStoreError::BadRequest("Asset extra must be an object".to_owned())
            })?;
        extra.insert(
            "vectorWorkflow".to_owned(),
            json!({
                "role": "retained_intermediate",
                "publication": "unpublished",
                "workflowId": workflow_id,
                "parentJobId": parent_job_id,
                "childJobId": child_job_id,
                "hidden": true,
            }),
        );
        let index_mutation = AssetIndexMutation::begin(&project_path)?;
        write_json(&sidecar_path, &asset)?;
        index_asset(project_id, &project_path, &asset, Some(&sidecar_path))?;
        index_mutation.commit();
        normalize_asset(project_id, &project_path, &sidecar_path)
    }

    /// Permanently purge a workflow-owned intermediate only when every ownership fact matches.
    /// Returns false for a user asset, another workflow's asset, or an already-cleaned id.
    pub fn purge_vector_workflow_intermediate(
        &self,
        project_id: &str,
        asset_id: &str,
        workflow_id: &str,
        parent_job_id: &str,
    ) -> ProjectStoreResult<bool> {
        let asset = match self.get_asset(project_id, asset_id) {
            Ok(asset) => asset,
            Err(ProjectStoreError::NotFound(_)) => return Ok(false),
            Err(error) => return Err(error),
        };
        let owned = asset.get("origin").and_then(Value::as_str)
            == Some("vector_workflow_intermediate")
            && asset
                .pointer("/extra/vectorWorkflow/workflowId")
                .and_then(Value::as_str)
                == Some(workflow_id)
            && asset
                .pointer("/extra/vectorWorkflow/parentJobId")
                .and_then(Value::as_str)
                == Some(parent_job_id)
            && asset
                .pointer("/extra/vectorWorkflow/role")
                .and_then(Value::as_str)
                == Some("retained_intermediate")
            && asset
                .pointer("/extra/vectorWorkflow/publication")
                .and_then(Value::as_str)
                == Some("unpublished");
        if !owned {
            return Ok(false);
        }
        self.purge_asset(project_id, asset_id, true)?;
        Ok(true)
    }

    pub fn index_asset_sidecar(
        &self,
        project_id: &str,
        sidecar_path: &Path,
    ) -> ProjectStoreResult<()> {
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let asset = read_json(sidecar_path)?;
        let index_mutation = AssetIndexMutation::begin(&project_path)?;
        index_asset(project_id, &project_path, &asset, Some(sidecar_path))?;
        index_mutation.commit();
        Ok(())
    }

    /// Persist a native worker-produced asset sidecar and recipe, then index the
    /// envelope as one repair-guarded project mutation.
    ///
    /// Native workers must use this instead of writing the sidecar and later
    /// calling [`Self::index_asset_sidecar`]: the durable marker and reentrant
    /// project lock begin before either JSON write and remain owned until the
    /// separate SQLite transaction commits.
    pub fn persist_native_asset_sidecar(
        &self,
        project_id: &str,
        sidecar_path: &Path,
        mut asset: Value,
    ) -> ProjectStoreResult<Value> {
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let sidecar_rel = relative_string(&project_path, sidecar_path)?;
        if !is_safe_relative_path(&sidecar_rel) {
            return Err(ProjectStoreError::BadRequest(
                "Asset sidecar path must be project-relative".to_owned(),
            ));
        }
        self.inherit_model_provenance(project_id, &mut asset)?;
        let asset_id = required_str(&asset, "id")?;
        if !is_safe_id(asset_id) {
            return Err(ProjectStoreError::BadRequest(
                "Invalid native asset id".to_owned(),
            ));
        }
        let recipe = asset.get("recipe").ok_or_else(|| {
            ProjectStoreError::BadRequest("Native asset recipe is required".to_owned())
        })?;
        let index_mutation = AssetIndexMutation::begin(&project_path)?;
        write_json(sidecar_path, &asset)?;
        write_json(
            &project_path
                .join("recipes")
                .join(format!("{asset_id}.recipe.json")),
            recipe,
        )?;
        index_asset(project_id, &project_path, &asset, Some(sidecar_path))?;
        index_mutation.commit();
        redact_h3_input_bindings(&mut asset);
        Ok(asset)
    }

    pub fn delete_asset(
        &self,
        project_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<AssetMutationResult> {
        let (project_path, _project_guard) = self.lock_project(project_id)?;
        let sidecar_path = self.find_asset_sidecar(&project_path, asset_id)?;
        let mut asset = read_json(&sidecar_path)?;
        let media_rel = asset
            .pointer("/file/path")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if !media_rel.is_empty() && !is_safe_relative_path(&media_rel) {
            return Err(ProjectStoreError::BadRequest(
                "Asset media path must be project-relative".to_owned(),
            ));
        }
        let media_path = project_path.join(&media_rel);
        let status = asset
            .as_object_mut()
            .ok_or_else(|| {
                ProjectStoreError::BadRequest("Asset sidecar must be an object".to_owned())
            })?
            .entry("status")
            .or_insert_with(|| json!({}));
        let status = status.as_object_mut().ok_or_else(|| {
            ProjectStoreError::BadRequest("Asset status must be an object".to_owned())
        })?;
        status.insert("trashed".to_owned(), Value::Bool(true));

        let index_mutation = AssetIndexMutation::begin(&project_path)?;
        let trash_dir = project_path.join("trash").join(asset_id);
        fs::create_dir_all(&trash_dir)?;
        remove_sibling_poster_no_symlinks(&project_path, &media_rel)?;
        if media_path.exists() && media_path.is_file() {
            let trashed_media_path = trash_dir.join(media_path.file_name().ok_or_else(|| {
                ProjectStoreError::BadRequest("Invalid asset media path".to_owned())
            })?);
            fs::rename(&media_path, &trashed_media_path)?;
            if let Some(file) = asset.get_mut("file").and_then(Value::as_object_mut) {
                file.insert(
                    "path".to_owned(),
                    Value::String(relative_string(&project_path, &trashed_media_path)?),
                );
            }
        }
        let trashed_sidecar_path = trash_dir.join(sidecar_path.file_name().ok_or_else(|| {
            ProjectStoreError::BadRequest("Invalid asset sidecar path".to_owned())
        })?);
        write_json(&trashed_sidecar_path, &asset)?;
        if sidecar_path != trashed_sidecar_path {
            fs::remove_file(&sidecar_path).ok();
        }
        index_asset(
            project_id,
            &project_path,
            &asset,
            Some(&trashed_sidecar_path),
        )?;
        index_mutation.commit();
        Ok(AssetMutationResult {
            id: asset_id.to_owned(),
            status: "trashed".to_owned(),
        })
    }

    /// Permanently remove a (usually already-trashed) asset. With `permanent = false`
    /// the on-disk media/sidecar are moved to the OS trash (recoverable); if that move
    /// fails nothing is deleted and the result carries `status = "trash_unavailable"`
    /// so the caller can prompt the user to confirm a permanent delete (`permanent = true`).
    pub fn purge_asset(
        &self,
        project_id: &str,
        asset_id: &str,
        permanent: bool,
    ) -> ProjectStoreResult<AssetMutationResult> {
        let outcome = self
            .purge_assets(project_id, &[asset_id.to_owned()], permanent)?
            .pop()
            .map_or(AssetPurgeOutcome::NotFound, |(_, outcome)| outcome);
        match outcome {
            AssetPurgeOutcome::NotFound => {
                Err(ProjectStoreError::NotFound("Asset not found".to_owned()))
            }
            AssetPurgeOutcome::Failed(error) => Err(error),
            outcome => Ok(AssetMutationResult {
                id: asset_id.to_owned(),
                status: outcome.status().to_owned(),
            }),
        }
    }

    /// Purge many assets in one operation (Empty Trash). Same semantics per asset as
    /// [`Self::purge_asset`], but the recoverable path makes ONE OS-trash call for
    /// the whole batch instead of one per asset (the Windows shell costs ~150 ms per
    /// call, which made emptying a large Trashcan take minutes), and the index rows
    /// are dropped in one transaction. Returns one outcome per distinct id, in
    /// request order; an error that is not specific to one asset (unknown project,
    /// index failure) fails the whole call.
    pub fn purge_assets(
        &self,
        project_id: &str,
        asset_ids: &[String],
        permanent: bool,
    ) -> ProjectStoreResult<Vec<(String, AssetPurgeOutcome)>> {
        if asset_ids.len() > MAX_ASSET_PURGE_BATCH {
            return Err(ProjectStoreError::BadRequest(format!(
                "At most {MAX_ASSET_PURGE_BATCH} assets can be purged per request"
            )));
        }
        let (project_path, project_guard) = self.lock_project(project_id)?;
        let project_root = fs::canonicalize(&project_path)?;
        let mut outcomes: Vec<(String, Option<AssetPurgeOutcome>)> = Vec::new();
        let mut targets: Vec<(usize, PurgeTarget)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for asset_id in asset_ids {
            if !seen.insert(asset_id.as_str()) {
                continue;
            }
            let slot = outcomes.len();
            let outcome = match self.resolve_purge_target(&project_path, &project_root, asset_id) {
                Ok(Some(target)) => {
                    targets.push((slot, target));
                    None
                }
                Ok(None) => Some(AssetPurgeOutcome::NotFound),
                Err(error) => Some(AssetPurgeOutcome::Failed(error)),
            };
            outcomes.push((asset_id.clone(), outcome));
        }
        if permanent {
            self.purge_targets_permanently(&project_path, &targets, &mut outcomes)?;
            drop(project_guard);
        } else {
            self.purge_targets_to_os_trash(
                project_id,
                &project_path,
                project_guard,
                targets,
                &mut outcomes,
            )?;
        }
        Ok(outcomes
            .into_iter()
            .map(|(id, outcome)| {
                let outcome = outcome.unwrap_or_else(|| {
                    AssetPurgeOutcome::Failed(ProjectStoreError::Conflict(
                        "Asset purge did not complete".to_owned(),
                    ))
                });
                (id, outcome)
            })
            .collect())
    }

    /// Resolve and validate everything a purge may delete or trash for `asset_id`.
    /// `None` when the asset does not exist. Caller holds the project lock.
    fn resolve_purge_target(
        &self,
        project_path: &Path,
        project_root: &Path,
        asset_id: &str,
    ) -> ProjectStoreResult<Option<PurgeTarget>> {
        let sidecar_path = match self.find_asset_sidecar(project_path, asset_id) {
            Ok(path) => path,
            Err(ProjectStoreError::NotFound(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let sidecar_rel = relative_string(project_path, &sidecar_path)?;
        if !is_safe_relative_path(&sidecar_rel) {
            return Err(ProjectStoreError::BadRequest(
                "Asset sidecar path must be project-relative".to_owned(),
            ));
        }
        let sidecar_path = confined_deletion_target(project_path, &sidecar_rel, "Asset sidecar")?;
        let asset = read_json(&sidecar_path)?;
        let media_rel = asset
            .pointer("/file/path")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        // The sidecar is durable, externally writable project state. Validate its
        // media path before constructing any deletion or trash target from it.
        if !media_rel.is_empty() && !is_safe_relative_path(&media_rel) {
            return Err(ProjectStoreError::BadRequest(
                "Asset media path must be project-relative".to_owned(),
            ));
        }
        let media_path = if media_rel.is_empty() {
            None
        } else {
            Some(confined_deletion_target(
                project_path,
                &media_rel,
                "Asset media",
            )?)
        };
        // A separately stored derived preview (vector PNG, depth preview — sc-25682) is part of the
        // asset's footprint: soft delete leaves it in place for the trashed sidecar to keep
        // rendering, and purge removes it with the media instead of orphaning it.
        let preview_rel = asset
            .pointer("/preview/path")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let preview_path = if preview_rel.is_empty() || !is_safe_relative_path(preview_rel) {
            None
        } else {
            Some(confined_deletion_target(
                project_path,
                preview_rel,
                "Asset preview",
            )?)
        };
        let continuity_path = if asset.get(H3_CONTINUITY_ATTACHMENT_KEY).is_some() {
            Some(h3_continuity_file_rel(asset_id)?)
        } else if asset.get(LTX_CONTINUITY_ATTACHMENT_KEY).is_some() {
            Some(ltx_continuity_file_rel(asset_id)?)
        } else {
            None
        }
        .map(|relative| confine_h3_continuity_file(project_path, &relative))
        .transpose()?;
        let original = if asset
            .pointer("/file/hasOriginalUpload")
            .and_then(Value::as_bool)
            == Some(true)
        {
            Some(super::uploads::original_upload_path(
                project_path,
                asset_id,
            )?)
        } else {
            None
        };
        let trash_dir = project_root.join("trash");
        let asset_trash_dir = sidecar_path
            .parent()
            .filter(|parent| {
                parent.file_name().and_then(|name| name.to_str()) == Some(asset_id)
                    && parent.parent() == Some(trash_dir.as_path())
            })
            .map(Path::to_path_buf);
        Ok(Some(PurgeTarget {
            asset_id: asset_id.to_owned(),
            sidecar_path,
            media_rel,
            media_path,
            preview_path,
            continuity_path,
            original,
            asset_trash_dir,
        }))
    }

    /// Delete the targets' footprints outright and drop their records, all under the
    /// project lock the caller holds.
    fn purge_targets_permanently(
        &self,
        project_path: &Path,
        targets: &[(usize, PurgeTarget)],
        outcomes: &mut [(String, Option<AssetPurgeOutcome>)],
    ) -> ProjectStoreResult<()> {
        if targets.is_empty() {
            return Ok(());
        }
        let index_mutation = AssetIndexMutation::begin(project_path)?;
        let mut purged = Vec::new();
        let mut clean = true;
        for (slot, target) in targets {
            outcomes[*slot].1 = Some(match target.remove_permanently(project_path) {
                Ok(()) => {
                    purged.push(target.asset_id.as_str());
                    AssetPurgeOutcome::Purged
                }
                Err(error) => {
                    clean = false;
                    AssetPurgeOutcome::Failed(error)
                }
            });
        }
        CharacterStore::new(&self.data_dir, project_path.to_path_buf())
            .remove_assets_references(&purged)?;
        purge_asset_records(project_path, &purged)?;
        // A failed removal can leave part of an asset's footprint on disk: keep the
        // dirty marker so the next read reconciles the index with what is left.
        if clean {
            index_mutation.commit();
        }
        Ok(())
    }

    /// Move the targets' footprints to the OS trash in one call with the project lock
    /// released, then retake the lock to drop the records of the assets that went.
    fn purge_targets_to_os_trash(
        &self,
        project_id: &str,
        project_path: &Path,
        project_guard: ReentrantMutexGuard<'static, ()>,
        targets: Vec<(usize, PurgeTarget)>,
        outcomes: &mut [(String, Option<AssetPurgeOutcome>)],
    ) -> ProjectStoreResult<()> {
        if targets.is_empty() {
            return Ok(());
        }
        // The OS trash call is unbounded: the Windows shell can take seconds per
        // item, and it can wait on a modal "permanently delete?" prompt the trash
        // crate requests (FOF_WANTNUKEWARNING) when an item cannot be recycled.
        // Holding the project lock across it froze every discard, listing and
        // poster read on the project (striped lock: sometimes others too) for as
        // long as the shell took. Only these assets' own files move, so release
        // the lock for the call and retake it to drop the records afterwards.
        // The intent is the durable recovery record for that window: if the
        // process dies after the trash call but before the records are dropped,
        // the next read sees a stale intent and rebuilds the index from disk.
        let asset_ids: Vec<&str> = targets
            .iter()
            .map(|(_, target)| target.asset_id.as_str())
            .collect();
        let intent = AssetPurgeIntent::record(project_path, &asset_ids)?;
        // The shell's cost is per recycled item (~120 ms each on Windows, even in
        // one call), so a batch first renames every asset's footprint into one
        // staging folder (same volume, about a millisecond each) and recycles that
        // single folder. A lone asset is recycled directly, as before.
        let staging = if targets.len() > 1 {
            match PurgeStaging::create(project_path) {
                Ok(staging) => Some(staging),
                Err(error) => {
                    // A linked or unusable staging root: recycle the assets where
                    // they lie (slower, never outside the project).
                    tracing::warn!(
                        event = "asset_purge_staging_unavailable",
                        project_id,
                        error = %error,
                        "Cannot stage the purge batch; recycling its assets one by one"
                    );
                    None
                }
            }
        } else {
            None
        };
        // Staging folders an interrupted batch left behind. Listed with the lock
        // held: batches create (and register) theirs only under it.
        let stale_staging = staging
            .as_ref()
            .map(PurgeStaging::stale_siblings)
            .unwrap_or_default();
        let mut planned: Vec<PlannedTrash> = targets
            .into_iter()
            .map(|(slot, target)| {
                let trash_targets = target.os_trash_targets();
                // Every path the trash call may remove, directory contents included:
                // the shell can empty part of a `trash/<id>` directory and then fail,
                // leaving the directory itself in place.
                let footprint = asset_footprint_paths(&trash_targets);
                let staged = staging
                    .as_ref()
                    .and_then(|staging| staging.stage(&target.asset_id, &trash_targets));
                PlannedTrash {
                    slot,
                    target,
                    trash_targets,
                    footprint,
                    staged,
                }
            })
            .collect();
        drop(project_guard);
        let trash_error =
            recycle_planned(project_id, staging.as_ref(), &stale_staging, &mut planned);
        let _project_guard = lock_project_files(project_path);
        if let Some(staging) = staging {
            staging.finish();
        }

        let mut partial = false;
        let mut candidates = Vec::new();
        for planned in &planned {
            // Without an error every target went. With one, an asset whose files
            // are all gone went too (the batch, or a concurrent purge of the same
            // asset, moved them); one with any file left awaits a permanent delete.
            if trash_error.is_some() && planned.footprint.iter().any(|path| path.exists()) {
                // The trash API does not guarantee an atomic operation, across
                // targets or within a directory. Leave the dirty marker (below)
                // so the next read repairs a partial deletion before serving
                // indexed rows.
                partial |= planned.footprint.iter().any(|path| !path.exists());
                outcomes[planned.slot].1 = Some(AssetPurgeOutcome::TrashUnavailable);
            } else {
                candidates.push(planned);
            }
        }
        if let Some(error) = &trash_error {
            let unavailable = planned.len() - candidates.len();
            if unavailable > 0 {
                tracing::warn!(
                    event = "asset_purge_trash_failed",
                    project_id,
                    assets = unavailable,
                    error = %error,
                    "Failed to move purged assets to the OS trash; awaiting permanent-delete confirmation"
                );
            }
        }

        // Another request may have moved an asset while the lock was released
        // (restored it out of the Trashcan). The sidecar we resolved was among the
        // trashed targets, so a sidecar the index still names that exists is one
        // we did not trash: keep that record rather than orphan its media.
        let candidate_ids: Vec<&str> = candidates
            .iter()
            .map(|planned| planned.target.asset_id.as_str())
            .collect();
        let current_sidecars = indexed_asset_sidecar_paths(project_path, &candidate_ids)?;
        let mut finished = Vec::new();
        for (planned, current) in candidates.into_iter().zip(current_sidecars) {
            if current.is_some_and(|current| current.exists()) {
                outcomes[planned.slot].1 =
                    Some(AssetPurgeOutcome::Failed(ProjectStoreError::Conflict(
                        "Asset changed while it was being purged".to_owned(),
                    )));
            } else {
                finished.push(planned);
            }
        }

        if !finished.is_empty() || partial {
            let index_mutation = AssetIndexMutation::begin(project_path)?;
            let mut clean = !partial;
            let mut purged = Vec::new();
            for planned in finished {
                outcomes[planned.slot].1 = Some(
                    match remove_sibling_poster_no_symlinks(project_path, &planned.target.media_rel)
                    {
                        Ok(()) => {
                            purged.push(planned.target.asset_id.as_str());
                            AssetPurgeOutcome::Purged
                        }
                        Err(error) => {
                            // Its files are in the OS trash already; the dirty
                            // marker makes the next read drop the record.
                            clean = false;
                            AssetPurgeOutcome::Failed(error)
                        }
                    },
                );
            }
            CharacterStore::new(&self.data_dir, project_path.to_path_buf())
                .remove_assets_references(&purged)?;
            purge_asset_records(project_path, &purged)?;
            if clean {
                index_mutation.commit();
            }
        }
        intent.resolve();
        Ok(())
    }
}

/// Everything a purge may delete or trash for one asset, resolved and confined to
/// the project with the project lock held.
struct PurgeTarget {
    asset_id: String,
    sidecar_path: PathBuf,
    media_rel: String,
    media_path: Option<PathBuf>,
    preview_path: Option<PathBuf>,
    continuity_path: Option<PathBuf>,
    original: Option<PathBuf>,
    /// The asset's own `trash/<id>/` directory, when it was discarded into one.
    asset_trash_dir: Option<PathBuf>,
}

impl PurgeTarget {
    /// The paths to hand the OS trash. When the asset already lives in
    /// `trash/<id>/`, that directory goes in one shot; otherwise the media file and
    /// sidecar go directly. A separately stored preview and original upload follow.
    fn os_trash_targets(&self) -> Vec<PathBuf> {
        let mut targets = if let Some(dir) = &self.asset_trash_dir {
            vec![dir.clone()]
        } else {
            let mut targets = Vec::new();
            if let Some(media_path) = self
                .media_path
                .as_ref()
                .filter(|path| path.exists() && path.is_file())
            {
                targets.push(media_path.clone());
            }
            if self.sidecar_path.exists() {
                targets.push(self.sidecar_path.clone());
            }
            targets
        };
        if let Some(preview_path) = self
            .preview_path
            .as_ref()
            .filter(|path| path.exists() && path.is_file())
        {
            targets.push(preview_path.clone());
        }
        targets.extend(
            [&self.continuity_path, &self.original]
                .into_iter()
                .flatten()
                .filter(|path| path.is_file())
                .cloned(),
        );
        targets
    }

    /// Delete the footprint for good. Caller holds the project lock inside an
    /// [`AssetIndexMutation`].
    fn remove_permanently(&self, project_path: &Path) -> ProjectStoreResult<()> {
        remove_sibling_poster_no_symlinks(project_path, &self.media_rel)?;
        if let Some(media_path) = self
            .media_path
            .as_ref()
            .filter(|path| path.exists() && path.is_file())
        {
            fs::remove_file(media_path)?;
        }
        if let Some(preview_path) = self
            .preview_path
            .as_ref()
            .filter(|path| path.exists() && path.is_file())
        {
            fs::remove_file(preview_path)?;
        }
        for path in [&self.continuity_path, &self.original]
            .into_iter()
            .flatten()
            .filter(|path| path.is_file())
        {
            fs::remove_file(path)?;
        }
        remove_asset_sidecar(&self.sidecar_path)?;
        if let Some(parent) = &self.asset_trash_dir {
            fs::remove_dir_all(parent).ok();
        }
        Ok(())
    }
}

/// One asset of a recoverable batch purge: what goes to the OS trash, and every
/// path that call may remove (captured with the project lock held).
struct PlannedTrash {
    slot: usize,
    target: PurgeTarget,
    trash_targets: Vec<PathBuf>,
    footprint: Vec<PathBuf>,
    /// `(original, staged)` for each trash target renamed into the batch's
    /// staging folder; `None` when the asset is recycled from where it lies.
    staged: Option<Vec<(PathBuf, PathBuf)>>,
}

/// Recycle a batch with the project lock released: the staging folder (plus any
/// left by an interrupted batch) in one call, then, directly, whatever could not
/// be staged or came back from a refused staging folder. Returns the error of the
/// direct call; a refused staging folder is not an error by itself, because its
/// assets are restored and retried one by one, which is what reports exactly which
/// of them the OS trash refuses (one oversized video must not fail the batch).
fn recycle_planned(
    project_id: &str,
    staging: Option<&PurgeStaging>,
    stale_staging: &[PathBuf],
    planned: &mut [PlannedTrash],
) -> Option<String> {
    if let Some(staging) = staging {
        let staged_any = planned.iter().any(|planned| planned.staged.is_some());
        let mut folders = Vec::new();
        if staged_any {
            folders.push(staging.dir.clone());
        }
        folders.extend(stale_staging.iter().cloned());
        if !folders.is_empty() {
            if let Err(error) = move_asset_footprint_to_os_trash(&folders) {
                if staged_any && staging.dir.exists() {
                    tracing::info!(
                        event = "asset_purge_staged_trash_failed",
                        project_id,
                        error = %error,
                        "The OS trash refused the staged purge batch; retrying its assets one by one"
                    );
                    for planned in planned.iter_mut() {
                        if let Some(staged) = planned.staged.take() {
                            PurgeStaging::restore(&staged);
                        }
                    }
                }
            }
        }
    }
    let direct: Vec<&PlannedTrash> = planned
        .iter()
        .filter(|planned| planned.staged.is_none())
        .collect();
    move_planned_to_os_trash(&direct)
}

/// Staging folders of batch purges running in this process. A folder under
/// [`ASSET_PURGE_STAGING_DIR`] that is not listed here was left by an interrupted
/// batch: the next batch recycles it with its own.
static IN_FLIGHT_PURGE_STAGING: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());

/// Project folder holding the staging folders of in-flight batch purges. Outside
/// every asset folder, so no sidecar scan or reindex ever finds a staged asset.
pub(super) const ASSET_PURGE_STAGING_DIR: &str = ".asset-purge-staging";

/// One batch purge's staging folder. Create it, stage into it and `finish` it with
/// the project lock held.
struct PurgeStaging {
    root: PathBuf,
    dir: PathBuf,
}

impl PurgeStaging {
    fn create(project_path: &Path) -> ProjectStoreResult<Self> {
        // The staging root is project state anything can replace. A symlink or
        // junction there would make the batch stage into, and the stale sweep
        // recycle, a directory outside the project: never follow one.
        let root =
            confined_deletion_target(project_path, ASSET_PURGE_STAGING_DIR, "Asset purge staging")?;
        // The name the batch carries in the OS trash.
        let dir = root.join(format!(
            "sceneworks-emptied-trash-{}",
            uuid::Uuid::new_v4().simple()
        ));
        // Register before the folder exists, so no other batch can take it for an
        // interrupted one.
        IN_FLIGHT_PURGE_STAGING.lock().push(dir.clone());
        let staging = Self { root, dir };
        fs::create_dir_all(&staging.dir)?;
        Ok(staging)
    }

    /// Staging folders not owned by a batch running in this process.
    fn stale_siblings(&self) -> Vec<PathBuf> {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let in_flight = IN_FLIGHT_PURGE_STAGING.lock();
        entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| !in_flight.contains(path))
            // Only real folders a batch made: never recycle through a link.
            .filter(|path| {
                fs::symlink_metadata(path).is_ok_and(|metadata| {
                    metadata.is_dir() && !crate::safe_path::is_link_or_reparse_point(&metadata)
                })
            })
            .collect()
    }

    /// Rename an asset's trash targets into `<staging>/<asset id>/`. All or
    /// nothing: on any failure what moved is renamed back and `None` returned, and
    /// the asset is recycled from where it lies.
    fn stage(&self, asset_id: &str, targets: &[PathBuf]) -> Option<Vec<(PathBuf, PathBuf)>> {
        if targets.is_empty() {
            return None;
        }
        let asset_dir = self.dir.join(asset_id);
        fs::create_dir(&asset_dir).ok()?;
        let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
        for (index, target) in targets.iter().enumerate() {
            let name = target
                .file_name()
                .map(|name| name.to_string_lossy().into_owned());
            let mut staged = asset_dir.join(name.as_deref().unwrap_or("item"));
            if name.is_none() || staged.exists() {
                staged = asset_dir.join(format!("{index}-{}", name.unwrap_or_default()));
            }
            if let Err(error) = fs::rename(target, &staged) {
                tracing::debug!(
                    event = "asset_purge_stage_failed",
                    asset_id,
                    target = %target.display(),
                    error = %error,
                    "Could not stage the asset for a batch purge; recycling it directly"
                );
                Self::restore(&moved);
                fs::remove_dir(&asset_dir).ok();
                return None;
            }
            moved.push((target.clone(), staged));
        }
        Some(moved)
    }

    /// Put staged files back where they were, wherever both ends allow it.
    fn restore(staged: &[(PathBuf, PathBuf)]) {
        for (original, staged) in staged.iter().rev() {
            if fs::symlink_metadata(staged).is_err() || fs::symlink_metadata(original).is_ok() {
                continue;
            }
            if let Err(error) = fs::rename(staged, original) {
                tracing::warn!(
                    event = "asset_purge_unstage_failed",
                    original = %original.display(),
                    error = %error,
                    "Could not restore a staged asset file; the next batch purge recycles it"
                );
            }
        }
        if let Some(asset_dir) = staged.first().and_then(|(_, staged)| staged.parent()) {
            fs::remove_dir(asset_dir).ok();
        }
    }

    /// Remove the (now empty) staging folder, and the staging root when nothing
    /// else is in it. Anything a failed restore left stays for the next batch.
    fn finish(self) {
        fs::remove_dir(&self.dir).ok();
        fs::remove_dir(&self.root).ok();
    }
}

impl Drop for PurgeStaging {
    fn drop(&mut self) {
        let mut in_flight = IN_FLIGHT_PURGE_STAGING.lock();
        if let Some(index) = in_flight.iter().position(|path| path == &self.dir) {
            in_flight.remove(index);
        }
    }
}

/// Move a batch's footprints to the OS trash in one call, with the project lock
/// released. Returns the trash error, if the call failed.
fn move_planned_to_os_trash(planned: &[&PlannedTrash]) -> Option<String> {
    let targets: Vec<PathBuf> = planned
        .iter()
        .flat_map(|planned| planned.trash_targets.iter().cloned())
        .collect();
    if targets.is_empty() {
        return None;
    }
    let error = move_asset_footprint_to_os_trash(&targets).err()?;
    // The trash crate resolves every path before it moves anything, so a single
    // target that vanished under the call (a concurrent purge of one of these
    // assets won the race) fails the whole batch with nothing moved. Retry once
    // with what remains, so the rest are not reported as unrecyclable. When the
    // shell instead moved some items and refused others, this costs one more call
    // for the refused remainder, which then fails the same way.
    let remaining: Vec<PathBuf> = targets
        .iter()
        .filter(|path| path.exists())
        .cloned()
        .collect();
    if remaining.is_empty() || remaining.len() == targets.len() {
        return Some(error);
    }
    move_asset_footprint_to_os_trash(&remaining).err()
}

/// The targets plus every file and directory beneath them, without following
/// symlinks. Captured with the project lock held, before the OS trash call.
fn asset_footprint_paths(targets: &[PathBuf]) -> Vec<PathBuf> {
    let mut footprint = Vec::new();
    let mut pending = targets.to_vec();
    while let Some(path) = pending.pop() {
        let is_dir = fs::symlink_metadata(&path).is_ok_and(|metadata| metadata.is_dir());
        if is_dir {
            if let Ok(entries) = fs::read_dir(&path) {
                pending.extend(entries.filter_map(Result::ok).map(|entry| entry.path()));
            }
        }
        footprint.push(path);
    }
    footprint
}

/// Move purged assets' footprints to the operating-system trash. Called with the
/// project lock released (see `purge_targets_to_os_trash`).
fn move_asset_footprint_to_os_trash(targets: &[PathBuf]) -> Result<(), String> {
    #[cfg(test)]
    if let Some(hook) = asset_trash_hook_for(targets) {
        return hook(targets);
    }
    trash::delete_all(targets).map_err(|error| error.to_string())
}

#[cfg(test)]
type AssetTrashHook = std::sync::Arc<dyn Fn(&[PathBuf]) -> Result<(), String> + Send + Sync>;

#[cfg(test)]
static ASSET_TRASH_HOOKS: std::sync::Mutex<Vec<(PathBuf, AssetTrashHook)>> =
    std::sync::Mutex::new(Vec::new());

/// Replace the OS trash for targets under `root` until the returned guard drops.
/// Keyed by root so tests running in parallel keep the real trash.
#[cfg(test)]
pub(super) fn set_asset_trash_hook(
    root: &Path,
    hook: impl Fn(&[PathBuf]) -> Result<(), String> + Send + Sync + 'static,
) -> impl Drop {
    struct Guard(PathBuf);
    impl Drop for Guard {
        fn drop(&mut self) {
            ASSET_TRASH_HOOKS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|(root, _)| root != &self.0);
        }
    }
    let root = fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    ASSET_TRASH_HOOKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push((root.clone(), std::sync::Arc::new(hook)));
    Guard(root)
}

#[cfg(test)]
fn asset_trash_hook_for(targets: &[PathBuf]) -> Option<AssetTrashHook> {
    let hooks = ASSET_TRASH_HOOKS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    targets.iter().find_map(|target| {
        let target = fs::canonicalize(target).unwrap_or_else(|_| target.clone());
        hooks
            .iter()
            .find(|(root, _)| target.starts_with(root))
            .map(|(_, hook)| hook.clone())
    })
}
