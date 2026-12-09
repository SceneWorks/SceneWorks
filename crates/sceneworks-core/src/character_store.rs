use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::asset_index::{
    find_asset_sidecar_path_on_connection, index_asset_on_connection, normalize_asset_cached,
    GenerationSetCache,
};
use crate::contracts;
use crate::project_store::{
    connect_project_db_migrated, record_asset_list_filesystem_operation, AssetIndexMutation,
    AssetListFilesystemOperation, ProjectStoreError, ProjectStoreResult,
};
use crate::store_util::copy_dir_recursive;
use crate::store_util::{
    atomic_write, is_safe_id, optional_bool, optional_f64, optional_str, random_hex, read_json,
    relative_string, unsigned_int, write_json,
};
use crate::time::utc_now;

pub const CHARACTER_SIDECAR_PATTERN: &str = ".sceneworks.character.json";

const CHARACTER_INDEX_FINGERPRINT_KEY: &str = "characterIndexFingerprint";

#[derive(Debug, Clone)]
pub struct CharacterCreateInput {
    pub name: String,
    pub character_type: String,
    pub description: String,
}

#[derive(Debug, Default, Clone)]
pub struct CharacterUpdateInput {
    pub name: Option<String>,
    pub character_type: Option<String>,
    pub description: Option<String>,
    pub archived: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct CharacterReferenceInput {
    pub asset_id: String,
    pub approved: bool,
    pub role: String,
    pub notes: String,
}

#[derive(Debug, Default, Clone)]
pub struct CharacterReferenceUpdateInput {
    pub approved: Option<bool>,
    pub role: Option<String>,
    pub notes: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CharacterLookInput {
    pub name: String,
    pub description: String,
    pub approved_reference_ids: Vec<String>,
    pub recipe_settings: Map<String, Value>,
}

#[derive(Debug, Default, Clone)]
pub struct CharacterLookUpdateInput {
    pub name: Option<String>,
    pub description: Option<String>,
    pub approved_reference_ids: Option<Vec<String>>,
    pub recipe_settings: Option<Map<String, Value>>,
}

#[derive(Debug, Clone)]
pub struct CharacterLoraInput {
    pub lora_id: Option<String>,
    pub name: String,
    pub source_path: Option<String>,
    pub trigger_words: Vec<String>,
    pub default_weight: f64,
    pub compatibility: Map<String, Value>,
    pub scope: String,
}

#[derive(Debug, Default, Clone)]
pub struct CharacterLoraUpdateInput {
    pub name: Option<String>,
    pub trigger_words: Option<Vec<String>>,
    pub default_weight: Option<f64>,
    pub compatibility: Option<Map<String, Value>>,
    pub scope: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterMutationResult {
    pub id: String,
    pub status: String,
}

#[derive(Debug)]
pub struct CharacterStore<'a> {
    data_dir: &'a Path,
    project_path: PathBuf,
}

impl<'a> CharacterStore<'a> {
    pub fn new(data_dir: &'a Path, project_path: impl Into<PathBuf>) -> Self {
        Self {
            data_dir,
            project_path: project_path.into(),
        }
    }

    pub fn list_characters(
        &self,
        project_id: &str,
        include_archived: bool,
    ) -> ProjectStoreResult<Vec<Value>> {
        ensure_character_index(&self.project_path)?;
        let connection = connect_project_db_migrated(&self.project_path)?;
        let mut statement = connection.prepare("select sidecar_path from characters")?;
        let rows = statement
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;

        // One connection + asset-summary memo shared across the whole listing, so
        // an asset referenced by several characters is resolved once rather than
        // once per (character, reference) pair (sc-8894 / F-092).
        let mut cache = CharacterHydrationCache::new(&self.project_path)?;
        let mut characters = Vec::new();
        for sidecar_rel in rows {
            let sidecar_path = self.project_path.join(sidecar_rel);
            if !sidecar_path.exists() {
                continue;
            }
            let Ok(character) = read_json(&sidecar_path) else {
                continue;
            };
            if character
                .pointer("/status/archived")
                .and_then(Value::as_bool)
                .unwrap_or(false)
                && !include_archived
            {
                continue;
            }
            characters.push(hydrate_character_cached(
                project_id,
                &self.project_path,
                character,
                &mut cache,
            )?);
        }
        characters.sort_by(|left, right| {
            right
                .get("updatedAt")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .cmp(
                    left.get("updatedAt")
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                )
        });
        Ok(characters)
    }

    pub fn get_character(&self, project_id: &str, character_id: &str) -> ProjectStoreResult<Value> {
        let character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn create_character(
        &self,
        project_id: &str,
        input: CharacterCreateInput,
    ) -> ProjectStoreResult<Value> {
        validate_character_name(&input.name)?;
        validate_character_type(&input.character_type)?;
        validate_text_length(&input.description, "description", 2000)?;

        let now = utc_now();
        let character_id = format!("character_{}", random_hex(16)?);
        let mut character = json!({
            "schemaVersion": 1,
            "id": character_id,
            "projectId": project_id,
            "name": input.name.trim(),
            "type": input.character_type,
            "description": input.description.trim(),
            "createdAt": now,
            "updatedAt": now,
            "status": { "archived": false },
            "references": [],
            "looks": [],
            "loras": [],
            "trainedLoras": []
        });
        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_character(&self.project_path, &mut character, false)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn update_character(
        &self,
        project_id: &str,
        character_id: &str,
        input: CharacterUpdateInput,
    ) -> ProjectStoreResult<Value> {
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let object = value_object_mut(&mut character, "Character sidecar")?;
        if let Some(name) = input.name {
            validate_character_name(&name)?;
            object.insert("name".to_owned(), Value::String(name.trim().to_owned()));
        }
        if let Some(character_type) = input.character_type {
            validate_character_type(&character_type)?;
            object.insert("type".to_owned(), Value::String(character_type));
        }
        if let Some(description) = input.description {
            validate_text_length(&description, "description", 2000)?;
            object.insert(
                "description".to_owned(),
                Value::String(description.trim().to_owned()),
            );
        }
        if let Some(archived) = input.archived {
            object
                .entry("status".to_owned())
                .or_insert_with(|| json!({}))
                .as_object_mut()
                .ok_or_else(|| {
                    ProjectStoreError::BadRequest("Character status must be an object".to_owned())
                })?
                .insert("archived".to_owned(), Value::Bool(archived));
        }

        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn archive_character(
        &self,
        character_id: &str,
    ) -> ProjectStoreResult<CharacterMutationResult> {
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        value_object_mut(&mut character, "Character sidecar")?
            .entry("status".to_owned())
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| {
                ProjectStoreError::BadRequest("Character status must be an object".to_owned())
            })?
            .insert("archived".to_owned(), Value::Bool(true));

        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        Ok(CharacterMutationResult {
            id: character_id.to_owned(),
            status: "archived".to_owned(),
        })
    }

    pub fn purge_character(
        &self,
        character_id: &str,
    ) -> ProjectStoreResult<CharacterMutationResult> {
        let path = find_character_file(&self.project_path, character_id)?;
        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        purge_character_on_connection(&transaction, character_id)?;
        fs::remove_file(path)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        Ok(CharacterMutationResult {
            id: character_id.to_owned(),
            status: "purged".to_owned(),
        })
    }

    pub fn add_reference(
        &self,
        project_id: &str,
        character_id: &str,
        input: CharacterReferenceInput,
    ) -> ProjectStoreResult<Value> {
        validate_required_text(&input.asset_id, "assetId")?;
        validate_text_length(&input.role, "role", 80)?;
        validate_text_length(&input.notes, "notes", 1000)?;
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let now = utc_now();
        let reference = json!({
            "assetId": input.asset_id,
            "approved": input.approved,
            "role": if input.role.trim().is_empty() { "reference" } else { input.role.trim() },
            "notes": input.notes,
            "addedAt": now,
            "approvedAt": if input.approved { Value::String(now) } else { Value::Null }
        });

        let asset_index_mutation = AssetIndexMutation::begin(&self.project_path)?;
        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        update_asset_character_link(
            &transaction,
            project_id,
            &self.project_path,
            character_id,
            &reference,
            false,
        )?;
        let object = value_object_mut(&mut character, "Character sidecar")?;
        let mut references = object
            .remove("references")
            .and_then(|value| value.as_array().cloned())
            .unwrap_or_default()
            .into_iter()
            .filter(|item| {
                item.get("assetId")
                    .and_then(Value::as_str)
                    .is_some_and(|asset_id| asset_id != input.asset_id)
            })
            .collect::<Vec<_>>();
        references.insert(0, reference);
        object.insert("references".to_owned(), Value::Array(references));
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;
        asset_index_mutation.commit();

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn update_reference(
        &self,
        project_id: &str,
        character_id: &str,
        asset_id: &str,
        input: CharacterReferenceUpdateInput,
    ) -> ProjectStoreResult<Value> {
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let references = character
            .get_mut("references")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| {
                ProjectStoreError::BadRequest("Character references must be an array".to_owned())
            })?;
        let reference = references
            .iter_mut()
            .find(|item| item.get("assetId").and_then(Value::as_str) == Some(asset_id))
            .ok_or_else(|| ProjectStoreError::NotFound("Reference not found".to_owned()))?;
        if let Some(approved) = input.approved {
            value_object_mut(reference, "Character reference")?
                .insert("approved".to_owned(), Value::Bool(approved));
            value_object_mut(reference, "Character reference")?.insert(
                "approvedAt".to_owned(),
                if approved {
                    Value::String(utc_now())
                } else {
                    Value::Null
                },
            );
        }
        if let Some(role) = input.role {
            validate_text_length(&role, "role", 80)?;
            value_object_mut(reference, "Character reference")?.insert(
                "role".to_owned(),
                Value::String(if role.trim().is_empty() {
                    "reference".to_owned()
                } else {
                    role
                }),
            );
        }
        if let Some(notes) = input.notes {
            validate_text_length(&notes, "notes", 1000)?;
            value_object_mut(reference, "Character reference")?
                .insert("notes".to_owned(), Value::String(notes));
        }

        let asset_index_mutation = AssetIndexMutation::begin(&self.project_path)?;
        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        update_asset_character_link(
            &transaction,
            project_id,
            &self.project_path,
            character_id,
            reference,
            false,
        )?;
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;
        asset_index_mutation.commit();

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn remove_reference(
        &self,
        project_id: &str,
        character_id: &str,
        asset_id: &str,
    ) -> ProjectStoreResult<Value> {
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let references = character
            .get("references")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let reference = references
            .iter()
            .find(|item| item.get("assetId").and_then(Value::as_str) == Some(asset_id))
            .ok_or_else(|| ProjectStoreError::NotFound("Reference not found".to_owned()))?;

        let asset_index_mutation = AssetIndexMutation::begin(&self.project_path)?;
        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        update_asset_character_link(
            &transaction,
            project_id,
            &self.project_path,
            character_id,
            reference,
            true,
        )?;
        value_object_mut(&mut character, "Character sidecar")?.insert(
            "references".to_owned(),
            Value::Array(
                references
                    .into_iter()
                    .filter(|item| item.get("assetId").and_then(Value::as_str) != Some(asset_id))
                    .collect(),
            ),
        );
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;
        asset_index_mutation.commit();

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn remove_asset_references(&self, asset_id: &str) -> ProjectStoreResult<u32> {
        self.remove_assets_references(&[asset_id])
    }

    /// Drop every character reference to any of `asset_ids`, reading and rewriting
    /// each character sidecar at most once (a batch purge would otherwise scan every
    /// character once per asset).
    pub fn remove_assets_references(&self, asset_ids: &[&str]) -> ProjectStoreResult<u32> {
        for asset_id in asset_ids {
            validate_required_text(asset_id, "assetId")?;
        }
        if asset_ids.is_empty() {
            return Ok(0);
        }
        let asset_ids: std::collections::HashSet<&str> = asset_ids.iter().copied().collect();
        // Every purge and every move runs this. The index mirrors each sidecar's
        // references and looks, so when every sidecar provably matches its row and none
        // of them mentions these assets, nothing would change: skip reading and parsing
        // every character sidecar (with the project lock and the write lock held).
        //
        // The shortcut must never become a prerequisite: a purge reaches here after its
        // media and sidecars are gone. Reconciling the index (which can fail on a
        // character the sweep would never touch) or checking it failing just means
        // sweeping the sidecars, as before.
        let _ = ensure_character_index(&self.project_path);
        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let nothing_to_remove = character_index_is_fresh(&connection, &self.project_path)
            .unwrap_or(false)
            && !character_index_mentions_any(&connection, &asset_ids).unwrap_or(true);
        if nothing_to_remove {
            return Ok(0);
        }
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut changed_count = 0;

        for sidecar_path in character_sidecars(&self.project_path)? {
            let Ok(mut character) = read_json(&sidecar_path) else {
                continue;
            };
            if !remove_asset_references_from_character(&mut character, &asset_ids)? {
                continue;
            }
            value_object_mut(&mut character, "Character sidecar")?
                .insert("updatedAt".to_owned(), Value::String(utc_now()));
            write_character_json(&sidecar_path, &character)?;
            index_character_sidecar_on_connection(
                &transaction,
                &self.project_path,
                &sidecar_path,
                &character,
            )?;
            changed_count += 1;
        }

        if changed_count > 0 {
            store_character_index_fingerprint(&transaction, &self.project_path)?;
        }
        transaction.commit()?;
        Ok(changed_count)
    }

    pub fn create_look(
        &self,
        project_id: &str,
        character_id: &str,
        input: CharacterLookInput,
    ) -> ProjectStoreResult<Value> {
        validate_character_name(&input.name)?;
        validate_text_length(&input.description, "description", 1000)?;
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let now = utc_now();
        let look = json!({
            "id": format!("look_{}", random_hex(16)?),
            "name": input.name.trim(),
            "description": input.description.trim(),
            "approvedReferenceIds": input.approved_reference_ids,
            "recipeSettings": input.recipe_settings,
            "createdAt": now,
            "updatedAt": now
        });
        prepend_array_field(&mut character, "looks", look)?;

        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn update_look(
        &self,
        project_id: &str,
        character_id: &str,
        look_id: &str,
        input: CharacterLookUpdateInput,
    ) -> ProjectStoreResult<Value> {
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let looks = character
            .get_mut("looks")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| {
                ProjectStoreError::BadRequest("Character looks must be an array".to_owned())
            })?;
        let look = looks
            .iter_mut()
            .find(|item| item.get("id").and_then(Value::as_str) == Some(look_id))
            .ok_or_else(|| ProjectStoreError::NotFound("Look not found".to_owned()))?;
        let object = value_object_mut(look, "Character look")?;
        if let Some(name) = input.name {
            validate_character_name(&name)?;
            object.insert("name".to_owned(), Value::String(name.trim().to_owned()));
        }
        if let Some(description) = input.description {
            validate_text_length(&description, "description", 1000)?;
            object.insert(
                "description".to_owned(),
                Value::String(description.trim().to_owned()),
            );
        }
        if let Some(approved_reference_ids) = input.approved_reference_ids {
            object.insert(
                "approvedReferenceIds".to_owned(),
                json!(approved_reference_ids),
            );
        }
        if let Some(recipe_settings) = input.recipe_settings {
            object.insert("recipeSettings".to_owned(), Value::Object(recipe_settings));
        }
        object.insert("updatedAt".to_owned(), Value::String(utc_now()));

        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn delete_look(
        &self,
        project_id: &str,
        character_id: &str,
        look_id: &str,
    ) -> ProjectStoreResult<Value> {
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let looks = character
            .get("looks")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        value_object_mut(&mut character, "Character sidecar")?.insert(
            "looks".to_owned(),
            Value::Array(
                looks
                    .into_iter()
                    .filter(|item| item.get("id").and_then(Value::as_str) != Some(look_id))
                    .collect(),
            ),
        );

        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn attach_lora(
        &self,
        project_id: &str,
        character_id: &str,
        input: CharacterLoraInput,
    ) -> ProjectStoreResult<Value> {
        validate_character_name(&input.name)?;
        validate_lora_weight(input.default_weight)?;
        validate_lora_scope(&input.scope, true)?;
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let (project_lora_path, copied) = copy_lora_into_project(
            &self.project_path,
            self.data_dir,
            character_id,
            input.source_path.as_deref(),
        )?;
        let now = utc_now();
        let link = json!({
            "id": format!("character_lora_{}", random_hex(16)?),
            "loraId": input.lora_id,
            "name": input.name.trim(),
            "sourcePath": input.source_path,
            "projectPath": project_lora_path,
            "copiedIntoProject": copied,
            "category": "character",
            "scope": input.scope,
            "triggerWords": input.trigger_words,
            "defaultWeight": input.default_weight,
            "compatibility": input.compatibility,
            "createdAt": now,
            "updatedAt": now
        });
        prepend_array_field(&mut character, "loras", link)?;

        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn update_lora_link(
        &self,
        project_id: &str,
        character_id: &str,
        link_id: &str,
        input: CharacterLoraUpdateInput,
    ) -> ProjectStoreResult<Value> {
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let loras = character
            .get_mut("loras")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| {
                ProjectStoreError::BadRequest("Character LoRAs must be an array".to_owned())
            })?;
        let lora = loras
            .iter_mut()
            .find(|item| item.get("id").and_then(Value::as_str) == Some(link_id))
            .ok_or_else(|| ProjectStoreError::NotFound("Character LoRA not found".to_owned()))?;
        let object = value_object_mut(lora, "Character LoRA")?;
        if let Some(name) = input.name {
            validate_character_name(&name)?;
            object.insert("name".to_owned(), Value::String(name.trim().to_owned()));
        }
        if let Some(trigger_words) = input.trigger_words {
            object.insert("triggerWords".to_owned(), json!(trigger_words));
        }
        if let Some(default_weight) = input.default_weight {
            validate_lora_weight(default_weight)?;
            object.insert("defaultWeight".to_owned(), json!(default_weight));
        }
        if let Some(compatibility) = input.compatibility {
            object.insert("compatibility".to_owned(), Value::Object(compatibility));
        }
        if let Some(scope) = input.scope {
            validate_lora_scope(&scope, true)?;
            object.insert("scope".to_owned(), Value::String(scope));
        }
        object.insert("updatedAt".to_owned(), Value::String(utc_now()));

        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        hydrate_character(project_id, &self.project_path, character)
    }

    pub fn detach_lora(
        &self,
        project_id: &str,
        character_id: &str,
        link_id: &str,
    ) -> ProjectStoreResult<Value> {
        let mut character = read_json(&find_character_file(&self.project_path, character_id)?)?;
        let loras = character
            .get("loras")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        value_object_mut(&mut character, "Character sidecar")?.insert(
            "loras".to_owned(),
            Value::Array(
                loras
                    .into_iter()
                    .filter(|item| item.get("id").and_then(Value::as_str) != Some(link_id))
                    .collect(),
            ),
        );

        let mut connection = connect_project_db_migrated(&self.project_path)?;
        let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
        write_character(&self.project_path, &mut character, true)?;
        index_character_on_connection(&transaction, &self.project_path, &character)?;
        store_character_index_fingerprint(&transaction, &self.project_path)?;
        transaction.commit()?;

        hydrate_character(project_id, &self.project_path, character)
    }
}

pub fn apply_character_migrations(connection: &Connection) -> ProjectStoreResult<()> {
    connection.execute_batch(
        "
        create table if not exists characters (
          id text primary key,
          project_id text not null,
          name text not null,
          type text not null,
          description text not null default '',
          sidecar_path text not null,
          created_at text not null,
          updated_at text not null,
          archived integer not null default 0
        );
        create table if not exists character_references (
          character_id text not null,
          asset_id text not null,
          approved integer not null default 0,
          role text not null default 'reference',
          notes text not null default '',
          added_at text not null,
          approved_at text,
          primary key (character_id, asset_id)
        );
        create table if not exists character_looks (
          id text primary key,
          character_id text not null,
          name text not null,
          description text not null default '',
          approved_reference_ids text not null default '[]',
          recipe_settings text not null default '{}',
          created_at text not null,
          updated_at text not null
        );
        create table if not exists character_loras (
          id text primary key,
          character_id text not null,
          lora_id text,
          name text not null,
          source_path text,
          project_path text,
          copied_into_project integer not null default 0,
          category text not null default 'character',
          scope text not null default 'project',
          trigger_words text not null default '[]',
          default_weight real not null default 1.0,
          compatibility text not null default '{}',
          created_at text not null,
          updated_at text not null
        );
        create index if not exists idx_character_references_asset
          on character_references(asset_id);
        create index if not exists idx_character_looks_character
          on character_looks(character_id);
        create index if not exists idx_character_loras_character
          on character_loras(character_id);
        ",
    )?;
    // The size and mtime of the sidecar each row was indexed from (`character_sidecar_stamp`):
    // per-sidecar proof the row is current, which the purge/move reference pre-check needs and
    // the project-wide fingerprint cannot give (a store write re-stamps that fingerprint over
    // every sidecar, including one changed on disk that the write never indexed).
    crate::store_util::ensure_column(connection, "characters", "sidecar_stamp", "text")?;
    // Rows indexed before the column existed carry no stamp. Dropping the stored fingerprint
    // makes the next reconcile re-index every sidecar, stamping each row.
    connection.execute(
        "delete from project_metadata
          where key = ?1 and exists (select 1 from characters where sidecar_stamp is null)",
        params![CHARACTER_INDEX_FINGERPRINT_KEY],
    )?;
    Ok(())
}

pub fn clear_character_tables(connection: &Connection) -> ProjectStoreResult<()> {
    connection.execute("delete from character_loras", [])?;
    connection.execute("delete from character_looks", [])?;
    connection.execute("delete from character_references", [])?;
    connection.execute("delete from characters", [])?;
    Ok(())
}

pub fn reindex_characters_on_connection(
    connection: &Connection,
    project_path: &Path,
) -> ProjectStoreResult<u32> {
    let (fingerprint, _) = character_index_fingerprint(project_path)?;
    reindex_characters_with_fingerprint(connection, project_path, &fingerprint)
}

fn reindex_characters_with_fingerprint(
    connection: &Connection,
    project_path: &Path,
    fingerprint: &str,
) -> ProjectStoreResult<u32> {
    let mut count = 0;
    for sidecar_path in character_sidecars(project_path)? {
        record_asset_list_filesystem_operation(AssetListFilesystemOperation::CharacterRead);
        let Ok(character) = read_json(&sidecar_path) else {
            continue;
        };
        if character.get("id").is_none() {
            continue;
        }
        index_character_sidecar_on_connection(connection, project_path, &sidecar_path, &character)?;
        count += 1;
    }
    connection.execute(
        "insert or replace into project_metadata (key, value) values (?1, ?2)",
        params![CHARACTER_INDEX_FINGERPRINT_KEY, fingerprint],
    )?;
    Ok(count)
}

pub fn write_character_sidecar(project_path: &Path, character: &Value) -> ProjectStoreResult<()> {
    let character_id = required_str(character, "id")?.to_owned();
    write_character_json(&character_file(project_path, &character_id)?, character)
}

fn ensure_character_index(project_path: &Path) -> ProjectStoreResult<()> {
    let (fingerprint, sidecar_count) = character_index_fingerprint(project_path)?;
    let mut connection = connect_project_db_migrated(project_path)?;
    let transaction = connection.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let indexed_count = transaction.query_row("select count(*) from characters", [], |row| {
        Ok(unsigned_int(row.get::<_, i64>(0)?))
    })?;
    let stored_fingerprint = transaction
        .query_row(
            "select value from project_metadata where key = ?1",
            params![CHARACTER_INDEX_FINGERPRINT_KEY],
            |row| row.get::<_, String>(0),
        )
        .optional()?;
    if stored_fingerprint.as_deref() == Some(fingerprint.as_str()) && indexed_count == sidecar_count
    {
        return Ok(());
    }

    // Sidecars are authoritative. If a previous commit failed after an atomic sidecar write,
    // or files changed outside the DB path, rebuild only when the sidecar fingerprint changes.
    clear_character_tables(&transaction)?;
    reindex_characters_with_fingerprint(&transaction, project_path, &fingerprint)?;
    transaction.commit()?;
    Ok(())
}

/// Whether every character sidecar on disk has an index row stamped from its current size and
/// mtime, so the rows can stand in for reading the sidecars. A sidecar the index left out
/// (unreadable, or with no id), one changed since it was indexed, or a row whose sidecar is gone
/// all answer `false`.
fn character_index_is_fresh(
    connection: &Connection,
    project_path: &Path,
) -> ProjectStoreResult<bool> {
    let mut statement = connection.prepare("select sidecar_path, sidecar_stamp from characters")?;
    let indexed = statement
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, Option<String>>(1)?))
        })?
        .collect::<Result<HashMap<_, _>, _>>()?;
    let sidecars = character_sidecars(project_path)?;
    if sidecars.len() != indexed.len() {
        return Ok(false);
    }
    for sidecar_path in sidecars {
        let Some(Some(stamp)) = indexed.get(&relative_string(project_path, &sidecar_path)?) else {
            return Ok(false);
        };
        if *stamp != character_sidecar_stamp(&sidecar_path)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// A sidecar's size and modification time, the per-file half of [`character_index_fingerprint`].
fn character_sidecar_stamp(sidecar_path: &Path) -> ProjectStoreResult<String> {
    let metadata = fs::metadata(sidecar_path)?;
    let modified_ns = metadata
        .modified()
        .ok()
        .and_then(|modified| modified.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    Ok(format!("{}:{modified_ns}", metadata.len()))
}

/// Whether the (complete) character index records any character referencing one
/// of `asset_ids`, as a reference or as a look's approved reference. Invalid look
/// JSON counts as a possible mention, so the caller falls back to the sidecars.
fn character_index_mentions_any(
    connection: &Connection,
    asset_ids: &std::collections::HashSet<&str>,
) -> ProjectStoreResult<bool> {
    let mut statement = connection.prepare(
        "
        select exists(select 1 from character_references where asset_id = ?1)
            or exists(select 1 from character_looks where not json_valid(approved_reference_ids))
            or exists(
                 select 1
                   from character_looks,
                        json_each(case when json_valid(approved_reference_ids)
                                       then approved_reference_ids else '[]' end) ids
                  where ids.value = ?1
               )
        ",
    )?;
    for asset_id in asset_ids {
        if statement.query_row(params![asset_id], |row| row.get::<_, bool>(0))? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn store_character_index_fingerprint(
    connection: &Connection,
    project_path: &Path,
) -> ProjectStoreResult<()> {
    let (fingerprint, _) = character_index_fingerprint(project_path)?;
    connection.execute(
        "insert or replace into project_metadata (key, value) values (?1, ?2)",
        params![CHARACTER_INDEX_FINGERPRINT_KEY, fingerprint],
    )?;
    Ok(())
}

fn character_index_fingerprint(project_path: &Path) -> ProjectStoreResult<(String, u64)> {
    let mut entries = Vec::new();
    for path in character_sidecars(project_path)? {
        entries.push(format!(
            "{}:{}",
            relative_string(project_path, &path)?,
            character_sidecar_stamp(&path)?
        ));
    }
    entries.sort();
    Ok((entries.join("|"), entries.len() as u64))
}

fn index_character_on_connection(
    connection: &Connection,
    project_path: &Path,
    character: &Value,
) -> ProjectStoreResult<()> {
    let sidecar_path = character_file(project_path, required_str(character, "id")?)?;
    index_character_sidecar_on_connection(connection, project_path, &sidecar_path, character)
}

fn index_character_sidecar_on_connection(
    connection: &Connection,
    project_path: &Path,
    sidecar_path: &Path,
    character: &Value,
) -> ProjectStoreResult<()> {
    let character_id = required_str(character, "id")?;
    purge_character_on_connection(connection, character_id)?;
    let sidecar_rel = relative_string(project_path, sidecar_path)?;
    connection.execute(
        "
        insert or replace into characters (
          id, project_id, name, type, description, sidecar_path, created_at, updated_at, archived,
          sidecar_stamp
        ) values (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
        ",
        params![
            character_id,
            required_str(character, "projectId")?,
            required_str(character, "name")?,
            required_str(character, "type")?,
            optional_str(character, "description").unwrap_or(""),
            sidecar_rel,
            required_str(character, "createdAt")?,
            optional_str(character, "updatedAt")
                .or_else(|| optional_str(character, "createdAt"))
                .unwrap_or(""),
            optional_bool(character.get("status").unwrap_or(&Value::Null), "archived")
                .unwrap_or(false),
            // Stamped after the sidecar was written. A row that cannot be stamped is simply
            // never fresh, which costs only the reference pre-check its shortcut.
            character_sidecar_stamp(sidecar_path).ok(),
        ],
    )?;

    for reference in character
        .get("references")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
    {
        connection.execute(
            "
            insert or replace into character_references (
              character_id, asset_id, approved, role, notes, added_at, approved_at
            ) values (?1, ?2, ?3, ?4, ?5, ?6, ?7)
            ",
            params![
                character_id,
                required_str(&reference, "assetId")?,
                optional_bool(&reference, "approved").unwrap_or(false),
                optional_str(&reference, "role").unwrap_or("reference"),
                optional_str(&reference, "notes").unwrap_or(""),
                optional_str(&reference, "addedAt").unwrap_or(""),
                optional_str(&reference, "approvedAt"),
            ],
        )?;
    }

    for look in character
        .get("looks")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
    {
        connection.execute(
            "
            insert or replace into character_looks (
              id, character_id, name, description, approved_reference_ids, recipe_settings,
              created_at, updated_at
            ) values (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
            ",
            params![
                required_str(&look, "id")?,
                character_id,
                required_str(&look, "name")?,
                optional_str(&look, "description").unwrap_or(""),
                to_json_string(look.get("approvedReferenceIds").unwrap_or(&json!([])))?,
                to_json_string(look.get("recipeSettings").unwrap_or(&json!({})))?,
                optional_str(&look, "createdAt").unwrap_or(""),
                optional_str(&look, "updatedAt")
                    .or_else(|| optional_str(&look, "createdAt"))
                    .unwrap_or(""),
            ],
        )?;
    }

    for lora in character
        .get("loras")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
    {
        connection.execute(
            "
            insert or replace into character_loras (
              id, character_id, lora_id, name, source_path, project_path, copied_into_project,
              category, scope, trigger_words, default_weight, compatibility, created_at, updated_at
            ) values (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
            ",
            params![
                required_str(&lora, "id")?,
                character_id,
                optional_str(&lora, "loraId"),
                required_str(&lora, "name")?,
                optional_str(&lora, "sourcePath"),
                optional_str(&lora, "projectPath"),
                optional_bool(&lora, "copiedIntoProject").unwrap_or(false),
                optional_str(&lora, "category").unwrap_or("character"),
                optional_str(&lora, "scope").unwrap_or("project"),
                to_json_string(lora.get("triggerWords").unwrap_or(&json!([])))?,
                optional_f64(&lora, "defaultWeight").unwrap_or(1.0),
                to_json_string(lora.get("compatibility").unwrap_or(&json!({})))?,
                optional_str(&lora, "createdAt").unwrap_or(""),
                optional_str(&lora, "updatedAt")
                    .or_else(|| optional_str(&lora, "createdAt"))
                    .unwrap_or(""),
            ],
        )?;
    }
    Ok(())
}

fn purge_character_on_connection(
    connection: &Connection,
    character_id: &str,
) -> ProjectStoreResult<()> {
    connection.execute(
        "delete from character_references where character_id = ?1",
        params![character_id],
    )?;
    connection.execute(
        "delete from character_looks where character_id = ?1",
        params![character_id],
    )?;
    connection.execute(
        "delete from character_loras where character_id = ?1",
        params![character_id],
    )?;
    connection.execute(
        "delete from characters where id = ?1",
        params![character_id],
    )?;
    Ok(())
}

fn character_sidecars(project_path: &Path) -> ProjectStoreResult<Vec<PathBuf>> {
    let character_dir = project_path.join("characters");
    let mut sidecars = Vec::new();
    if !character_dir.exists() {
        return Ok(sidecars);
    }
    for entry in fs::read_dir(character_dir)? {
        let path = entry?.path();
        if path
            .file_name()
            .and_then(|value| value.to_str())
            .is_some_and(|name| name.ends_with(CHARACTER_SIDECAR_PATTERN))
        {
            sidecars.push(path);
        }
    }
    Ok(sidecars)
}

/// Resolve the on-disk sidecar path for a character id. The id is charset-checked
/// before it is joined into the path so a crafted sidecar (e.g. from an imported
/// project) carrying `"id": "../../x"` can't make reindex/get/purge read, write,
/// or delete files outside the `characters/` directory (sc-4211 / F-CORE-7).
fn character_file(project_path: &Path, character_id: &str) -> ProjectStoreResult<PathBuf> {
    if !is_safe_id(character_id) {
        return Err(ProjectStoreError::BadRequest(
            "Invalid character id".to_owned(),
        ));
    }
    Ok(project_path
        .join("characters")
        .join(format!("{character_id}.sceneworks.character.json")))
}

fn find_character_file(project_path: &Path, character_id: &str) -> ProjectStoreResult<PathBuf> {
    let path = character_file(project_path, character_id)?;
    if path.exists() {
        return Ok(path);
    }
    for candidate in character_sidecars(project_path)? {
        let Ok(character) = read_json(&candidate) else {
            continue;
        };
        if character.get("id").and_then(Value::as_str) == Some(character_id) {
            return Ok(candidate);
        }
    }
    Err(ProjectStoreError::NotFound(
        "Character not found".to_owned(),
    ))
}

fn write_character(
    project_path: &Path,
    character: &mut Value,
    touch_updated_at: bool,
) -> ProjectStoreResult<()> {
    if touch_updated_at {
        value_object_mut(character, "Character sidecar")?
            .insert("updatedAt".to_owned(), Value::String(utc_now()));
    }
    write_character_sidecar(project_path, character)
}

fn hydrate_character(
    project_id: &str,
    project_path: &Path,
    character: Value,
) -> ProjectStoreResult<Value> {
    // A single connection + caches shared across every reference of this
    // character, and (via `list_characters`, which threads the same maps)
    // across every character in a listing. `character_asset_summary`
    // previously opened a fresh SQLite connection (+ ran migrations) and
    // re-read the sidecar per reference, so a Character Studio listing was
    // O(characters x references) connections and sidecar reads (sc-8894 /
    // F-092).
    let mut cache = CharacterHydrationCache::new(project_path)?;
    hydrate_character_cached(project_id, project_path, character, &mut cache)
}

/// Per-listing caches shared by every `hydrate_character` call so a batch
/// listing opens the project DB once, applies migrations once, and reads each
/// referenced asset's sidecar at most once regardless of how many characters or
/// references point at it (sc-8894 / F-092).
struct CharacterHydrationCache {
    connection: Connection,
    generation_sets: GenerationSetCache,
    /// asset id -> resolved summary (`None` when the asset has no sidecar), so a
    /// repeated asset id across references/characters is resolved once.
    asset_summaries: HashMap<String, Option<Value>>,
}

impl CharacterHydrationCache {
    fn new(project_path: &Path) -> ProjectStoreResult<Self> {
        Ok(Self {
            connection: connect_project_db_migrated(project_path)?,
            generation_sets: GenerationSetCache::default(),
            asset_summaries: HashMap::new(),
        })
    }

    fn asset_summary(
        &mut self,
        project_id: &str,
        project_path: &Path,
        asset_id: &str,
    ) -> ProjectStoreResult<Option<Value>> {
        if let Some(summary) = self.asset_summaries.get(asset_id) {
            return Ok(summary.clone());
        }
        let summary = character_asset_summary(
            &self.connection,
            &mut self.generation_sets,
            project_id,
            project_path,
            asset_id,
        )?;
        self.asset_summaries
            .insert(asset_id.to_owned(), summary.clone());
        Ok(summary)
    }
}

fn hydrate_character_cached(
    project_id: &str,
    project_path: &Path,
    mut character: Value,
    cache: &mut CharacterHydrationCache,
) -> ProjectStoreResult<Value> {
    let references = character
        .get("references")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|mut reference| {
            let asset = reference
                .get("assetId")
                .and_then(Value::as_str)
                .and_then(|asset_id| {
                    cache
                        .asset_summary(project_id, project_path, asset_id)
                        .ok()
                        .flatten()
                })
                .unwrap_or(Value::Null);
            if let Some(object) = reference.as_object_mut() {
                object.insert("asset".to_owned(), asset);
            }
            reference
        })
        .collect::<Vec<_>>();
    let approved_references = references
        .iter()
        .filter(|reference| {
            reference
                .get("approved")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        })
        .cloned()
        .collect::<Vec<_>>();
    let object = value_object_mut(&mut character, "Character sidecar")?;
    object.insert("references".to_owned(), Value::Array(references));
    object.insert(
        "approvedReferences".to_owned(),
        Value::Array(approved_references),
    );
    Ok(character)
}

fn character_asset_summary(
    connection: &Connection,
    generation_sets: &mut GenerationSetCache,
    project_id: &str,
    project_path: &Path,
    asset_id: &str,
) -> ProjectStoreResult<Option<Value>> {
    let Some(sidecar_path) =
        find_asset_sidecar_path_on_connection(connection, project_path, asset_id)?
    else {
        return Ok(None);
    };
    let asset = normalize_asset_cached(project_id, project_path, &sidecar_path, generation_sets)?;
    Ok(Some(json!({
        "id": asset.get("id").cloned().unwrap_or(Value::Null),
        "type": asset.get("type").cloned().unwrap_or(Value::Null),
        "displayName": asset.get("displayName").cloned().unwrap_or(Value::Null),
        "url": asset.get("url").cloned().unwrap_or(Value::Null),
        "status": asset.get("status").cloned().unwrap_or_else(|| json!({})),
        "file": asset.get("file").cloned().unwrap_or_else(|| json!({}))
    })))
}

fn update_asset_character_link(
    connection: &Connection,
    project_id: &str,
    project_path: &Path,
    character_id: &str,
    reference: &Value,
    remove: bool,
) -> ProjectStoreResult<()> {
    let asset_id = required_str(reference, "assetId")?;
    let Some(sidecar_path) =
        find_asset_sidecar_path_on_connection(connection, project_path, asset_id)?
    else {
        if remove {
            return Ok(());
        }
        return Err(ProjectStoreError::NotFound(
            "Reference asset not found".to_owned(),
        ));
    };
    if remove && !sidecar_path.exists() {
        return Ok(());
    }
    let mut asset = read_json(&sidecar_path)?;
    let metadata = value_object_mut(&mut asset, "Asset sidecar")?
        .entry("metadata".to_owned())
        .or_insert_with(|| json!({}));
    let metadata = metadata.as_object_mut().ok_or_else(|| {
        ProjectStoreError::BadRequest("Asset metadata must be an object".to_owned())
    })?;
    let mut links = metadata
        .remove("characterReferences")
        .and_then(|value| value.as_array().cloned())
        .unwrap_or_default()
        .into_iter()
        .filter(|item| {
            if item.get("characterId").and_then(Value::as_str) != Some(character_id) {
                return true;
            }
            // Only rebuild this function's own mirror entries. A "library-move"
            // anchor (move_asset_to_character, sc-10200) must survive curated
            // reference add/remove cycles — dropping it would orphan the moved
            // asset (origin `character_studio`, no character association left).
            // Entries without a `source` predate the distinction and were all
            // written here, so they count as sidecar-managed.
            item.get("source")
                .and_then(Value::as_str)
                .is_some_and(|source| source != "character-sidecar")
        })
        .collect::<Vec<_>>();
    if !remove {
        links.push(json!({
            "characterId": character_id,
            "source": "character-sidecar",
            "approved": reference.get("approved").and_then(Value::as_bool).unwrap_or(false),
            "role": reference.get("role").and_then(Value::as_str).unwrap_or("reference"),
            "linkedAt": reference.get("addedAt").and_then(Value::as_str).unwrap_or("").to_owned(),
            "approvedAt": reference.get("approvedAt").cloned().unwrap_or(Value::Null)
        }));
    }
    metadata.insert("characterReferences".to_owned(), Value::Array(links));
    write_json(&sidecar_path, &asset)?;
    index_asset_on_connection(
        connection,
        project_id,
        project_path,
        &asset,
        Some(&sidecar_path),
    )
}

fn remove_asset_references_from_character(
    character: &mut Value,
    asset_ids: &std::collections::HashSet<&str>,
) -> ProjectStoreResult<bool> {
    let object = value_object_mut(character, "Character sidecar")?;
    let mut changed = false;

    if let Some(references) = object.get_mut("references") {
        let references = references.as_array_mut().ok_or_else(|| {
            ProjectStoreError::BadRequest("Character references must be an array".to_owned())
        })?;
        let before = references.len();
        references.retain(|item| {
            !item
                .get("assetId")
                .and_then(Value::as_str)
                .is_some_and(|id| asset_ids.contains(id))
        });
        changed |= references.len() != before;
    }

    if let Some(looks) = object.get_mut("looks") {
        let looks = looks.as_array_mut().ok_or_else(|| {
            ProjectStoreError::BadRequest("Character looks must be an array".to_owned())
        })?;
        for look in looks {
            let Some(reference_ids) = look.get_mut("approvedReferenceIds") else {
                continue;
            };
            let reference_ids = reference_ids.as_array_mut().ok_or_else(|| {
                ProjectStoreError::BadRequest(
                    "Character look approvedReferenceIds must be an array".to_owned(),
                )
            })?;
            let before = reference_ids.len();
            reference_ids.retain(|item| !item.as_str().is_some_and(|id| asset_ids.contains(id)));
            changed |= reference_ids.len() != before;
        }
    }

    Ok(changed)
}

fn copy_lora_into_project(
    project_path: &Path,
    data_dir: &Path,
    character_id: &str,
    source_path: Option<&str>,
) -> ProjectStoreResult<(Option<String>, bool)> {
    if !is_safe_id(character_id) {
        return Err(ProjectStoreError::BadRequest(
            "Invalid character id".to_owned(),
        ));
    }
    let Some(source_path) = source_path.filter(|value| !value.trim().is_empty()) else {
        return Ok((None, false));
    };
    let source_path = PathBuf::from(source_path);
    let source_not_found = || {
        ProjectStoreError::BadRequest(format!(
            "LoRA source path not found: {}",
            source_path.display()
        ))
    };
    let source_metadata = fs::symlink_metadata(&source_path).map_err(|_| source_not_found())?;
    if crate::safe_path::is_link_or_reparse_point(&source_metadata) {
        return Err(ProjectStoreError::BadRequest(
            "LoRA source must not be a symlink".to_owned(),
        ));
    }
    if !source_metadata.is_file() && !source_metadata.is_dir() {
        return Err(source_not_found());
    }
    assert_allowed_lora_source(project_path, data_dir, &source_path)?;
    let target_dir = project_path
        .join("loras")
        .join("characters")
        .join(character_id);
    crate::safe_path::confine_under(
        project_path,
        &format!("loras/characters/{character_id}"),
        crate::safe_path::Confinement::SymlinkSafe,
    )?;
    fs::create_dir_all(&target_dir)?;
    let target = target_dir.join(
        source_path
            .file_name()
            .ok_or_else(|| ProjectStoreError::BadRequest("Invalid LoRA source path".to_owned()))?,
    );
    if fs::symlink_metadata(&target)
        .is_ok_and(|metadata| crate::safe_path::is_link_or_reparse_point(&metadata))
    {
        return Err(ProjectStoreError::BadRequest(
            "LoRA destination must not be a symlink".to_owned(),
        ));
    }
    if fs::canonicalize(&source_path).ok() != fs::canonicalize(&target).ok() {
        if source_metadata.is_dir() {
            copy_dir_recursive(&source_path, &target)?;
        } else {
            fs::copy(&source_path, &target)?;
        }
    }
    Ok((Some(relative_string(project_path, &target)?), true))
}

fn assert_allowed_lora_source(
    project_path: &Path,
    data_dir: &Path,
    source_path: &Path,
) -> ProjectStoreResult<()> {
    let resolved = fs::canonicalize(source_path)?;
    let roots = [data_dir.join("loras"), project_path.join("loras")];
    for root in roots {
        if let Ok(root) = fs::canonicalize(root) {
            if resolved.starts_with(root) {
                return Ok(());
            }
        }
    }
    Err(ProjectStoreError::BadRequest(
        "LoRA source path must be inside the app-managed data/loras or project/loras folders"
            .to_owned(),
    ))
}

fn prepend_array_field(payload: &mut Value, field: &str, item: Value) -> ProjectStoreResult<()> {
    let object = value_object_mut(payload, "Character sidecar")?;
    let mut items = object
        .remove(field)
        .and_then(|value| value.as_array().cloned())
        .unwrap_or_default();
    items.insert(0, item);
    object.insert(field.to_owned(), Value::Array(items));
    Ok(())
}

/// Serialize a character sidecar deterministically.
///
/// The `payload` is the untyped `serde_json::Value` the store mutates in place.
/// We round-trip it through the typed [`contracts::Character`] before writing so
/// the on-disk key order comes from the struct's field-declaration order rather
/// than a heuristic that guessed an object's "type" from which keys it contained
/// (sc-8893 / F-091). Field-declaration order is deterministic: the same
/// `Character` serializes to byte-identical output on every write, which is the
/// diff-stability guarantee this function exists to provide.
///
/// The character enums (`CharacterType`, `CharacterReferenceRole`, ...) are
/// forward-compatible `string_enum!`s that deserialize unknown strings into an
/// `Unknown(String)` variant and serialize them back verbatim, so an unrecognized
/// value never fails the round-trip. Unknown top-level/nested keys are captured by
/// the structs' `#[serde(flatten)] extra: ExtraFields` and re-emitted after the
/// declared fields, matching the previous writer (which appended unrecognized keys
/// after the preferred ones).
fn write_character_json(path: &Path, payload: &Value) -> ProjectStoreResult<()> {
    let character: contracts::Character = serde_json::from_value(payload.clone())?;
    let mut output = serde_json::to_string_pretty(&character)?;
    output.push('\n');
    atomic_write(path, output.as_bytes())
}

fn to_json_string(value: &Value) -> ProjectStoreResult<String> {
    serde_json::to_string(value).map_err(Into::into)
}

fn required_str<'a>(value: &'a Value, key: &str) -> ProjectStoreResult<&'a str> {
    crate::store_util::required_str_with(value, key, || {
        format!(
            "{} is required",
            camel_to_title(key).unwrap_or_else(|| key.to_owned())
        )
    })
}

fn value_object_mut<'a>(
    value: &'a mut Value,
    label: &str,
) -> ProjectStoreResult<&'a mut Map<String, Value>> {
    value
        .as_object_mut()
        .ok_or_else(|| ProjectStoreError::BadRequest(format!("{label} must be an object")))
}

fn validate_required_text(value: &str, key: &str) -> ProjectStoreResult<()> {
    if value.trim().is_empty() {
        return Err(ProjectStoreError::BadRequest(format!(
            "{} is required",
            camel_to_title(key).unwrap_or_else(|| key.to_owned())
        )));
    }
    Ok(())
}

fn validate_text_length(value: &str, key: &str, max: usize) -> ProjectStoreResult<()> {
    if value.chars().count() > max {
        return Err(ProjectStoreError::BadRequest(format!(
            "{key} must be at most {max} characters"
        )));
    }
    Ok(())
}

fn validate_character_name(value: &str) -> ProjectStoreResult<()> {
    validate_required_text(value, "name")?;
    let max = 120;
    if value.chars().count() > max {
        return Err(ProjectStoreError::BadRequest(format!(
            "name must be at most {max} characters"
        )));
    }
    Ok(())
}

fn validate_character_type(value: &str) -> ProjectStoreResult<()> {
    if matches!(value, "person" | "creature" | "object") {
        return Ok(());
    }
    Err(ProjectStoreError::BadRequest(
        "Character type must be person, creature, or object".to_owned(),
    ))
}

fn validate_lora_weight(value: f64) -> ProjectStoreResult<()> {
    if !value.is_finite() || !(-2.0..=2.0).contains(&value) {
        return Err(ProjectStoreError::BadRequest(
            "defaultWeight must be between -2 and 2".to_owned(),
        ));
    }
    Ok(())
}

fn validate_lora_scope(value: &str, allow_empty: bool) -> ProjectStoreResult<()> {
    if allow_empty && value.trim().is_empty() {
        return Ok(());
    }
    if matches!(value, "project" | "global") {
        return Ok(());
    }
    Err(ProjectStoreError::BadRequest(
        "scope must be project or global".to_owned(),
    ))
}

fn camel_to_title(value: &str) -> Option<String> {
    if value.is_empty() {
        return None;
    }
    let mut output = String::new();
    for character in value.chars() {
        if character.is_uppercase() && !output.is_empty() {
            output.push(' ');
        }
        output.push(character);
    }
    let mut characters = output.chars();
    let first = characters.next()?.to_uppercase().collect::<String>();
    Some(format!("{first}{}", characters.as_str()))
}

#[cfg(test)]
mod tests {

    #[test]
    fn lora_copy_preserves_regular_nested_files() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(source.join("nested")).unwrap();
        fs::write(source.join("nested/weights.safetensors"), b"fixture").unwrap();
        copy_dir_recursive(&source, &target).unwrap();
        assert_eq!(
            fs::read(target.join("nested/weights.safetensors")).unwrap(),
            b"fixture"
        );
    }
    #[cfg(unix)]
    #[test]
    fn lora_copy_rejects_a_linked_source_root_before_creating_outputs() {
        let temp = tempfile::tempdir().unwrap();
        let project = temp.path().join("project");
        fs::create_dir(&project).unwrap();
        let data = temp.path().join("data");
        fs::create_dir_all(data.join("loras")).unwrap();
        let source = data.join("loras/regular.safetensors");
        fs::write(&source, b"fixture").unwrap();
        let linked = data.join("loras/linked.safetensors");
        std::os::unix::fs::symlink(&source, &linked).unwrap();
        assert!(copy_lora_into_project(&project, &data, "character", linked.to_str()).is_err());
        assert!(!project.join("loras/characters/character").exists());
    }
    #[cfg(unix)]
    #[test]
    fn lora_copy_rejects_nested_links_and_cycles() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        fs::create_dir(&source).unwrap();
        let outside = temp.path().join("secret");
        fs::write(&outside, b"outside").unwrap();
        std::os::unix::fs::symlink(&outside, source.join("escape")).unwrap();
        let target = temp.path().join("target");
        assert!(copy_dir_recursive(&source, &target).is_err());
        assert!(!target.join("escape").exists());
        fs::remove_file(source.join("escape")).unwrap();
        std::os::unix::fs::symlink(&source, source.join("cycle")).unwrap();
        assert!(copy_dir_recursive(&source, &target).is_err());
    }
    #[cfg(windows)]
    #[test]
    fn lora_copy_rejects_directory_junction() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("source");
        fs::create_dir(&source).unwrap();
        let outside = temp.path().join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("secret"), b"outside").unwrap();
        let junction = source.join("junction");
        assert!(std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction)
            .arg(&outside)
            .status()
            .unwrap()
            .success());
        assert!(copy_dir_recursive(&source, &temp.path().join("target")).is_err());
        fs::remove_dir(junction).unwrap();
    }

    use super::*;

    /// [`sample_character`] as `id`, with `references` and `looks` replaced.
    fn character_fixture(id: &str, references: Value, looks: Value) -> Value {
        let mut character = sample_character();
        character["id"] = json!(id);
        character["references"] = references;
        character["looks"] = looks;
        character
    }

    fn reference(asset_id: &str) -> Value {
        json!({
            "assetId": asset_id, "approved": false, "role": "reference", "notes": "",
            "addedAt": "2026-12-09T00:00:00Z", "approvedAt": null,
        })
    }

    fn look(id: &str, approved_reference_ids: &[&str]) -> Value {
        json!({
            "id": id, "name": id, "description": "",
            "approvedReferenceIds": approved_reference_ids, "recipeSettings": {},
            "createdAt": "2026-12-09T00:00:00Z", "updatedAt": "2026-12-09T00:00:00Z",
        })
    }

    fn write_character_fixture(project: &Path, character: &Value) -> PathBuf {
        let path = character_file(project, required_str(character, "id").unwrap()).unwrap();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, serde_json::to_vec_pretty(character).unwrap()).unwrap();
        path
    }

    /// Every asset id a character sidecar mentions: references, then approved look ids.
    fn referenced_ids(path: &Path) -> Vec<String> {
        let character = read_json(path).unwrap();
        let mut ids: Vec<String> = character["references"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|reference| reference["assetId"].as_str().map(str::to_owned))
            .collect();
        for look in character["looks"].as_array().into_iter().flatten() {
            ids.extend(
                look["approvedReferenceIds"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|id| id.as_str().map(str::to_owned)),
            );
        }
        ids
    }

    #[test]
    fn character_index_mention_query_covers_references_looks_and_invalid_json() {
        let temp = tempfile::tempdir().unwrap();
        let connection = connect_project_db_migrated(temp.path()).unwrap();
        let character = character_fixture(
            "character_a",
            json!([reference("referenced")]),
            json!([look("look_a", &["approved"])]),
        );
        let sidecar = write_character_fixture(temp.path(), &character);
        index_character_sidecar_on_connection(&connection, temp.path(), &sidecar, &character)
            .unwrap();
        let mentions = |ids: &[&str]| {
            character_index_mentions_any(&connection, &ids.iter().copied().collect()).unwrap()
        };
        assert!(mentions(&["referenced"]));
        assert!(mentions(&["approved"]));
        assert!(mentions(&["unrelated", "approved"]));
        assert!(!mentions(&["unrelated"]));

        connection
            .execute(
                "update character_looks set approved_reference_ids = 'not json'",
                [],
            )
            .unwrap();
        assert!(
            mentions(&["unrelated"]),
            "an unreadable look must send the caller to the sidecars"
        );
    }

    /// Every purge and move sweeps the character sidecars for references to the asset.
    /// When the index proves no character mentions it, the sweep must not run: a
    /// sidecar whose `references` is not an array indexes (it holds none) but the sweep
    /// refuses it, so `Ok(0)` for an unmentioned asset proves no sidecar was read.
    #[test]
    fn reference_sweep_skips_the_sidecars_when_the_index_shows_no_mention() {
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        let store = CharacterStore::new(&data_dir, temp.path().to_path_buf());
        let referencing = write_character_fixture(
            temp.path(),
            &character_fixture(
                "character_a",
                json!([reference("kept"), reference("purged")]),
                json!([look("look_a", &["purged", "kept"])]),
            ),
        );
        assert_eq!(store.remove_assets_references(&["purged"]).unwrap(), 1);
        assert_eq!(referenced_ids(&referencing), ["kept", "kept"]);

        write_character_fixture(
            temp.path(),
            &character_fixture("character_b", json!("legacy"), json!([])),
        );
        assert_eq!(
            store.remove_assets_references(&["unreferenced"]).unwrap(),
            0,
            "no character mentions the asset, so no sidecar is read"
        );
        assert!(
            store.remove_assets_references(&["kept"]).is_err(),
            "a mentioned asset still sweeps every sidecar, so the malformed one is read"
        );
    }

    /// The pre-check reads the index, so it must first catch up with sidecars changed
    /// behind its back (edited on disk, or a write whose index commit failed).
    #[test]
    fn reference_sweep_sees_a_reference_added_to_a_sidecar_behind_the_index() {
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        let store = CharacterStore::new(&data_dir, temp.path().to_path_buf());
        let character = character_fixture("character_a", json!([reference("kept")]), json!([]));
        let sidecar = write_character_fixture(temp.path(), &character);
        assert_eq!(store.remove_assets_references(&["later"]).unwrap(), 0);

        let mut edited = character;
        edited["references"]
            .as_array_mut()
            .unwrap()
            .push(reference("later"));
        write_character_fixture(temp.path(), &edited);
        assert_eq!(store.remove_assets_references(&["later"]).unwrap(), 1);
        assert_eq!(referenced_ids(&sidecar), ["kept"]);
    }

    /// A store write re-stamps the project-wide fingerprint over every sidecar, including one
    /// changed on disk that the write never indexed, so that fingerprint cannot vouch for the
    /// rows. The shortcut must judge each sidecar against its own row.
    #[test]
    fn reference_sweep_sees_an_on_disk_edit_hidden_by_another_characters_store_write() {
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        let store = CharacterStore::new(&data_dir, temp.path().to_path_buf());
        let character = character_fixture("character_a", json!([reference("kept")]), json!([]));
        let sidecar = write_character_fixture(temp.path(), &character);
        assert_eq!(store.remove_assets_references(&["unrelated"]).unwrap(), 0);

        let mut edited = character;
        edited["references"]
            .as_array_mut()
            .unwrap()
            .push(reference("later"));
        write_character_fixture(temp.path(), &edited);
        store
            .create_character(
                "project",
                CharacterCreateInput {
                    name: "Other".into(),
                    character_type: "person".into(),
                    description: String::new(),
                },
            )
            .unwrap();

        assert_eq!(store.remove_assets_references(&["later"]).unwrap(), 1);
        assert_eq!(referenced_ids(&sidecar), ["kept"]);
    }

    /// A purge reaches the reference cleanup after its media and sidecars are gone, so a
    /// character the index cannot hold (here a LoRA without its required name) must not fail
    /// it: the cleanup falls back to the sweep, which never reads LoRA fields.
    #[test]
    fn reference_sweep_survives_an_unindexable_unrelated_character() {
        let temp = tempfile::tempdir().unwrap();
        let data_dir = temp.path().join("data");
        let store = CharacterStore::new(&data_dir, temp.path().to_path_buf());
        let referencing = write_character_fixture(
            temp.path(),
            &character_fixture(
                "character_a",
                json!([reference("kept"), reference("purged")]),
                json!([]),
            ),
        );
        let mut unindexable = character_fixture("character_b", json!([]), json!([]));
        unindexable["loras"] = json!([{ "id": "clora_nameless" }]);
        write_character_fixture(temp.path(), &unindexable);

        assert_eq!(store.remove_assets_references(&["unrelated"]).unwrap(), 0);
        assert_eq!(store.remove_assets_references(&["purged"]).unwrap(), 1);
        assert_eq!(referenced_ids(&referencing), ["kept"]);
    }

    /// A representative, fully populated character sidecar: nested `status`,
    /// populated `references` / `looks` / `loras` (including optional fields such
    /// as `approvedAt`, `loraId`, `sourcePath`, `projectPath`), the nested
    /// `recipeSettings` / `compatibility` objects, plus an unknown top-level key
    /// (`legacyFlag`) and an unknown enum value (`role: "villain"`) to exercise the
    /// `#[serde(flatten)] extra` capture and the `string_enum!` `Unknown` fallback.
    fn sample_character() -> Value {
        json!({
            "schemaVersion": 1,
            "id": "character_abc123",
            "projectId": "project_xyz",
            "name": "Ada",
            "type": "person",
            "description": "A protagonist.",
            "createdAt": "2026-07-03T00:00:00Z",
            "updatedAt": "2026-07-03T00:00:01Z",
            "status": { "archived": false },
            "references": [
                {
                    "assetId": "asset_1",
                    "approved": true,
                    "role": "hero",
                    "notes": "front",
                    "addedAt": "2026-07-03T00:00:02Z",
                    "approvedAt": "2026-07-03T00:00:03Z"
                },
                {
                    "assetId": "asset_2",
                    "approved": false,
                    "role": "villain",
                    "notes": "",
                    "addedAt": "2026-07-03T00:00:04Z",
                    "approvedAt": null
                }
            ],
            "looks": [
                {
                    "id": "look_1",
                    "name": "Default",
                    "description": "",
                    "approvedReferenceIds": ["asset_1"],
                    "recipeSettings": { "steps": 30, "cfg": 4.5 },
                    "createdAt": "2026-07-03T00:00:05Z",
                    "updatedAt": "2026-07-03T00:00:06Z"
                }
            ],
            "loras": [
                {
                    "id": "clora_1",
                    "loraId": "lora_9",
                    "name": "Ada LoRA",
                    "sourcePath": "/data/loras/ada.safetensors",
                    "projectPath": "loras/ada.safetensors",
                    "copiedIntoProject": true,
                    "category": "character",
                    "scope": "project",
                    "triggerWords": ["ada"],
                    "defaultWeight": 1.0,
                    "compatibility": { "base": "flux" },
                    "createdAt": "2026-07-03T00:00:07Z",
                    "updatedAt": "2026-07-03T00:00:08Z"
                }
            ],
            "trainedLoras": [],
            "legacyFlag": "keep-me"
        })
    }

    fn serialize(payload: &Value) -> String {
        let character: contracts::Character = serde_json::from_value(payload.clone()).unwrap();
        let mut output = serde_json::to_string_pretty(&character).unwrap();
        output.push('\n');
        output
    }

    #[test]
    fn character_serialization_round_trips() {
        let payload = sample_character();
        let character: contracts::Character = serde_json::from_value(payload.clone()).unwrap();
        let text = serialize(&payload);
        // serialize -> deserialize -> equal (typed equality, incl. extras/enums).
        let reparsed: contracts::Character = serde_json::from_str(&text).unwrap();
        assert_eq!(character, reparsed);
        // The unknown top-level key survives via `#[serde(flatten)] extra`.
        assert_eq!(
            character.extra.get("legacyFlag"),
            Some(&Value::String("keep-me".to_owned()))
        );
        // The unknown enum value survives via the `string_enum!` `Unknown` fallback.
        assert_eq!(
            character.references[1].role,
            contracts::CharacterReferenceRole::Unknown("villain".to_owned())
        );
    }

    #[test]
    fn character_serialization_is_deterministic() {
        let payload = sample_character();
        // Same character -> byte-identical output on every write (diff-stability).
        assert_eq!(serialize(&payload), serialize(&payload));
    }

    #[test]
    fn character_serialization_uses_field_declaration_key_order() {
        let text = serialize(&sample_character());
        // Valid pretty JSON with 2-space indentation and a trailing newline.
        assert!(text.ends_with("}\n"), "must end with a trailing newline");
        assert!(text.contains("\n  \"id\": "), "must be pretty-printed");
        serde_json::from_str::<Value>(&text).expect("output must be valid JSON");

        // Top-level keys appear in `contracts::Character` field-declaration order,
        // then the flattened `extra` key, deterministically -- not alphabetically
        // (which is what a raw `Value` pretty-print would produce) and not via the
        // old key-guessing heuristic.
        let expected_order = [
            "\"schemaVersion\"",
            "\"id\"",
            "\"projectId\"",
            "\"name\"",
            "\"type\"",
            "\"description\"",
            "\"createdAt\"",
            "\"updatedAt\"",
            "\"status\"",
            "\"references\"",
            "\"looks\"",
            "\"loras\"",
            "\"trainedLoras\"",
            "\"legacyFlag\"",
        ];
        let mut cursor = 0usize;
        for key in expected_order {
            let found = text[cursor..]
                .find(key)
                .unwrap_or_else(|| panic!("missing top-level key {key} after position {cursor}"));
            cursor += found + key.len();
        }
    }

    /// sc-8894 (F-092): the per-listing cache resolves an asset summary once and
    /// serves every later lookup of the same id (across references and
    /// characters) from memory instead of re-opening the DB + re-reading the
    /// sidecar. Both a present asset and a missing one (cached as `None`) hit the
    /// memo on the second lookup.
    #[test]
    fn hydration_cache_memoizes_repeated_asset_summaries() {
        use crate::project_store::ProjectStore;

        let temp_dir = tempfile::tempdir().expect("temp dir");
        let data_dir = temp_dir.path().join("data");
        let store = ProjectStore::new(&data_dir, "test-version");
        let project = store.create_project("Cache").expect("project creates");
        let project_path = PathBuf::from(&project.path);

        let asset = store
            .persist_generated_asset(
                &project.id,
                "job-1",
                "genset_x",
                &json!({
                    "assetId": "asset_shared1",
                    "mediaPath": "assets/images/genset_x/asset_shared1.png",
                    "mimeType": "image/png",
                    "width": 64,
                    "height": 64,
                    "normalizedWidth": 64,
                    "normalizedHeight": 64,
                    "count": 1,
                    "family": "z-image",
                    "seed": 1,
                    "index": 0,
                    "displayName": "shared #1",
                    "createdAt": "2026-07-03T00:00:00Z",
                    "mode": "text_to_image",
                    "model": "z_image_turbo",
                    "adapter": "z_image_diffusers",
                    "prompt": "x",
                    "loras": [],
                }),
            )
            .expect("asset persists");
        let asset_id = asset["id"].as_str().expect("asset id").to_owned();

        let mut cache = CharacterHydrationCache::new(&project_path).expect("cache opens");

        // First lookup resolves + memoizes; the summary carries the sidecar facts.
        let first = cache
            .asset_summary(&project.id, &project_path, &asset_id)
            .expect("first lookup")
            .expect("asset resolves to a summary");
        assert_eq!(first["id"], json!(asset_id));
        assert_eq!(first["type"], json!("image"));
        assert_eq!(first["displayName"], json!("shared #1"));
        assert_eq!(cache.asset_summaries.len(), 1);

        // Second lookup of the same id is served from the memo, byte-identical.
        let second = cache
            .asset_summary(&project.id, &project_path, &asset_id)
            .expect("second lookup")
            .expect("asset still resolves");
        assert_eq!(first, second);
        assert_eq!(
            cache.asset_summaries.len(),
            1,
            "no new memo entry on a repeat"
        );

        // A missing asset caches its `None` so a repeated miss is also memoized.
        assert!(cache
            .asset_summary(&project.id, &project_path, "asset_absent")
            .expect("miss lookup")
            .is_none());
        assert_eq!(cache.asset_summaries.len(), 2);
        assert!(cache
            .asset_summary(&project.id, &project_path, "asset_absent")
            .expect("repeat miss lookup")
            .is_none());
        assert_eq!(
            cache.asset_summaries.len(),
            2,
            "no new memo entry on a repeat miss"
        );
    }

    /// sc-8894 (F-092): the caching refactor is behavior-preserving — two
    /// characters referencing the SAME asset each get the identical hydrated
    /// `asset` summary through the public `list_characters` (which now shares one
    /// cache), and `get_character` produces the same summary.
    #[test]
    fn list_characters_hydrates_shared_asset_reference_consistently() {
        use crate::project_store::ProjectStore;

        let temp_dir = tempfile::tempdir().expect("temp dir");
        let data_dir = temp_dir.path().join("data");
        let store = ProjectStore::new(&data_dir, "test-version");
        let project = store.create_project("Shared Ref").expect("project creates");
        let project_path = PathBuf::from(&project.path);

        let asset = store
            .persist_generated_asset(
                &project.id,
                "job-1",
                "genset_x",
                &json!({
                    "assetId": "asset_shared2",
                    "mediaPath": "assets/images/genset_x/asset_shared2.png",
                    "mimeType": "image/png",
                    "width": 64,
                    "height": 64,
                    "normalizedWidth": 64,
                    "normalizedHeight": 64,
                    "count": 1,
                    "family": "z-image",
                    "seed": 1,
                    "index": 0,
                    "displayName": "shared #2",
                    "createdAt": "2026-07-03T00:00:00Z",
                    "mode": "text_to_image",
                    "model": "z_image_turbo",
                    "adapter": "z_image_diffusers",
                    "prompt": "x",
                    "loras": [],
                }),
            )
            .expect("asset persists");
        let asset_id = asset["id"].as_str().expect("asset id").to_owned();

        let characters = CharacterStore::new(&data_dir, &project_path);
        let mut ids = Vec::new();
        for name in ["Ada", "Bea"] {
            let created = characters
                .create_character(
                    &project.id,
                    CharacterCreateInput {
                        name: name.to_owned(),
                        character_type: "person".to_owned(),
                        description: String::new(),
                    },
                )
                .expect("character creates");
            let character_id = created["id"].as_str().expect("character id").to_owned();
            characters
                .add_reference(
                    &project.id,
                    &character_id,
                    CharacterReferenceInput {
                        asset_id: asset_id.clone(),
                        approved: true,
                        role: "hero".to_owned(),
                        notes: String::new(),
                    },
                )
                .expect("reference attaches");
            ids.push(character_id);
        }

        let listed = characters
            .list_characters(&project.id, false)
            .expect("list hydrates");
        assert_eq!(listed.len(), 2);
        for character in &listed {
            let reference = &character["references"][0];
            assert_eq!(reference["assetId"], json!(asset_id));
            let summary = &reference["asset"];
            assert_eq!(summary["id"], json!(asset_id));
            assert_eq!(summary["type"], json!("image"));
            assert_eq!(summary["displayName"], json!("shared #2"));
        }
        // Both characters resolved the SAME shared asset to an identical summary.
        assert_eq!(
            listed[0]["references"][0]["asset"],
            listed[1]["references"][0]["asset"]
        );

        // `get_character` (single-character path) yields the same summary.
        let single = characters
            .get_character(&project.id, &ids[0])
            .expect("get hydrates");
        assert_eq!(
            single["references"][0]["asset"],
            listed[0]["references"][0]["asset"]
        );
    }
}
