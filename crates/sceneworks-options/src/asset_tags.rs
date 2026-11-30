//! Shared policy for user-authored asset tags, including tags queued before generation.
use std::collections::BTreeSet;

pub fn normalize_asset_tags(tags: &[String]) -> Result<Vec<String>, String> {
    let mut seen = BTreeSet::new();
    let mut normalized = Vec::new();
    for tag in tags {
        let value = tag.trim().to_ascii_lowercase();
        if value.is_empty() {
            continue;
        }
        if value.len() > 40 {
            return Err("Asset tags must be 40 characters or fewer".to_owned());
        }
        if seen.insert(value.clone()) {
            normalized.push(value);
        }
    }
    if normalized.len() > 24 {
        return Err("Assets can have at most 24 tags".to_owned());
    }
    Ok(normalized)
}
