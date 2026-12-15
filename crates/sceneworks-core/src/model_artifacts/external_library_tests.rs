use super::*;
use crate::model_artifacts::{
    ArtifactAvailability, ArtifactCompleteness, ArtifactFile, ArtifactIdentity, ArtifactLocation,
    ArtifactMemberRole, ArtifactProvenance, ResolvedBundleClosure, ResolvedBundleMember,
    ResolvedModelArtifact, MODEL_ARTIFACT_CONTRACT_VERSION,
};
use tempfile::TempDir;

const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";

/// A released ledger lock must be free IMMEDIATELY, even while a descriptor this process handed to
/// a child still references the same open file description. `flock(2)` locks live on the open file
/// description, and `fork(2)` gives the child a reference to it, so releasing by `close(2)` alone
/// only takes effect once every such reference is gone. `inherited_descriptor` reproduces that
/// sharing without a child process, so the interleaving is injected rather than waited for. Before
/// sc-22738 the next ledger read or write blocked behind an already-released lock for as long as
/// an unrelated `Command` sat between `fork` and `exec`.
#[test]
fn a_released_ledger_lock_is_free_even_while_an_inherited_descriptor_survives() {
    let temp = TempDir::new().unwrap();
    let store = ExternalLibraryBindingStore::new(&temp.path().join("data")).unwrap();

    let guard = store.lock_exclusive().unwrap();
    let inherited = guard.inherited_descriptor().expect("descriptor duplicates");
    drop(guard);

    let probe = crate::file_lock::FileLock::try_exclusive(store.open_lock().unwrap());
    assert!(
        probe.is_ok(),
        "a ledger lock released by its owner must not stay held by an inherited descriptor"
    );
    drop(inherited);
}

#[cfg(target_os = "macos")]
#[test]
fn macos_volume_uuid_parser_is_exact_and_fail_closed() {
    let valid = br#"<?xml version="1.0"?><plist><dict><key>VolumeUUID</key>
        <string>01234567-89AB-CDEF-0123-456789ABCDEF</string></dict></plist>"#;
    assert_eq!(
        macos_volume_uuid_from_diskutil(true, valid, b"").unwrap(),
        "0123456789abcdef0123456789abcdef"
    );
    for invalid in [
        br#"<plist><dict></dict></plist>"#.as_slice(),
        br#"<key>VolumeUUID</key><string>short</string>"#.as_slice(),
        br#"<key>VolumeUUID</key><string>zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz</string>"#
            .as_slice(),
        br#"<key>VolumeUUID</key><key>Other</key><string>01234567-89ab-cdef-0123-456789abcdef</string>"#
            .as_slice(),
        &[0xff, 0xfe],
    ] {
        assert!(macos_volume_uuid_from_diskutil(true, invalid, b"").is_err());
    }
    assert!(macos_volume_uuid_from_diskutil(false, valid, b"not available").is_err());
    let unavailable = macos_command_output(
        "diskutil",
        Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "fixture command missing",
        )),
    )
    .unwrap_err();
    assert!(unavailable.to_string().contains("diskutil is unavailable"));
}

/// SW-7526: a network share is identified by server and share. Every way the same share is
/// commonly mounted agrees, and nothing that is not a share gets a network identity.
#[test]
fn network_share_volume_id_names_server_and_share() {
    let tower = Some("network-share:smb:tower/models".to_owned());
    for source in [
        "//GUEST@Tower._smb._tcp.local/Models",
        "//GUEST:@Tower._smb._tcp.local/Models",
        "//michael@tower.local/models",
        "//TOWER/Models/",
        "//guest@tower:445/Models",
    ] {
        assert_eq!(network_share_volume_id(source), tower, "{source}");
    }
    // The share name is case-insensitive; a folder below it keeps its case.
    assert_eq!(
        network_share_volume_id("//tower/Models/HuggingFace"),
        Some("network-share:smb:tower/models/HuggingFace".to_owned())
    );
    assert_ne!(
        network_share_volume_id("//tower/Models/library-A"),
        network_share_volume_id("//tower/Models/library-a")
    );
    // A non-default SMB port is another endpoint.
    assert_eq!(
        network_share_volume_id("//tower:1445/Models"),
        Some("network-share:smb:tower:1445/models".to_owned())
    );
    assert_ne!(
        network_share_volume_id("//tower:1445/Models"),
        network_share_volume_id("//tower:2445/Models")
    );
    // An SMB share and an NFS export of the same name can be unrelated folders.
    assert_ne!(
        network_share_volume_id("//tower/models"),
        network_share_volume_id("tower:/models")
    );
    assert_eq!(
        network_share_volume_id("//192.168.4.20/Models"),
        Some("network-share:smb:192.168.4.20/models".to_owned())
    );
    assert_eq!(
        network_share_volume_id("//[fe80::1]:445/Models"),
        Some("network-share:smb:[fe80::1]/models".to_owned())
    );
    // An NFS export path is case-sensitive and kept as given.
    assert_eq!(
        network_share_volume_id("Tower.local:/mnt/user/Models/"),
        Some("network-share:nfs:tower/mnt/user/Models".to_owned())
    );
    // An NFS server's root export (an NFSv4 pseudo-root included) is a share of its own.
    assert_eq!(
        network_share_volume_id("tower:/"),
        Some("network-share:nfs:tower/".to_owned())
    );
    assert_ne!(
        network_share_volume_id("tower:/"),
        network_share_volume_id("tower:/models")
    );
    assert_ne!(
        network_share_volume_id("//tower/Models"),
        network_share_volume_id("//tower/Backups")
    );
    assert_ne!(
        network_share_volume_id("//tower/Models"),
        network_share_volume_id("//nas2/Models")
    );
    for not_a_share in [
        "/dev/disk3s5",
        "/dev/sda1",
        "map",
        "devfs",
        "//tower",
        "//tower/",
        "///Models",
        ":/export",
        "",
    ] {
        assert_eq!(
            network_share_volume_id(not_a_share),
            None,
            "{not_a_share:?}"
        );
    }
}

/// The client echoes the replacement plan back through `JSON.parse`/`JSON.stringify`, which keep
/// 53 bits. A directory id above that must survive the round trip, and a numeric id from an older
/// client must still be read.
#[test]
fn replacement_plan_identity_survives_a_javascript_number_round_trip() {
    let plan = LibraryReplacementPlan {
        library_identity: ExternalLibraryPhysicalIdentity {
            volume_id: "network-share:smb:tower/models".to_owned(),
            directory_id: 17_093_312_004_528_912_345,
        },
        retained_repositories: vec!["owner/model".to_owned()],
        demoted_repositories: Vec::new(),
    };
    let wire = serde_json::to_value(&plan).unwrap();
    assert_eq!(
        wire["libraryIdentity"]["directoryId"],
        serde_json::json!("17093312004528912345")
    );
    assert_eq!(
        serde_json::from_value::<LibraryReplacementPlan>(wire).unwrap(),
        plan
    );
    let numeric = serde_json::json!({
        "libraryIdentity": { "volumeId": "windows-volume:2", "directoryId": 7 },
        "retainedRepositories": [],
        "demotedRepositories": [],
    });
    assert_eq!(
        serde_json::from_value::<LibraryReplacementPlan>(numeric)
            .unwrap()
            .library_identity
            .directory_id,
        7
    );
    let unknown = serde_json::json!({
        "libraryIdentity": { "volumeId": "v", "directoryId": "7", "extra": 1 },
        "retainedRepositories": [],
        "demotedRepositories": [],
    });
    assert!(serde_json::from_value::<LibraryReplacementPlan>(unknown).is_err());
}

/// The app reads the literal `<HF_HOME>/hub`, so a pick is its parent's hub only when that path
/// names it. `HUB` is the same folder as `hub` on a case-insensitive filesystem and a different one
/// on a case-sensitive filesystem; the answer must follow the filesystem, not the spelling.
#[test]
fn a_hub_pick_maps_to_its_parent_only_when_parent_hub_names_it() {
    let temp = TempDir::new().unwrap();
    let cache = temp.path().join("cache");
    let upper = cache.join("HUB");
    std::fs::create_dir_all(&upper).unwrap();
    let case_insensitive = cache.join("hub").is_dir();
    assert_eq!(hub_folder_parent(&upper).is_some(), case_insensitive);
    assert_eq!(
        cache_home_for_picked_folder(&upper),
        if case_insensitive {
            cache.clone()
        } else {
            upper.clone()
        }
    );
    // A folder that does not exist yet is matched by its exact name only.
    let missing = temp.path().join("models");
    assert_eq!(hub_folder_parent(&missing.join("HUB")), None);
    assert_eq!(
        hub_folder_parent(&missing.join("hub")),
        Some(missing.clone())
    );
    assert_eq!(hub_folder_parent(&missing.join("hubble")), None);
    assert_eq!(hub_folder_parent(Path::new("hub")), None);
}

#[test]
fn a_fresh_cache_home_named_hub_that_holds_hub_is_the_home() {
    let temp = TempDir::new().unwrap();
    let home = temp.path().join("hub");
    std::fs::create_dir_all(home.join("hub")).unwrap();
    let target = resolve_fresh_cache_home(&home).unwrap();
    assert_eq!(target.hf_home, home);
    assert_eq!(target.library_root, home.join("hub"));
    // A plain `hub` pick still means its parent.
    let plain = temp.path().join("cache").join("hub");
    std::fs::create_dir_all(&plain).unwrap();
    let target = resolve_fresh_cache_home(&plain).unwrap();
    assert_eq!(target.hf_home, temp.path().join("cache"));
    assert_eq!(target.library_root, plain);
}

#[test]
fn network_share_directory_id_is_a_stable_function_of_the_path() {
    let hub = Path::new("/Volumes/Models/huggingface/hub");
    assert_eq!(
        network_share_directory_id(hub),
        network_share_directory_id(hub)
    );
    assert_ne!(
        network_share_directory_id(hub),
        network_share_directory_id(Path::new("/Volumes/Models/other/hub"))
    );
}

#[test]
fn linux_mountinfo_finds_the_network_mount_holding_the_path() {
    let mountinfo = "\
22 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw
40 22 0:50 / /mnt/nas rw,relatime shared:30 - cifs //tower/Models rw,vers=3.1.1
41 22 0:51 / /mnt/nas2 rw,relatime shared:31 - nfs4 tower:/mnt/user/Backups rw
42 40 8:17 / /mnt/nas/local rw,relatime shared:32 - ext4 /dev/sdb1 rw
43 22 0:52 / /mnt/my\\040share rw,relatime shared:33 - smb3 //tower/My\\040Share rw
";
    let source = |path: &str| linux_network_mount_source(mountinfo, Path::new(path));
    assert_eq!(
        source("/mnt/nas/huggingface/hub").as_deref(),
        Some("//tower/Models")
    );
    // Component-wise: `/mnt/nas2` is its own mount, not a child of `/mnt/nas`.
    assert_eq!(
        source("/mnt/nas2/hub").as_deref(),
        Some("tower:/mnt/user/Backups")
    );
    // The deepest mount wins: a local disk mounted inside the share is local.
    assert_eq!(source("/mnt/nas/local/hub"), None);
    assert_eq!(source("/home/user/.cache/huggingface/hub"), None);
    assert_eq!(
        source("/mnt/my share/hub").as_deref(),
        Some("//tower/My Share")
    );
    // A later mount on the same point hides the earlier one.
    let remounted = format!("{mountinfo}44 22 0:53 / /mnt/nas rw - ext4 /dev/sdc1 rw\n");
    assert_eq!(
        linux_network_mount_source(&remounted, Path::new("/mnt/nas/hub")),
        None
    );
    // A bind mount of a folder inside the share names that folder in the root field. Two such
    // folders bind-mounted in turn at one place are different libraries.
    let bound = |root: &str| {
        let mountinfo = format!(
            "22 1 8:1 / / rw - ext4 /dev/sda1 rw\n50 22 0:60 {root} /srv/library rw - cifs //tower/Models rw\n"
        );
        linux_network_mount_source(&mountinfo, Path::new("/srv/library/hub"))
    };
    assert_eq!(
        bound("/library-a").as_deref(),
        Some("//tower/Models/library-a")
    );
    assert_eq!(bound("/").as_deref(), Some("//tower/Models"));
    assert_ne!(
        bound("/library-a").and_then(|source| network_share_volume_id(&source)),
        bound("/library-b").and_then(|source| network_share_volume_id(&source))
    );
    let nfs_bound = "22 1 8:1 / / rw - ext4 /dev/sda1 rw\n51 22 0:61 /sub /srv/nfs rw - nfs4 tower:/export rw\n";
    assert_eq!(
        linux_network_mount_source(nfs_bound, Path::new("/srv/nfs/hub")).as_deref(),
        Some("tower:/export/sub")
    );
    // A later mount on a PARENT hides a deeper share mounted earlier.
    let shadowed = "\
22 1 8:1 / / rw - ext4 /dev/sda1 rw
40 22 0:50 / /mnt/nas/sub rw - nfs4 tower:/export rw
41 22 8:17 / /mnt/nas rw - ext4 /dev/sdb1 rw
";
    assert_eq!(
        linux_network_mount_source(shadowed, Path::new("/mnt/nas/sub/hub")),
        None
    );
}

#[test]
fn windows_unc_paths_name_their_server_and_share() {
    assert_eq!(
        windows_unc_share_source(r"\\?\UNC\Tower\Models\huggingface\hub").as_deref(),
        Some("//Tower/Models")
    );
    assert_eq!(
        windows_unc_share_source(r"\\tower\Models").as_deref(),
        Some("//tower/Models")
    );
    for local in [
        r"\\?\C:\models\hub",
        r"C:\models\hub",
        r"\\.\pipe\x",
        r"\\?\UNC\tower",
    ] {
        assert_eq!(windows_unc_share_source(local), None, "{local}");
    }
}

/// A binding recorded with the native identity of a share, before shares had their own, keeps
/// probing as available while that native identity holds; any other identity still fails closed.
#[cfg(all(unix, not(target_os = "macos")))]
#[test]
fn a_pre_network_identity_binding_still_matches_its_native_identity() {
    let temp = TempDir::new().unwrap();
    let canonical = std::fs::canonicalize(temp.path()).unwrap();
    let native = native_physical_identity(&canonical).unwrap();
    let observed = ExternalLibraryPhysicalIdentity {
        volume_id: "network-share:smb:tower/models".to_owned(),
        directory_id: network_share_directory_id(&canonical),
    };
    let binding = |physical_identity| ExternalLibraryBinding {
        schema_version: EXTERNAL_LIBRARY_CONTRACT_VERSION,
        configured_path: canonical.clone(),
        canonical_path: canonical.clone(),
        physical_identity,
        bound_at: 0,
    };
    assert!(binds_by_native_identity(
        &canonical,
        &observed,
        &binding(native.clone())
    ));
    let mut other_disk = native;
    other_disk.volume_id = "unix-dev:00000000000000ff".to_owned();
    assert!(!binds_by_native_identity(
        &canonical,
        &observed,
        &binding(other_disk)
    ));
    // A local observation never takes the fallback.
    let local = native_physical_identity(&canonical).unwrap();
    assert!(!binds_by_native_identity(
        &canonical,
        &local,
        &binding(local.clone())
    ));
}

fn requirement(repo: &str, file: &str) -> ExternalArtifactRequirement {
    ExternalArtifactRequirement {
        repository: repo.to_owned(),
        revision: Some(REVISION.to_owned()),
        variant: "default".to_owned(),
        files: vec![PathBuf::from(file)],
        is_primary: true,
    }
}

fn seed_snapshot(root: &Path, repo: &str, file: &str) -> PathBuf {
    let repo = root.join(format!("models--{}", safe_repo_dir_name(repo).unwrap()));
    let snapshot = repo.join("snapshots").join(REVISION);
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::write(snapshot.join(file), b"weights").unwrap();
    snapshot
}

#[test]
fn disconnect_reconnect_preserves_binding_and_receipt_identity() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let (binding, probe) = store
        .bind_or_probe_validated(&library, &requirements)
        .unwrap();
    assert_eq!(probe.status, ExternalLibraryProbeStatus::Available);

    let disconnected = temp.path().join("detached");
    std::fs::rename(&library, &disconnected).unwrap();
    assert_eq!(
        store.probe_bound(&library, &binding).status,
        ExternalLibraryProbeStatus::Unavailable
    );
    assert_eq!(store.load().unwrap(), Some(binding.clone()));

    std::fs::rename(&disconnected, &library).unwrap();
    assert_eq!(
        store.probe_bound(&library, &binding).status,
        ExternalLibraryProbeStatus::Available
    );
}

#[test]
fn binding_and_disconnect_probes_never_mutate_install_receipts() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let receipt_dir = data.join("models").join("owner--model");
    std::fs::create_dir_all(&receipt_dir).unwrap();
    let receipt_path = receipt_dir.join(".sceneworks-download-complete.json");
    let receipt = br#"{"repo":"owner/model","snapshotRevision":"0123456789abcdef0123456789abcdef01234567","resolvedFiles":["model.safetensors"]}"#;
    std::fs::write(&receipt_path, receipt).unwrap();
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let (binding, _) = store
        .bind_or_probe_validated(&library, &requirements)
        .unwrap();
    std::fs::rename(&library, temp.path().join("detached")).unwrap();
    assert_eq!(
        store.probe_bound(&library, &binding).status,
        ExternalLibraryProbeStatus::Unavailable
    );
    assert_eq!(std::fs::read(receipt_path).unwrap(), receipt);
}

#[test]
fn stamped_resolution_is_versioned_and_serde_round_trips_exactly() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let (binding, _) = store
        .bind_or_probe_validated(&library, &requirements)
        .unwrap();
    let resolution = ModelResolution::external_ready(library, binding, requirements).unwrap();
    let serialized = serde_json::to_vec(&resolution).unwrap();
    let decoded: ModelResolution = serde_json::from_slice(&serialized).unwrap();
    assert_eq!(decoded, resolution);
    assert_eq!(decoded.schema_version, EXTERNAL_LIBRARY_CONTRACT_VERSION);
}

#[test]
fn advisory_resolution_must_match_the_durable_binding_ledger_exactly() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let (binding, _) = store
        .bind_or_probe_validated(&library, &requirements)
        .unwrap();
    let mut forged = ModelResolution::external_ready(library, binding, requirements).unwrap();
    forged
        .expected_library
        .as_mut()
        .unwrap()
        .physical_identity
        .directory_id ^= 1;

    let probe = store.probe_resolution(&forged).unwrap();
    assert_eq!(probe.status, ExternalLibraryProbeStatus::IdentityMismatch);
}

#[test]
fn local_ready_remains_available_without_any_source_library() {
    let temp = TempDir::new().unwrap();
    let local = temp.path().join("resolved");
    std::fs::create_dir_all(&local).unwrap();
    std::fs::write(local.join("model.safetensors"), b"local").unwrap();
    let identity = ArtifactIdentity::pinned("owner/model", REVISION, "default").unwrap();
    let artifact = ResolvedModelArtifact {
        schema_version: MODEL_ARTIFACT_CONTRACT_VERSION,
        identity: identity.clone(),
        location: ArtifactLocation::ResolvedLocal {
            root: local.clone(),
        },
        closure: ResolvedBundleClosure::new(vec![ResolvedBundleMember {
            role: ArtifactMemberRole::Primary,
            component_id: None,
            source: identity.clone(),
            tier: None,
            source_subpath: PathBuf::new(),
            destination: PathBuf::new(),
            files: vec![ArtifactFile::new("model.safetensors").unwrap()],
        }])
        .unwrap(),
        provenance: ArtifactProvenance {
            identity,
            fixed_artifact_tier: None,
        },
        completeness: ArtifactCompleteness::Complete,
        availability: ArtifactAvailability::Available,
    };
    let mut source_tier = artifact.clone();
    source_tier.location = ArtifactLocation::SourceLibrary {
        root: local.clone(),
    };
    assert!(ModelResolution::local_ready(source_tier).is_err());

    let resolution = ModelResolution::local_ready(artifact).unwrap();
    let mut forged = resolution.clone();
    forged.configured_library_path = temp.path().join("external");
    assert!(forged.validate().is_err());
    let store = ExternalLibraryBindingStore::new(&temp.path().join("data")).unwrap();
    let probe = store.probe_resolution(&resolution).unwrap();
    assert_eq!(probe.status, ExternalLibraryProbeStatus::Available);
    assert_eq!(probe.observed_path, Some(local));
}

#[test]
fn same_path_reuse_by_an_unrelated_directory_fails_closed() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let (binding, _) = store
        .bind_or_probe_validated(&library, &requirements)
        .unwrap();

    std::fs::rename(&library, temp.path().join("old-library")).unwrap();
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    assert_eq!(
        store.probe_bound(&library, &binding).status,
        ExternalLibraryProbeStatus::IdentityMismatch
    );
}

#[test]
fn unavailable_corequisite_prevents_legacy_binding() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/primary", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let requirements = vec![
        requirement("owner/primary", "model.safetensors"),
        ExternalArtifactRequirement {
            is_primary: false,
            ..requirement("owner/encoder", "encoder.safetensors")
        },
    ];
    assert!(store
        .bind_or_probe_validated(&library, &requirements)
        .is_err());
    assert!(store.load().unwrap().is_none());
}

#[test]
fn exact_requirement_rejects_traversal_and_snapshot_ambiguity() {
    let temp = TempDir::new().unwrap();
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let traversal = ExternalArtifactRequirement {
        files: vec![PathBuf::from("../outside")],
        ..requirement("owner/model", "model.safetensors")
    };
    assert!(validate_requirements_at_root(&library, &[traversal]).is_err());

    let legacy = ExternalArtifactRequirement {
        revision: None,
        ..requirement("owner/model", "model.safetensors")
    };
    let second = library
        .join("models--owner--model")
        .join("snapshots")
        .join("fedcba9876543210fedcba9876543210fedcba98");
    std::fs::create_dir_all(&second).unwrap();
    std::fs::write(second.join("model.safetensors"), b"other").unwrap();
    assert!(validate_requirements_at_root(&library, &[legacy]).is_err());
}

#[test]
fn source_session_cleanup_is_exact_and_never_touches_external_bytes() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    let snapshot = seed_snapshot(&library, "owner/model", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let (binding, _) = store
        .bind_or_probe_validated(&library, &requirements)
        .unwrap();
    let resolution =
        ModelResolution::external_ready(library.clone(), binding, requirements).unwrap();

    let session = ExternalSourceSession::begin(&data, &resolution).unwrap();
    let staging = session.staging_root().to_path_buf();
    let unrelated = data.join("models").join("unrelated.partial");
    std::fs::write(staging.join("owned.partial"), b"partial").unwrap();
    std::fs::write(&unrelated, b"keep").unwrap();
    drop(session);

    assert!(!staging.exists());
    assert_eq!(std::fs::read(unrelated).unwrap(), b"keep");
    assert_eq!(
        std::fs::read(snapshot.join("model.safetensors")).unwrap(),
        b"weights"
    );
}

#[cfg(unix)]
#[test]
fn source_session_cleanup_never_follows_a_replaced_staging_symlink() {
    use std::os::unix::fs::symlink;
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let (binding, _) = store
        .bind_or_probe_validated(&library, &requirements)
        .unwrap();
    let resolution = ModelResolution::external_ready(library, binding, requirements).unwrap();
    let session = ExternalSourceSession::begin(&data, &resolution).unwrap();
    let staging = session.staging_root().to_path_buf();
    let outside = temp.path().join("outside");
    std::fs::create_dir(&outside).unwrap();
    std::fs::write(outside.join("sentinel"), b"keep").unwrap();
    std::fs::remove_dir(&staging).unwrap();
    symlink(&outside, &staging).unwrap();

    drop(session);

    assert_eq!(std::fs::read(outside.join("sentinel")).unwrap(), b"keep");
}

#[cfg(windows)]
#[test]
fn windows_source_session_cleanup_never_follows_a_replaced_staging_junction() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let (binding, _) = store
        .bind_or_probe_validated(&library, &requirements)
        .unwrap();
    let resolution = ModelResolution::external_ready(library, binding, requirements).unwrap();
    let session = ExternalSourceSession::begin(&data, &resolution).unwrap();
    let staging = session.staging_root().to_path_buf();
    let outside = temp.path().join("outside");
    std::fs::create_dir(&outside).unwrap();
    std::fs::write(outside.join("sentinel"), b"keep").unwrap();
    std::fs::remove_dir(&staging).unwrap();
    let output = std::process::Command::new("cmd")
        .args(["/D", "/C", "mklink", "/J"])
        .arg(&staging)
        .arg(&outside)
        .output()
        .expect("create staging junction");
    assert!(
        output.status.success(),
        "mklink /J failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    drop(session);

    assert_eq!(std::fs::read(outside.join("sentinel")).unwrap(), b"keep");
    if staging.exists() {
        std::fs::remove_dir(staging).unwrap();
    }
}

#[cfg(unix)]
#[test]
fn normal_hugging_face_snapshot_blob_symlinks_remain_supported() {
    use std::os::unix::fs::symlink;
    let temp = TempDir::new().unwrap();
    let library = temp.path().join("external-hf");
    let repo = library.join("models--owner--model");
    let snapshot = repo.join("snapshots").join(REVISION);
    let blobs = repo.join("blobs");
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::write(blobs.join("abc123"), b"weights").unwrap();
    symlink("../../blobs/abc123", snapshot.join("model.safetensors")).unwrap();

    validate_requirements_at_root(&library, &[requirement("owner/model", "model.safetensors")])
        .unwrap();
}

/// The full typed lifecycle through the ONE resolver: ready → disconnected (typed, installed
/// state and receipts intact) → reconnected (ready again) → component removed while connected
/// (incomplete, not unavailable). Every catalog row, preflight, and the worker guard read these
/// states from this single function.
#[test]
fn resolver_walks_ready_unavailable_reconnected_and_incomplete_states() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    let snapshot = seed_snapshot(&library, "owner/model", "model.safetensors");
    let requirements = vec![requirement("owner/model", "model.safetensors")];

    let ready = resolve_model_availability(&data, &library, &requirements, true, &[]);
    assert_eq!(ready.availability, ModelAvailability::ExternalReady);
    ready.validate().unwrap();
    let binding = ready.expected_library.clone().unwrap();

    // Disconnect: installed identity (requirements + binding) is preserved, availability is the
    // typed unavailable condition, and nothing rewrote the binding ledger.
    let detached = temp.path().join("detached");
    std::fs::rename(&library, &detached).unwrap();
    let unavailable = resolve_model_availability(&data, &library, &requirements, true, &[]);
    assert_eq!(
        unavailable.availability,
        ModelAvailability::InstalledExternalUnavailable
    );
    assert_eq!(unavailable.expected_library.as_ref(), Some(&binding));
    assert_eq!(unavailable.requirements, requirements);
    unavailable.validate().unwrap();

    // Reconnect the SAME volume/path: availability returns to ready under the original binding.
    std::fs::rename(&detached, &library).unwrap();
    let reconnected = resolve_model_availability(&data, &library, &requirements, true, &[]);
    assert_eq!(reconnected.availability, ModelAvailability::ExternalReady);
    assert_eq!(reconnected.expected_library.as_ref(), Some(&binding));

    // Remove one required component while the library stays connected: this is a stale/incomplete
    // install, NOT a library disconnect — the two conditions must never blur.
    std::fs::remove_file(snapshot.join("model.safetensors")).unwrap();
    let incomplete = resolve_model_availability(&data, &library, &requirements, true, &[]);
    assert_eq!(incomplete.availability, ModelAvailability::Incomplete);
    assert!(incomplete.expected_library.is_none());
}

/// Install evidence gates the typed disconnect state when no binding exists yet. A declared-only
/// closure (manifest identity, no receipts) with no library present was never installed: Missing,
/// so the established download path is preserved. A receipt-backed closure in the same situation
/// is the pre-binding upgrade path — the receipts prove the install, so it is the typed
/// unavailable condition, never a silent re-download.
#[test]
fn without_a_binding_only_receipt_evidence_can_prove_installed_but_unavailable() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("never-mounted");
    let requirements = vec![requirement("owner/model", "model.safetensors")];

    let declared_only = resolve_model_availability(&data, &library, &requirements, false, &[]);
    assert_eq!(declared_only.availability, ModelAvailability::Missing);
    assert!(declared_only.expected_library.is_none());

    let receipt_backed = resolve_model_availability(&data, &library, &requirements, true, &[]);
    assert_eq!(
        receipt_backed.availability,
        ModelAvailability::InstalledExternalUnavailable
    );
}

/// With a durable binding present and the volume disconnected, the typed unavailable state still
/// requires install evidence for THE MODEL, not merely for the library: a receipt-less legacy
/// install whose exact closure was validated while connected (the validated-closures ledger) stays
/// installed-but-unavailable, while a declared-exact model that was never installed resolves
/// Missing — the binding of an unrelated model must not misrepresent it as installed, 503 its
/// submissions, or typed-fail its established install path.
#[test]
fn with_a_binding_only_receipted_or_ledger_validated_closures_read_unavailable() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    // Legacy install: present in the library, NO download receipt anywhere. Validating it while
    // connected binds the library and records the closure in the ledger.
    seed_snapshot(&library, "owner/legacy", "legacy.safetensors");
    let legacy = vec![requirement("owner/legacy", "legacy.safetensors")];
    let ready = resolve_model_availability(&data, &library, &legacy, false, &[]);
    assert_eq!(ready.availability, ModelAvailability::ExternalReady);
    // Never-installed sibling: declared-exact manifest identity only, no files, no receipt.
    let never_installed = vec![requirement("owner/never-installed", "missing.safetensors")];

    std::fs::rename(&library, temp.path().join("detached")).unwrap();

    let legacy_offline = resolve_model_availability(&data, &library, &legacy, false, &[]);
    assert_eq!(
        legacy_offline.availability,
        ModelAvailability::InstalledExternalUnavailable,
        "a ledger-validated receipt-less install must never degrade to Missing on disconnect"
    );
    let never_installed_offline =
        resolve_model_availability(&data, &library, &never_installed, false, &[]);
    assert_eq!(
        never_installed_offline.availability,
        ModelAvailability::Missing,
        "an unrelated model's binding must not manufacture installed-but-unavailable"
    );

    // Reconnect: the ledger-validated install returns to ready under the original binding.
    std::fs::rename(temp.path().join("detached"), &library).unwrap();
    let reconnected = resolve_model_availability(&data, &library, &legacy, false, &[]);
    assert_eq!(reconnected.availability, ModelAvailability::ExternalReady);
    assert_eq!(
        reconnected.expected_library, ready.expected_library,
        "reconnecting the same volume preserves the original binding"
    );
}

/// An empty requirement closure means no durable install identity: the resolver reports Missing
/// (preserving established download behavior) and never invents a binding.
#[test]
fn resolver_reports_missing_for_an_empty_closure_without_binding() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    let missing = resolve_model_availability(&data, &library, &[], false, &[]);
    assert_eq!(missing.availability, ModelAvailability::Missing);
    assert!(missing.expected_library.is_none());
    missing.validate().unwrap();
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    assert!(store.load().unwrap().is_none());
}

fn covering_local_artifact(root: &Path) -> ResolvedModelArtifact {
    std::fs::create_dir_all(root).unwrap();
    std::fs::write(root.join("model.safetensors"), b"local").unwrap();
    let identity = ArtifactIdentity::pinned("owner/model", REVISION, "default").unwrap();
    ResolvedModelArtifact {
        schema_version: MODEL_ARTIFACT_CONTRACT_VERSION,
        identity: identity.clone(),
        location: ArtifactLocation::ResolvedLocal {
            root: root.to_path_buf(),
        },
        closure: ResolvedBundleClosure::new(vec![ResolvedBundleMember {
            role: ArtifactMemberRole::Primary,
            component_id: None,
            source: identity.clone(),
            tier: None,
            source_subpath: PathBuf::new(),
            destination: PathBuf::new(),
            files: vec![ArtifactFile::new("model.safetensors").unwrap()],
        }])
        .unwrap(),
        provenance: ArtifactProvenance {
            identity,
            fixed_artifact_tier: None,
        },
        completeness: ArtifactCompleteness::Complete,
        availability: ArtifactAvailability::Available,
    }
}

/// A covering app-owned resolved-local artifact wins over any external state — including a
/// disconnected library — and an artifact for a DIFFERENT variant never covers the selection.
#[test]
fn resolver_prefers_covering_local_artifact_and_rejects_variant_mismatch() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let artifact = covering_local_artifact(&temp.path().join("resolved"));

    // Library never existed / is unavailable: local artifact still resolves LocalReady.
    let local = resolve_model_availability(
        &data,
        &library,
        &requirements,
        true,
        std::slice::from_ref(&artifact),
    );
    assert_eq!(local.availability, ModelAvailability::LocalReady);
    local.validate().unwrap();

    // Same repository but a different selected variant: the artifact must NOT cover it —
    // completeness is judged against the exact selected variant closure.
    let mut q8 = requirements.clone();
    q8[0].variant = "q8".to_owned();
    let not_covered = resolve_model_availability(&data, &library, &q8, true, &[artifact]);
    assert_ne!(not_covered.availability, ModelAvailability::LocalReady);
}

#[cfg(unix)]
#[test]
fn source_file_symlink_must_remain_inside_the_same_repository() {
    use std::os::unix::fs::symlink;
    let temp = TempDir::new().unwrap();
    let library = temp.path().join("external-hf");
    let snapshot = seed_snapshot(&library, "owner/model", "placeholder");
    let outside = temp.path().join("outside.safetensors");
    std::fs::write(&outside, b"outside").unwrap();
    symlink(&outside, snapshot.join("model.safetensors")).unwrap();
    assert!(validate_requirements_at_root(
        &library,
        &[requirement("owner/model", "model.safetensors")]
    )
    .is_err());
}

// ---------------------------------------------------------------------------------------------
// Relocation (sc-19709). `bind_or_probe_validated` never replaces a binding, which is what makes a
// different volume at the same path fail closed; `relocate_binding` is the one deliberate escape
// hatch, and every test below exists to keep it from becoming a way to bind the WRONG volume.
// ---------------------------------------------------------------------------------------------

/// A durable download receipt for `repo` — install evidence that exists WITHOUT any binding or
/// validated-closure record, which is the state every relocation check has to survive.
fn write_download_receipt(data_dir: &Path, repo: &str, file: &str) {
    let managed = data_dir
        .join("models")
        .join(crate::model_artifacts::artifact_selection::safe_download_dir(repo));
    std::fs::create_dir_all(&managed).unwrap();
    std::fs::write(
        managed.join(".sceneworks-download-complete.json"),
        serde_json::to_vec(&serde_json::json!({
            "receipts": [{
                "repo": repo,
                "variant": "default",
                "resolvedFiles": [file],
                "snapshotRevision": REVISION,
            }]
        }))
        .unwrap(),
    )
    .unwrap();
}

fn copy_test_tree(source: &Path, destination: &Path) {
    std::fs::create_dir_all(destination).unwrap();
    for entry in std::fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let target = destination.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_test_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// The terminal campaign copies both app-data and HF_HOME into an isolated tuple root. The copied
/// receipt and closure ledgers still name the source library's physical directory by design: byte
/// copying must not silently make a different path/volume trusted. The public relocation producer
/// is the only transition that can adopt the already-complete copy without weakening that guard.
#[test]
fn copied_receipts_require_validated_relocation_before_the_copied_library_is_ready() {
    let temp = TempDir::new().unwrap();
    let source_data = temp.path().join("source-data");
    let source_library = temp.path().join("source-hf").join("hub");
    seed_snapshot(&source_library, "owner/model", "model.safetensors");
    write_download_receipt(&source_data, "owner/model", "model.safetensors");
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    assert_eq!(
        resolve_model_availability(&source_data, &source_library, &requirements, true, &[])
            .availability,
        ModelAvailability::ExternalReady
    );

    let copied_data = temp.path().join("tuple-data");
    let copied_library = temp.path().join("tuple-hf").join("hub");
    copy_test_tree(&source_data, &copied_data);
    copy_test_tree(&source_library, &copied_library);
    let mismatched =
        resolve_model_availability(&copied_data, &copied_library, &requirements, true, &[]);
    assert_eq!(
        mismatched.availability,
        ModelAvailability::InstalledExternalUnavailable
    );
    assert!(
        mismatched.library_present,
        "the copied library exists but its path/physical identity is not the receipted source"
    );

    let copied_store = ExternalLibraryBindingStore::new(&copied_data).unwrap();
    copied_store.relocate_binding(&copied_library).unwrap();
    assert_eq!(
        resolve_model_availability(&copied_data, &copied_library, &requirements, true, &[])
            .availability,
        ModelAvailability::ExternalReady
    );

    let mut tampered = copied_store.load().unwrap().unwrap();
    tampered.physical_identity.volume_id = "tampered-volume".to_owned();
    copied_store.write_unlocked(&tampered).unwrap();
    let refused =
        resolve_model_availability(&copied_data, &copied_library, &requirements, true, &[]);
    assert_eq!(
        refused.availability,
        ModelAvailability::InstalledExternalUnavailable
    );
    assert!(
        refused.library_present,
        "a present library with a tampered volume identity must fail closed"
    );
}

/// Nothing installed means nothing can be orphaned and nothing to check a candidate against: an
/// EMPTY directory (no `models--*` layout at all) binds as a fresh cache home, and the recorded
/// identity is then what every later install is judged against — the Settings "change model
/// library" path for a user who has not downloaded anything yet.
#[test]
fn relocation_binds_a_plain_directory_when_there_is_no_install_evidence() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let candidate = temp.path().join("fresh-cache").join("hub");
    std::fs::create_dir_all(&candidate).unwrap();

    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    assert!(!store.has_install_evidence().unwrap());
    store.validate_relocation(&candidate).unwrap();
    let binding = store.relocate_binding(&candidate).unwrap();
    assert_eq!(binding.canonical_path, candidate.canonicalize().unwrap());
    assert_eq!(store.load().unwrap(), Some(binding.clone()));
    assert_eq!(
        probe_binding(&candidate, &binding).status,
        ExternalLibraryProbeStatus::Available
    );
    // A later install at that root is judged against the binding just written, not a fresh one.
    seed_snapshot(&candidate, "owner/model", "model.safetensors");
    let (bound, probe) = store
        .bind_or_probe_validated(
            &candidate,
            &[requirement("owner/model", "model.safetensors")],
        )
        .unwrap();
    assert_eq!(bound.physical_identity, binding.physical_identity);
    assert_eq!(probe.status, ExternalLibraryProbeStatus::Available);
    assert!(store.has_install_evidence().unwrap());
}

/// The sc-21389 field failure: the per-tier delete reclaims a quant tier's bytes but never rewrites
/// the download receipt (or prunes the ledger), so a real library legitimately lacks WHOLE variants
/// its evidence records. Relocation must read that as drift — the repo proves itself through its
/// other, fully present tier — not as a wrong folder.
#[test]
fn relocation_tolerates_a_receipted_tier_the_app_deleted() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("moved").join("hub");
    // The library carries the bf16 tier; the q4 tier was reclaimed (its files simply do not
    // exist), yet BOTH tiers are still receipted. (`seed_snapshot` writes flat files; a quant
    // tier is a subdirectory, so lay it out directly.)
    let seeded = library
        .join(format!(
            "models--{}",
            safe_repo_dir_name("owner/model").unwrap()
        ))
        .join("snapshots")
        .join(REVISION);
    std::fs::create_dir_all(seeded.join("bf16")).unwrap();
    std::fs::write(seeded.join("bf16/model.safetensors"), b"weights").unwrap();
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let q4 = ExternalArtifactRequirement {
        variant: "q4".to_owned(),
        files: vec![
            PathBuf::from("q4/model.safetensors"),
            PathBuf::from("q4/README.md"),
        ],
        ..requirement("owner/model", "bf16/model.safetensors")
    };
    store
        .bind_or_probe_validated(
            &library,
            &[requirement("owner/model", "bf16/model.safetensors")],
        )
        .unwrap();
    let mut with_stale_q4 = temp.path().join("data").join("models");
    with_stale_q4.push(".sceneworks-external-library-closures.json");
    // Append the stale q4 closure the way history did: it was validated once, then the tier was
    // deleted from disk. Writing it through the file keeps the store's own append path honest.
    let mut ledger: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&with_stale_q4).unwrap()).unwrap();
    ledger["closures"]
        .as_array_mut()
        .unwrap()
        .push(serde_json::to_value(vec![q4.clone()]).unwrap());
    std::fs::write(&with_stale_q4, serde_json::to_vec(&ledger).unwrap()).unwrap();

    // The deleted tier alone must not refuse the true library…
    store.validate_relocation(&library).unwrap();
    store.relocate_binding(&library).unwrap();

    // …but a TORN tier still does, even with the healthy sibling present: tier reclaim never
    // leaves partial files, so partial content stays the wrong-folder signal.
    let snapshot = library
        .join("models--owner--model")
        .join("snapshots")
        .join(REVISION);
    std::fs::create_dir_all(snapshot.join("q4")).unwrap();
    std::fs::write(snapshot.join("q4/README.md"), b"docs").unwrap();
    let error = store.validate_relocation(&library).unwrap_err();
    assert_eq!(
        error,
        LibraryRelocationError::Rejected(LibraryRelocationRejection::MissingInstalledModels {
            repositories: vec!["owner/model".to_owned()],
        })
    );
}

/// A repository whose EVERY evidence requirement is absent is still the wrong-folder signal:
/// deleted-tier tolerance needs the repo to prove itself through some fully present variant.
#[test]
fn relocation_still_refuses_a_repository_that_is_entirely_absent() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("original").join("hub");
    seed_snapshot(&library, "owner/model", "model.safetensors");
    seed_snapshot(&library, "owner/other", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    store
        .bind_or_probe_validated(&library, &[requirement("owner/model", "model.safetensors")])
        .unwrap();
    store
        .bind_or_probe_validated(&library, &[requirement("owner/other", "model.safetensors")])
        .unwrap();

    // A candidate carrying only ONE of the two recorded models: the other repo is wholly absent,
    // with no present sibling variant to explain it as tier reclaim.
    let decoy = temp.path().join("decoy").join("hub");
    seed_snapshot(&decoy, "owner/model", "model.safetensors");
    let error = store.validate_relocation(&decoy).unwrap_err();
    assert_eq!(
        error,
        LibraryRelocationError::Rejected(LibraryRelocationRejection::MissingInstalledModels {
            repositories: vec!["owner/other".to_owned()],
        })
    );
}

/// The fresh-home shape: a plain folder is the cache home (its `hub` child is the library root);
/// a folder named `hub` is the library root (its parent the home). No layout is required.
#[test]
fn resolve_fresh_cache_home_pairs_home_and_hub_without_a_layout() {
    let temp = TempDir::new().unwrap();
    let home = temp.path().join("fresh");
    std::fs::create_dir_all(home.join("hub")).unwrap();
    assert_eq!(
        resolve_fresh_cache_home(&home).unwrap(),
        RelocationTarget {
            library_root: home.join("hub"),
            hf_home: home.clone(),
        }
    );
    assert_eq!(
        resolve_fresh_cache_home(&home.join("hub")).unwrap(),
        RelocationTarget {
            library_root: home.join("hub"),
            hf_home: home.clone(),
        }
    );
    assert_eq!(
        resolve_fresh_cache_home(&temp.path().join("absent")).unwrap_err(),
        LibraryRelocationRejection::NotADirectory
    );
}

/// THE fail-open this exists to prevent. Evidence can be RECEIPTS ONLY — an install that predates
/// the validated-closure ledger, or one never validated on a bound library. Judging the candidate
/// against the ledger alone would find nothing to check, so any directory with a single `models--*`
/// child would validate vacuously and capture the binding.
#[test]
fn relocation_checks_receipt_evidence_even_with_an_empty_ledger() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    write_download_receipt(&data, "owner/model", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    assert!(
        store.validated_closures().unwrap().is_empty(),
        "this test is only meaningful while the ledger is empty"
    );

    let decoy = temp.path().join("decoy").join("hub");
    std::fs::create_dir_all(&decoy).unwrap();
    seed_snapshot(&decoy, "someone/unrelated", "model.safetensors");
    assert_eq!(
        store.relocate_binding(&decoy).unwrap_err(),
        LibraryRelocationError::Rejected(LibraryRelocationRejection::MissingInstalledModels {
            repositories: vec!["owner/model".to_owned()],
        })
    );
    assert!(store.load().unwrap().is_none(), "a refusal writes nothing");

    // The library that actually holds the receipted install is adopted.
    let moved = temp.path().join("moved").join("hub");
    std::fs::create_dir_all(&moved).unwrap();
    seed_snapshot(&moved, "owner/model", "model.safetensors");
    let binding = store.relocate_binding(&moved).unwrap();
    assert_eq!(
        binding.canonical_path,
        std::fs::canonicalize(&moved).unwrap()
    );
}

/// A legacy receipt with no recorded variant is the `default` variant, exactly as
/// `receipt_requirements_for_model` reads it — otherwise a pre-variant install would contribute no
/// evidence and reopen the same fail-open.
#[test]
fn a_variant_less_legacy_receipt_still_counts_as_evidence() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let managed = data
        .join("models")
        .join(crate::model_artifacts::artifact_selection::safe_download_dir("owner/legacy"));
    std::fs::create_dir_all(&managed).unwrap();
    std::fs::write(
        managed.join(".sceneworks-download-complete.json"),
        serde_json::to_vec(&serde_json::json!({
            "receipts": [{
                "repo": "owner/legacy",
                "resolvedFiles": ["legacy.safetensors"],
                "snapshotRevision": REVISION,
            }]
        }))
        .unwrap(),
    )
    .unwrap();

    let decoy = temp.path().join("decoy").join("hub");
    std::fs::create_dir_all(&decoy).unwrap();
    seed_snapshot(&decoy, "someone/unrelated", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    assert_eq!(
        store.relocate_binding(&decoy).unwrap_err(),
        LibraryRelocationError::Rejected(LibraryRelocationRejection::MissingInstalledModels {
            repositories: vec!["owner/legacy".to_owned()],
        })
    );
}

/// A library that holds SOME of what is installed is still the wrong library: accepting it would
/// silently orphan the rest. Every missing repository is named, so the guidance is actionable.
#[test]
fn relocation_refuses_a_partial_library_and_names_what_is_missing() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let original = temp.path().join("original").join("hub");
    std::fs::create_dir_all(&original).unwrap();
    seed_snapshot(&original, "owner/one", "model.safetensors");
    seed_snapshot(&original, "owner/two", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    // Both closures validated on the bound library, so both are in the ledger.
    store
        .bind_or_probe_validated(&original, &[requirement("owner/one", "model.safetensors")])
        .unwrap();
    store
        .bind_or_probe_validated(&original, &[requirement("owner/two", "model.safetensors")])
        .unwrap();
    // A receipt for a third install with no ledger record at all.
    write_download_receipt(&data, "owner/three", "model.safetensors");

    let partial = temp.path().join("partial").join("hub");
    std::fs::create_dir_all(&partial).unwrap();
    seed_snapshot(&partial, "owner/one", "model.safetensors");
    match store.relocate_binding(&partial).unwrap_err() {
        LibraryRelocationError::Rejected(LibraryRelocationRejection::MissingInstalledModels {
            repositories,
        }) => assert_eq!(repositories, ["owner/three", "owner/two"]),
        other => panic!("expected a missing-models refusal, got {other:?}"),
    }
}

/// The dry run answers identically and writes nothing — neither a binding nor a ledger byte — which
/// is what lets the client validate before it persists its own copy of the location.
#[test]
fn validate_relocation_answers_like_the_real_call_and_writes_nothing() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let original = temp.path().join("original").join("hub");
    std::fs::create_dir_all(&original).unwrap();
    seed_snapshot(&original, "owner/model", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    store
        .bind_or_probe_validated(
            &original,
            &[requirement("owner/model", "model.safetensors")],
        )
        .unwrap();
    let binding_before = store.load().unwrap();
    let closures_before = store.validated_closures().unwrap();

    let moved = temp.path().join("moved").join("hub");
    std::fs::create_dir_all(moved.parent().unwrap()).unwrap();
    std::fs::rename(&original, &moved).unwrap();
    store.validate_relocation(&moved).unwrap();
    assert_eq!(store.load().unwrap(), binding_before);
    assert_eq!(store.validated_closures().unwrap(), closures_before);

    let unrelated = temp.path().join("holiday-photos");
    std::fs::create_dir_all(&unrelated).unwrap();
    assert_eq!(
        store.validate_relocation(&unrelated).unwrap_err(),
        LibraryRelocationError::Rejected(LibraryRelocationRejection::NotAModelLibrary)
    );
    assert_eq!(store.load().unwrap(), binding_before);
}

/// The TOCTOU re-check: the closure walk touches many files and can race an unmount/remount, so the
/// exact canonical path AND physical identity must still hold after validation. Asserted on the
/// pure comparison, because the race itself cannot be scheduled deterministically in a test.
#[test]
fn relocation_requires_the_identity_to_hold_across_the_closure_walk() {
    let path = PathBuf::from("/Volumes/Models/hf/hub");
    let other = PathBuf::from("/Volumes/Models 1/hf/hub");
    let identity = ExternalLibraryPhysicalIdentity {
        volume_id: "volume-a".to_owned(),
        directory_id: 7,
    };
    let remounted = ExternalLibraryPhysicalIdentity {
        volume_id: "volume-b".to_owned(),
        directory_id: 7,
    };
    assert!(relocation_identity_held(&path, &path, &identity, &identity));
    assert!(!relocation_identity_held(
        &path, &other, &identity, &identity
    ));
    assert!(!relocation_identity_held(
        &path, &path, &identity, &remounted
    ));
}

/// Relocation replaces the ONE durable binding, so a resolution stamped against the old library —
/// the copy a worker is still carrying with an in-flight job — must stop validating rather than be
/// silently accepted against the new volume. It fails closed as an identity mismatch.
#[test]
fn a_resolution_stamped_before_relocation_no_longer_matches_the_binding() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let original = temp.path().join("original").join("hub");
    std::fs::create_dir_all(&original).unwrap();
    seed_snapshot(&original, "owner/model", "model.safetensors");
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let (old_binding, _) = store
        .bind_or_probe_validated(&original, &requirements)
        .unwrap();
    let stamped =
        ModelResolution::external_ready(original.clone(), old_binding, requirements.clone())
            .unwrap();

    let moved = temp.path().join("moved").join("hub");
    std::fs::create_dir_all(moved.parent().unwrap()).unwrap();
    std::fs::rename(&original, &moved).unwrap();
    store.relocate_binding(&moved).unwrap();

    assert_eq!(
        store.probe_resolution(&stamped).unwrap().status,
        ExternalLibraryProbeStatus::IdentityMismatch,
    );
    // Install evidence is untouched by relocation: nothing is redownloaded and nothing is lost.
    assert_eq!(
        store.validated_closures().unwrap(),
        vec![canonical_requirement_closure(&requirements)]
    );
}

/// The full identity matrix behind `probe_binding` (sc-19709). CANONICAL PATH + VOLUME IDENTITY are
/// the authority; the lexical name the library is configured as is not.
///
/// The case that forced this: `~/.cache/huggingface/hub` is a symlink to a real external drive, so
/// an operator who configures the drive directly — the intended way to use an external library —
/// was handing the app a second NAME for the library it had already bound. Comparing names first
/// made that an identity mismatch, which pinned every receipt-backed model to
/// `installed_external_unavailable` and pushed every other one back onto the download path, for a
/// library that was sitting right there.
#[cfg(unix)]
#[test]
fn an_alias_of_the_bound_library_probes_available_while_real_changes_still_fail_closed() {
    use std::os::unix::fs::symlink;
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let real = temp.path().join("Volumes").join("Models").join("hub");
    std::fs::create_dir_all(&real).unwrap();
    seed_snapshot(&real, "owner/model", "model.safetensors");
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let (binding, _) = store.bind_or_probe_validated(&real, &requirements).unwrap();

    // 1. Same lexical name → available (unchanged behavior).
    assert_eq!(
        probe_binding(&real, &binding).status,
        ExternalLibraryProbeStatus::Available
    );

    // 2. DIFFERENT lexical name, same canonical path, same volume: the symlink an HF cache home
    //    normally is. Provably the same directory, so it must be available.
    let alias_home = temp.path().join("home-cache");
    std::fs::create_dir_all(&alias_home).unwrap();
    let alias = alias_home.join("hub");
    symlink(&real, &alias).unwrap();
    assert_eq!(
        probe_binding(&alias, &binding).status,
        ExternalLibraryProbeStatus::Available,
        "a symlink to the bound library is the SAME library"
    );

    // 3. Different lexical name AND different canonical path → still a mismatch.
    let other = temp.path().join("other").join("hub");
    std::fs::create_dir_all(&other).unwrap();
    assert_eq!(
        probe_binding(&other, &binding).status,
        ExternalLibraryProbeStatus::IdentityMismatch
    );

    // 4. Same canonical path, DIFFERENT recorded volume identity — the decoy remounted where the
    //    real drive was. The identity half of the comparison is what catches this.
    let decoy_binding = ExternalLibraryBinding {
        physical_identity: ExternalLibraryPhysicalIdentity {
            volume_id: "some-other-volume".to_owned(),
            directory_id: binding.physical_identity.directory_id,
        },
        ..binding.clone()
    };
    assert_eq!(
        probe_binding(&real, &decoy_binding).status,
        ExternalLibraryProbeStatus::IdentityMismatch,
        "the same path on a different volume must never read available"
    );

    // 5. A missing configured root is unavailable (disconnected), not a mismatch.
    assert_eq!(
        probe_binding(&temp.path().join("never-mounted"), &binding).status,
        ExternalLibraryProbeStatus::Unavailable
    );
}

/// End to end on the resolver: switching the configured library from the symlink to the drive it
/// points at keeps every installed model ready, with no user action, no re-download, and no typed
/// disconnect. The ledger quietly records the name now in use so the rest of the seam — stamped
/// resolutions, the worker's pre-loader guard — keeps its `configured_path` invariant.
#[cfg(unix)]
#[test]
fn configuring_the_drive_directly_instead_of_its_symlink_stays_ready() {
    use std::os::unix::fs::symlink;
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let real = temp.path().join("Volumes").join("Models").join("hub");
    std::fs::create_dir_all(&real).unwrap();
    seed_snapshot(&real, "owner/model", "model.safetensors");
    let alias_home = temp.path().join("home-cache");
    std::fs::create_dir_all(&alias_home).unwrap();
    let alias = alias_home.join("hub");
    symlink(&real, &alias).unwrap();
    let requirements = vec![requirement("owner/model", "model.safetensors")];

    // Bound while configured through the symlink, as an existing install would be.
    let through_symlink = resolve_model_availability(&data, &alias, &requirements, true, &[]);
    assert_eq!(
        through_symlink.availability,
        ModelAvailability::ExternalReady
    );

    // The operator now configures the drive directly. Same library, so it stays ready.
    let direct = resolve_model_availability(&data, &real, &requirements, true, &[]);
    assert_eq!(
        direct.availability,
        ModelAvailability::ExternalReady,
        "the same library under its real path must not read as a different one"
    );
    direct.validate().unwrap();
    let binding = direct.expected_library.as_ref().unwrap();
    assert_eq!(
        binding.configured_path, real,
        "the ledger records the name now in use, so stamped resolutions stay valid"
    );
    assert_eq!(
        binding.canonical_path,
        std::fs::canonicalize(&real).unwrap()
    );

    // And back again: neither name is privileged.
    let back = resolve_model_availability(&data, &alias, &requirements, true, &[]);
    assert_eq!(back.availability, ModelAvailability::ExternalReady);
}

/// A library that is PRESENT but whose identity disagrees is a different problem from a
/// disconnected one, and it is not fixed by reconnecting anything. The resolution says so, which is
/// what lets the prompt lead with "choose the library" instead of "reconnect the drive" — the state
/// was otherwise a dead end with no path out the user could find.
#[test]
fn a_present_but_mismatched_library_is_flagged_separately_from_a_disconnected_one() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let ready = resolve_model_availability(&data, &library, &requirements, true, &[]);
    assert_eq!(ready.availability, ModelAvailability::ExternalReady);

    // Disconnected: the configured root is gone.
    let detached = temp.path().join("detached");
    std::fs::rename(&library, &detached).unwrap();
    let disconnected = resolve_model_availability(&data, &library, &requirements, true, &[]);
    assert_eq!(
        disconnected.availability,
        ModelAvailability::InstalledExternalUnavailable
    );
    assert!(
        !disconnected.library_present,
        "a disconnected drive is not present"
    );

    // Present but different: an unrelated directory now occupies the configured path.
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/model", "model.safetensors");
    let mismatched = resolve_model_availability(&data, &library, &requirements, true, &[]);
    assert_eq!(
        mismatched.availability,
        ModelAvailability::InstalledExternalUnavailable
    );
    assert!(
        mismatched.library_present,
        "a browsable library with the wrong identity must be distinguishable from a missing one"
    );
    assert!(
        ExternalLibraryUnavailableContext::from_resolution("m", None, &mismatched).library_present,
        "the typed context the prompt reads must carry the same distinction"
    );
}

/// The availability decision must not re-read the artifact it admits (sc-19712 F-3 residue).
///
/// `resolve_model_availability` is what a job submission's preflight and every catalog row call.
/// Rung 1 built its answer through `ModelResolution::local_ready`, which re-hashed the whole
/// closure — one full content pass per submission, measured at ~175 s on a 5.65 GB bundle at the
/// observed software-SHA rate, scaling to roughly half an hour at the 64 GiB default budget. It is
/// invisible on a small fixture, so this is asserted as an OPERATION COUNT rather than a duration:
/// the fixture's file carries a correct recorded digest, so a re-read would succeed and only the
/// counter can tell that it happened.
///
/// The digest is deliberately CORRECT. The property under test is the absence of the read, not the
/// absence of a failure — a deliberately wrong digest would also red under mutation, but for the
/// wrong reason, and would still pass if someone replaced the hash pass with a different one.
#[test]
fn the_availability_decision_never_re_reads_the_artifact_it_admits() {
    use crate::model_artifacts::observe_content_hashes;
    use sha2::{Digest, Sha256};

    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let local = temp.path().join("resolved");
    std::fs::create_dir_all(&local).unwrap();
    let body = b"local-bundle-bytes";
    std::fs::write(local.join("model.safetensors"), body).unwrap();

    let identity = ArtifactIdentity::pinned("owner/model", REVISION, "default").unwrap();
    let mut file = ArtifactFile::new("model.safetensors").unwrap();
    file.size_bytes = Some(body.len() as u64);
    file.sha256 = Some(format!("sha256:{:x}", Sha256::digest(body)));
    let artifact = ResolvedModelArtifact {
        schema_version: MODEL_ARTIFACT_CONTRACT_VERSION,
        identity: identity.clone(),
        location: ArtifactLocation::ResolvedLocal { root: local },
        closure: ResolvedBundleClosure::new(vec![ResolvedBundleMember {
            role: ArtifactMemberRole::Primary,
            component_id: None,
            source: identity.clone(),
            tier: None,
            source_subpath: PathBuf::new(),
            destination: PathBuf::new(),
            files: vec![file],
        }])
        .unwrap(),
        provenance: ArtifactProvenance {
            identity,
            fixed_artifact_tier: None,
        },
        completeness: ArtifactCompleteness::Complete,
        availability: ArtifactAvailability::Available,
    };
    // The recorded digest really does match the bytes on disk, so full-strength validation would
    // PASS here — the only thing that distinguishes the two modes is whether it ran at all.
    assert!(artifact.validate().is_ok());

    let requirements = vec![requirement("owner/model", "model.safetensors")];
    let local_artifacts = vec![artifact.clone()];
    let (resolution, hashes) = observe_content_hashes(|| {
        resolve_model_availability(
            &data,
            &temp.path().join("library"),
            &requirements,
            true,
            &local_artifacts,
        )
    });
    assert_eq!(
        resolution.availability,
        ModelAvailability::LocalReady,
        "the local copy still answers the availability question"
    );
    assert_eq!(
        resolution.local_artifact.as_ref().unwrap().identity,
        artifact.identity,
        "and still names the artifact it resolved"
    );
    assert_eq!(
        hashes, 0,
        "the submission/preflight path must not re-read a single closure file to decide \
         availability; content identity is proven at the lease boundary"
    );

    // The read-only probe over an already-built resolution is the same kind of question.
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let (probe, probe_hashes) = observe_content_hashes(|| store.probe_resolution(&resolution));
    assert_eq!(probe.unwrap().status, ExternalLibraryProbeStatus::Available);
    assert_eq!(
        probe_hashes, 0,
        "re-probing a resolution must not re-read it either"
    );

    // The counter is not vacuous: full-strength validation of the same artifact DOES read it.
    let (result, full_hashes) = observe_content_hashes(|| artifact.validate());
    assert!(result.is_ok());
    assert_eq!(
        full_hashes, 1,
        "the probe must be able to see a content read when one happens"
    );
}

fn memo_key(device: u64, directory_id: u64) -> VolumeIdentityKey {
    VolumeIdentityKey {
        canonical_path: PathBuf::from("/Volumes/Models/hub"),
        device,
        directory_id,
    }
}

/// sc-28037 (GitHub #3235): one probed volume UUID answers every read inside the TTL for the same
/// path, `st_dev` and inode. A remount (new `st_dev`), a different directory (new inode) and an
/// expired entry each probe again and return the NEW answer, and a failed probe is never cached.
#[test]
fn volume_identity_memo_reuses_only_an_unchanged_fresh_probe() {
    let memo = VolumeIdentityMemo::default();
    let start = std::time::Instant::now();
    let probes = std::cell::Cell::new(0);
    let probe = |volume: &'static str| {
        let probes = &probes;
        move || {
            probes.set(probes.get() + 1);
            Ok(volume.to_owned())
        }
    };

    assert_eq!(
        memo.volume_id(
            memo_key(1, 10),
            || {
                // Time spent waiting behind another path's probe must not age the entry.
                assert!(
                    memo.entries.try_lock().is_none(),
                    "clock read before the lock"
                );
                start
            },
            probe("a")
        )
        .unwrap(),
        "a"
    );
    for row in 0..140 {
        let now = start + std::time::Duration::from_millis(row);
        assert_eq!(
            memo.volume_id(memo_key(1, 10), || now, probe("never"))
                .unwrap(),
            "a"
        );
    }
    assert_eq!(probes.get(), 1, "a 140-row sweep costs one volume probe");

    let remounted = memo
        .volume_id(memo_key(2, 10), || start, probe("b"))
        .unwrap();
    assert_eq!(
        remounted, "b",
        "a new st_dev is a remount and must re-probe"
    );
    let replaced = memo
        .volume_id(memo_key(1, 11), || start, probe("c"))
        .unwrap();
    assert_eq!(replaced, "c", "a new directory inode must re-probe");
    assert_eq!(probes.get(), 3);

    // Same device node and inode handed to a different disk: only the TTL can catch it.
    let expired = start + VOLUME_IDENTITY_MEMO_TTL;
    assert_eq!(
        memo.volume_id(memo_key(1, 10), || expired, probe("d"))
            .unwrap(),
        "d"
    );
    assert_eq!(probes.get(), 4);

    let failing = || {
        probes.set(probes.get() + 1);
        Err(ExternalLibraryError("diskutil unavailable".to_owned()))
    };
    assert!(memo.volume_id(memo_key(3, 10), || start, failing).is_err());
    assert_eq!(
        memo.volume_id(memo_key(3, 10), || start, probe("e"))
            .unwrap(),
        "e"
    );
    assert_eq!(probes.get(), 6, "a failed probe must not be cached");
}

/// sc-28037 (GitHub #3235): a catalog-shaped sweep — `resolve_model_availability` once per row —
/// spawns `df` + `diskutil` once, not once per row, and the memo still lets the very next sweep
/// see a disconnect and a different directory mounted at the configured path.
#[cfg(target_os = "macos")]
#[test]
fn one_catalog_sweep_probes_the_volume_once_and_still_sees_disconnect_and_swap() {
    const ROWS: usize = 24;
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf");
    std::fs::create_dir_all(&library).unwrap();
    let rows = (0..ROWS)
        .map(|index| {
            let repo = format!("owner/model-{index}");
            seed_snapshot(&library, &repo, "model.safetensors");
            vec![requirement(&repo, "model.safetensors")]
        })
        .collect::<Vec<_>>();
    let sweep = |expected: ModelAvailability| {
        for requirements in &rows {
            let resolution = resolve_model_availability(&data, &library, requirements, true, &[]);
            assert_eq!(resolution.availability, expected);
        }
    };

    // Pin this thread's memo clock: what is under test is how many probes a sweep costs inside
    // the TTL, not whether a loaded host finishes 48 rows within it (the TTL itself is covered by
    // `volume_identity_memo_reuses_only_an_unchanged_fresh_probe`). Disconnect and swap below are
    // seen through the fresh inode and `st_dev`, never through the TTL.
    struct PinnedClock;
    impl Drop for PinnedClock {
        fn drop(&mut self) {
            TEST_VOLUME_IDENTITY_NOW.with(|now| now.set(None));
        }
    }
    TEST_VOLUME_IDENTITY_NOW.with(|now| now.set(Some(std::time::Instant::now())));
    let _pinned = PinnedClock;
    TEST_MACOS_VOLUME_PROBES.with(|probes| probes.set(0));
    sweep(ModelAvailability::ExternalReady);
    // The first row binds the library (two fresh probes around its validation, as before); every
    // later row is a read and reuses one memoized probe.
    assert_eq!(
        TEST_MACOS_VOLUME_PROBES.with(std::cell::Cell::get),
        3,
        "a {ROWS}-row sweep must spawn diskutil once beyond the bind's own two probes"
    );

    TEST_MACOS_VOLUME_PROBES.with(|probes| probes.set(0));
    sweep(ModelAvailability::ExternalReady);
    assert_eq!(
        TEST_MACOS_VOLUME_PROBES.with(std::cell::Cell::get),
        0,
        "a warm sweep inside the TTL reuses the memoized volume identity"
    );

    let detached = temp.path().join("detached");
    std::fs::rename(&library, &detached).unwrap();
    sweep(ModelAvailability::InstalledExternalUnavailable);

    // A different directory at the configured path: the fresh inode re-keys the memo, and the
    // binding comparison fails closed exactly as before.
    std::fs::create_dir_all(&library).unwrap();
    for requirements in &rows {
        seed_snapshot(&library, &requirements[0].repository, "model.safetensors");
    }
    for requirements in &rows {
        let resolution = resolve_model_availability(&data, &library, requirements, true, &[]);
        assert_eq!(
            resolution.availability,
            ModelAvailability::InstalledExternalUnavailable
        );
        assert!(resolution.library_present);
    }

    std::fs::remove_dir_all(&library).unwrap();
    std::fs::rename(&detached, &library).unwrap();
    sweep(ModelAvailability::ExternalReady);
}

// ---------------------------------------------------------------------------------------------
// Confirmed library replacement. The field failure: the bound drive was reformatted and a handful
// of models re-downloaded into the SAME path. The identity probe refuses the old binding (a new
// volume), strict relocation refuses the new library (it lacks the wiped models), and nothing in
// between was reachable: every model read "installed on a different library" with no way out.
// ---------------------------------------------------------------------------------------------

/// Bind `owner/one` and `owner/three` (download receipts) and `owner/two` (validated-closure ledger
/// only) on `library`, then "reformat" it: the original directory is moved aside (kept, so its
/// directory id cannot be recycled) and an empty directory takes its path. That is a different
/// physical directory at the same configured path, exactly as a reformatted drive presents.
fn bind_then_reformat(data: &Path, library: &Path) {
    seed_snapshot(library, "owner/one", "model.safetensors");
    seed_snapshot(library, "owner/two", "model.safetensors");
    seed_snapshot(library, "owner/three", "model.safetensors");
    write_download_receipt(data, "owner/one", "model.safetensors");
    write_download_receipt(data, "owner/three", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(data).unwrap();
    for repo in ["owner/one", "owner/two", "owner/three"] {
        store
            .bind_or_probe_validated(library, &[requirement(repo, "model.safetensors")])
            .unwrap();
    }
    std::fs::rename(library, library.with_file_name("pre-format-volume")).unwrap();
    std::fs::create_dir_all(library).unwrap();
}

fn receipt_bytes(data: &Path, repo: &str) -> Vec<u8> {
    std::fs::read(
        data.join("models")
            .join(crate::model_artifacts::artifact_selection::safe_download_dir(repo))
            .join(".sceneworks-download-complete.json"),
    )
    .unwrap()
}

#[test]
fn a_reformatted_library_with_a_redownloaded_subset_is_recoverable_by_confirmed_replacement() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf").join("hub");
    bind_then_reformat(&data, &library);
    // Only `owner/one` was re-downloaded onto the reformatted drive.
    seed_snapshot(&library, "owner/one", "model.safetensors");
    let one = vec![requirement("owner/one", "model.safetensors")];
    let two = vec![requirement("owner/two", "model.safetensors")];
    let three = vec![requirement("owner/three", "model.safetensors")];
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let binding_before = store.load().unwrap();

    // The dead end, reproduced: the re-downloaded model is blocked as "different library" (the
    // download never re-binds; a write through the configured path is not proof of identity)...
    let blocked = resolve_model_availability(&data, &library, &one, true, &[]);
    assert_eq!(
        blocked.availability,
        ModelAvailability::InstalledExternalUnavailable
    );
    assert!(blocked.library_present);
    assert_eq!(
        store.load().unwrap(),
        binding_before,
        "resolution never re-binds"
    );
    // ...and strict relocation refuses the library for the models the format wiped.
    assert_eq!(
        store.relocate_binding(&library).unwrap_err(),
        LibraryRelocationError::Rejected(LibraryRelocationRejection::MissingInstalledModels {
            repositories: vec!["owner/three".to_owned(), "owner/two".to_owned()],
        })
    );

    // The plan the operator confirms names exactly what will need re-downloading, writing nothing.
    let closures_before = store.validated_closures().unwrap();
    let plan = store.validate_replacement(&library).unwrap();
    assert_eq!(plan.retained_repositories, ["owner/one"]);
    assert_eq!(plan.demoted_repositories, ["owner/three", "owner/two"]);
    assert_eq!(store.load().unwrap(), binding_before);
    assert_eq!(store.validated_closures().unwrap(), closures_before);

    let receipt_one = receipt_bytes(&data, "owner/one");
    let receipt_three = receipt_bytes(&data, "owner/three");
    let (binding, applied) = store.replace_binding_approved(&library, &plan).unwrap();
    assert_eq!(applied, plan);
    assert_eq!(binding.physical_identity, plan.library_identity);
    assert_eq!(
        binding.canonical_path,
        std::fs::canonicalize(&library).unwrap()
    );
    assert_ne!(Some(binding), binding_before);

    // The present model is usable again, with its receipt untouched.
    assert_eq!(
        resolve_model_availability(&data, &library, &one, true, &[]).availability,
        ModelAvailability::ExternalReady
    );
    assert_eq!(receipt_bytes(&data, "owner/one"), receipt_one);
    // The wiped models are demoted to not-installed (present library, unsatisfied closure), so
    // their download path is reachable again, whether their evidence was a receipt or the ledger.
    assert_eq!(
        resolve_model_availability(&data, &library, &three, true, &[]).availability,
        ModelAvailability::Incomplete
    );
    assert_eq!(
        resolve_model_availability(&data, &library, &two, false, &[]).availability,
        ModelAvailability::Incomplete
    );
    // Receipts are never rewritten, not even the demoted model's.
    assert_eq!(receipt_bytes(&data, "owner/three"), receipt_three);
    // The ledger no longer claims the wiped closures validated on the bound library.
    let closures = store.validated_closures().unwrap();
    assert!(closures.contains(&canonical_requirement_closure(&one)));
    assert!(!closures.contains(&canonical_requirement_closure(&two)));
    assert!(!closures.contains(&canonical_requirement_closure(&three)));

    // Re-downloading a demoted model later validates and re-records it on the new binding.
    seed_snapshot(&library, "owner/two", "model.safetensors");
    assert_eq!(
        resolve_model_availability(&data, &library, &two, false, &[]).availability,
        ModelAvailability::ExternalReady
    );
    assert!(store
        .validated_closures()
        .unwrap()
        .contains(&canonical_requirement_closure(&two)));
}

/// A wholly emptied library (nothing re-downloaded yet) is still recoverable: the confirmation,
/// not the folder's contents, authorises the swap, and every recorded model is listed as needing a
/// re-download before the operator agrees.
#[test]
fn an_emptied_library_can_be_replaced_with_every_model_demoted() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf").join("hub");
    bind_then_reformat(&data, &library);
    let store = ExternalLibraryBindingStore::new(&data).unwrap();

    let (_, plan) = store.replace_binding(&library).unwrap();
    assert!(plan.retained_repositories.is_empty());
    assert_eq!(
        plan.demoted_repositories,
        ["owner/one", "owner/three", "owner/two"]
    );
    assert_eq!(
        probe_model_source_library(&data, &library).probe_status,
        ExternalLibraryProbeStatus::Available
    );
    assert!(store.validated_closures().unwrap().is_empty());
}

/// Replacement keeps strict relocation's deleted-tier judgement: a repository whose other variant
/// is fully present stays installed and is NOT listed as needing a re-download, while the absent
/// variant's own closure is still dropped from the ledger.
#[test]
fn replacement_does_not_list_a_model_whose_other_tier_is_present() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf").join("hub");
    let tier = |variant: &str, file: &str| ExternalArtifactRequirement {
        variant: variant.to_owned(),
        ..requirement("owner/tiered", file)
    };
    seed_snapshot(&library, "owner/tiered", "q8.safetensors");
    seed_snapshot(&library, "owner/tiered", "q4.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    store
        .bind_or_probe_validated(&library, &[tier("q8", "q8.safetensors")])
        .unwrap();
    store
        .bind_or_probe_validated(&library, &[tier("q4", "q4.safetensors")])
        .unwrap();
    std::fs::rename(&library, library.with_file_name("pre-format-volume")).unwrap();
    std::fs::create_dir_all(&library).unwrap();
    seed_snapshot(&library, "owner/tiered", "q8.safetensors");

    let (_, plan) = store.replace_binding(&library).unwrap();
    assert_eq!(plan.retained_repositories, ["owner/tiered"]);
    assert!(plan.demoted_repositories.is_empty());
    let closures = store.validated_closures().unwrap();
    assert!(closures.contains(&vec![tier("q8", "q8.safetensors")]));
    assert!(!closures.contains(&vec![tier("q4", "q4.safetensors")]));
}

/// Replacement is never a side door around the fail-closed identity check: nothing automatic calls
/// it, so a complete decoy at the bound path still leaves the binding alone without confirmation.
/// It also refuses a path that is not a directory, writing nothing.
#[test]
fn replacement_refuses_a_non_directory_and_resolution_never_replaces() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf").join("hub");
    bind_then_reformat(&data, &library);
    for repo in ["owner/one", "owner/two", "owner/three"] {
        seed_snapshot(&library, repo, "model.safetensors");
    }
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let before = store.load().unwrap();
    for repo in ["owner/one", "owner/two", "owner/three"] {
        let requirements = vec![requirement(repo, "model.safetensors")];
        assert_eq!(
            resolve_model_availability(&data, &library, &requirements, true, &[]).availability,
            ModelAvailability::InstalledExternalUnavailable,
            "a complete decoy at the bound path is still refused without confirmation"
        );
    }
    assert_eq!(store.load().unwrap(), before);
    assert_eq!(
        store
            .replace_binding(&temp.path().join("absent"))
            .unwrap_err(),
        LibraryRelocationError::Rejected(LibraryRelocationRejection::NotADirectory)
    );
    assert_eq!(store.load().unwrap(), before);
}

// ---------------------------------------------------------------------------------------------
// Download-driven re-bind. A SceneWorks download that completes into the bound LOCATION while a
// different physical directory occupies it is the proof the binding was missing: the user is
// re-downloading into their reformatted drive. Before this, downloads only wrote receipts, so even
// the model just downloaded stayed blocked as "on a different model library".
// ---------------------------------------------------------------------------------------------

#[test]
fn a_completed_download_into_the_reformatted_library_rebinds_it() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf").join("hub");
    bind_then_reformat(&data, &library);
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let before = store.load().unwrap();
    let receipt_three = receipt_bytes(&data, "owner/three");

    // The user re-downloads `owner/one` through SceneWorks into the configured library.
    seed_snapshot(&library, "owner/one", "model.safetensors");
    let one = vec![requirement("owner/one", "model.safetensors")];
    let plan = store
        .rebind_after_completed_download(&library, &one)
        .unwrap()
        .expect("the completed download re-binds the reformatted library");
    assert_eq!(plan.retained_repositories, ["owner/one"]);
    assert_eq!(plan.demoted_repositories, ["owner/three", "owner/two"]);
    let after = store.load().unwrap().unwrap();
    assert_ne!(Some(after.clone()), before);
    assert_eq!(
        after.canonical_path,
        std::fs::canonicalize(&library).unwrap()
    );

    // The downloaded model is ready; the wiped ones are not-installed (download reachable again).
    assert_eq!(
        resolve_model_availability(&data, &library, &one, true, &[]).availability,
        ModelAvailability::ExternalReady
    );
    for (repo, receipt_backed) in [("owner/two", false), ("owner/three", true)] {
        let requirements = vec![requirement(repo, "model.safetensors")];
        assert_eq!(
            resolve_model_availability(&data, &library, &requirements, receipt_backed, &[])
                .availability,
            ModelAvailability::Incomplete,
            "{repo}"
        );
    }
    assert_eq!(receipt_bytes(&data, "owner/three"), receipt_three);
    assert!(store
        .validated_closures()
        .unwrap()
        .contains(&canonical_requirement_closure(&one)));

    // A second download into the now-bound library is a no-op.
    seed_snapshot(&library, "owner/two", "model.safetensors");
    let two = vec![requirement("owner/two", "model.safetensors")];
    assert_eq!(
        store
            .rebind_after_completed_download(&library, &two)
            .unwrap(),
        None
    );
    assert_eq!(store.load().unwrap(), Some(after));
}

/// The re-bind is narrow: only the bound LOCATION, only on an identity mismatch, and only when the
/// downloaded closure is really on disk. Everything else leaves the binding exactly as it was.
#[test]
fn a_completed_download_rebinds_only_the_bound_location_with_the_download_present() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf").join("hub");
    bind_then_reformat(&data, &library);
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let before = store.load().unwrap();
    let one = vec![requirement("owner/one", "model.safetensors")];

    // The download's bytes are not at the root: no proof, no re-bind.
    assert_eq!(
        store
            .rebind_after_completed_download(&library, &one)
            .unwrap(),
        None
    );
    assert_eq!(store.load().unwrap(), before);

    // A download into a DIFFERENT location never moves the library; that is a relocation.
    let elsewhere = temp.path().join("elsewhere").join("hub");
    seed_snapshot(&elsewhere, "owner/one", "model.safetensors");
    assert_eq!(
        store
            .rebind_after_completed_download(&elsewhere, &one)
            .unwrap(),
        None
    );
    assert_eq!(store.load().unwrap(), before);

    // The bound library disconnected entirely: nothing to re-bind to.
    std::fs::remove_dir_all(&library).unwrap();
    assert_eq!(
        store
            .rebind_after_completed_download(&library, &one)
            .unwrap(),
        None
    );
    assert_eq!(store.load().unwrap(), before);
}

#[test]
fn a_completed_download_leaves_an_unbound_or_matching_library_alone() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf").join("hub");
    seed_snapshot(&library, "owner/one", "model.safetensors");
    let one = vec![requirement("owner/one", "model.safetensors")];
    let store = ExternalLibraryBindingStore::new(&data).unwrap();

    // No binding yet: the first resolution binds, as it always has.
    assert_eq!(
        store
            .rebind_after_completed_download(&library, &one)
            .unwrap(),
        None
    );
    assert_eq!(store.load().unwrap(), None);

    // Bound and available: nothing changes, not even `bound_at`.
    store.bind_or_probe_validated(&library, &one).unwrap();
    let bound = store.load().unwrap();
    assert_eq!(
        store
            .rebind_after_completed_download(&library, &one)
            .unwrap(),
        None
    );
    assert_eq!(store.load().unwrap(), bound);
}

/// The confirmation is a snapshot: if the library changes while it is open (here, another model is
/// wiped), adopting under the approved plan refuses with the NEW plan and writes nothing, so the
/// operator re-confirms instead of authorising a demotion they were never shown.
#[test]
fn a_replacement_refuses_when_the_library_changed_since_it_was_approved() {
    let temp = TempDir::new().unwrap();
    let data = temp.path().join("data");
    let library = temp.path().join("external-hf").join("hub");
    bind_then_reformat(&data, &library);
    seed_snapshot(&library, "owner/one", "model.safetensors");
    seed_snapshot(&library, "owner/two", "model.safetensors");
    let store = ExternalLibraryBindingStore::new(&data).unwrap();
    let before = store.load().unwrap();
    let closures_before = store.validated_closures().unwrap();
    let approved = store.validate_replacement(&library).unwrap();
    assert_eq!(approved.demoted_repositories, ["owner/three"]);

    std::fs::remove_dir_all(library.join("models--owner--two")).unwrap();
    let changed = match store
        .replace_binding_approved(&library, &approved)
        .unwrap_err()
    {
        LibraryRelocationError::Rejected(LibraryRelocationRejection::ReplacementPlanChanged {
            plan,
        }) => plan,
        other => panic!("expected a changed-plan refusal, got {other:?}"),
    };
    assert_eq!(changed.demoted_repositories, ["owner/three", "owner/two"]);
    assert_eq!(store.load().unwrap(), before);
    assert_eq!(store.validated_closures().unwrap(), closures_before);
    assert_eq!(
        store
            .validate_replacement_approved(&library, &approved)
            .unwrap_err(),
        LibraryRelocationError::Rejected(LibraryRelocationRejection::ReplacementPlanChanged {
            plan: changed.clone(),
        })
    );

    // Re-confirming the plan actually shown now succeeds.
    let (_, applied) = store.replace_binding_approved(&library, &changed).unwrap();
    assert_eq!(applied, changed);
}
