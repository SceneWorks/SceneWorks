//! Filesystem fixtures shared by the two capture binaries, compiled only in test harnesses.
//! A test owns `Fixtures`; returned paths borrow its lifetime by convention and every TempDir
//! remains retained until that test finishes. No global paths or leaked directories.
use std::{cell::RefCell, path::PathBuf};

#[derive(Default)]
pub(crate) struct Fixtures(RefCell<Vec<tempfile::TempDir>>);

impl Fixtures {
    /// Return an absent child path, retaining its private temporary parent for the whole test.
    pub(crate) fn path(&self, label: &str) -> PathBuf {
        let temporary = tempfile::Builder::new()
            .prefix(label)
            .tempdir()
            .expect("create fixture parent");
        let path = temporary.path().join("fixture");
        self.0.borrow_mut().push(temporary);
        path
    }

    pub(crate) fn snapshot(&self, repository: &str, revision: &str, tier: Option<&str>) -> PathBuf {
        let mut path = self
            .path("snapshot")
            .join(format!("models--{}", repository.replace('/', "--")))
            .join("snapshots")
            .join(revision);
        if let Some(tier) = tier {
            path.push(tier);
        }
        std::fs::create_dir_all(&path).expect("create snapshot fixture");
        path
    }
}

#[test]
fn fixture_scope_keeps_nested_paths_alive_and_removes_them_on_drop() {
    let path;
    {
        let fixtures = Fixtures::default();
        path = fixtures.snapshot("owner/model", "revision", Some("q4"));
        std::fs::write(path.join("sentinel"), b"fixture").unwrap();
        assert!(path.join("sentinel").is_file());
    }
    assert!(!path.exists());
}
