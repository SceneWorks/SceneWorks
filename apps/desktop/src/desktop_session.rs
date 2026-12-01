//! One desktop owns the shared sidecar pidfile and runtime at a time.

use sceneworks_core::file_lock::{is_contended, FileLock};
use std::io;
use std::path::Path;
use std::sync::Mutex;

pub struct DesktopSession {
    lock: Mutex<Option<FileLock>>,
}

impl DesktopSession {
    /// Hold this guard until the desktop exits, including sidecar teardown.
    /// Never remove the lock file: unlinking it would allow two owners to lock
    /// different files at the same path. The OS releases ownership after a crash.
    pub fn try_acquire(path: &Path) -> io::Result<Option<Self>> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        match FileLock::try_open_exclusive(path) {
            Ok(lock) => Ok(Some(Self {
                lock: Mutex::new(Some(lock)),
            })),
            Err(error) if is_contended(&error) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Tauri spawns the replacement before exiting the old process. Release
    /// only after sidecar teardown, so that replacement can acquire ownership.
    pub fn release_for_restart(&self) {
        self.lock.lock().expect("desktop session lock").take();
    }
}

#[cfg(test)]
mod tests {
    use super::DesktopSession;

    #[test]
    fn duplicate_launch_cannot_own_or_reap_the_live_session() {
        let temp = tempfile::tempdir().unwrap();
        let lock_path = temp.path().join("desktop-sidecars.lock");
        let pidfile = temp.path().join("desktop-sidecars.json");
        let first = DesktopSession::try_acquire(&lock_path).unwrap().unwrap();
        std::fs::write(&pidfile, b"live sidecars").unwrap();

        assert!(DesktopSession::try_acquire(&lock_path).unwrap().is_none());
        assert_eq!(std::fs::read(&pidfile).unwrap(), b"live sidecars");

        drop(first);
        assert!(lock_path.exists());
        assert!(DesktopSession::try_acquire(&lock_path).unwrap().is_some());
    }

    #[test]
    fn lock_errors_do_not_grant_permission_to_reap() {
        let temp = tempfile::tempdir().unwrap();
        // A directory at the lock path must fail closed rather than be treated
        // as evidence that the previous desktop has stopped.
        assert!(DesktopSession::try_acquire(temp.path()).is_err());
    }

    #[test]
    fn restart_hands_off_before_the_old_desktop_exits() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("desktop-sidecars.lock");
        let old = DesktopSession::try_acquire(&path).unwrap().unwrap();
        old.release_for_restart();
        let replacement = DesktopSession::try_acquire(&path).unwrap().unwrap();
        // A delayed old-process drop must not unlock the replacement's lease.
        drop(old);
        assert!(DesktopSession::try_acquire(&path).unwrap().is_none());
        drop(replacement);
    }

    struct ChildProcess(std::process::Child);

    impl Drop for ChildProcess {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    #[test]
    fn session_lock_child() {
        let Some(root) = std::env::var_os("SCENEWORKS_SESSION_TEST_ROOT") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        let _session = DesktopSession::try_acquire(&root.join("desktop-sidecars.lock"))
            .unwrap()
            .unwrap();
        std::fs::write(root.join("ready"), b"ready").unwrap();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    }

    #[test]
    fn another_process_is_excluded_and_force_quit_releases_ownership() {
        let temp = tempfile::tempdir().unwrap();
        let mut child = ChildProcess(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "desktop_session::tests::session_lock_child"])
                .env("SCENEWORKS_SESSION_TEST_ROOT", temp.path())
                .spawn()
                .unwrap(),
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !temp.path().join("ready").exists() {
            assert!(child.0.try_wait().unwrap().is_none(), "owner exited early");
            assert!(std::time::Instant::now() < deadline, "owner did not start");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let lock_path = temp.path().join("desktop-sidecars.lock");
        assert!(DesktopSession::try_acquire(&lock_path).unwrap().is_none());
        child.0.kill().unwrap();
        child.0.wait().unwrap();
        assert!(DesktopSession::try_acquire(&lock_path).unwrap().is_some());
    }
}
