//! Metadata-only process liveness shared by API parent watching and desktop orphan recovery.

#[cfg(unix)]
fn unix_probe_alive(result: Result<(), nix::errno::Errno>) -> bool {
    result.is_ok() || result == Err(nix::errno::Errno::EPERM)
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn windows_probe_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_INVALID_PARAMETER, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{
        OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE,
    };

    // SAFETY: OpenProcess accepts a numeric PID and returns a newly owned handle or NULL. Only
    // SYNCHRONIZE access is requested. A zero-duration wait on a live process handle observes
    // termination directly, without a process-list snapshot race. Close exactly the acquired handle.
    let handle = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
    if handle.is_null() {
        // Windows reports ERROR_INVALID_PARAMETER for a PID that does not exist. Access denial
        // or another unclassified OS failure cannot prove the parent exited.
        return std::io::Error::last_os_error().raw_os_error()
            != Some(ERROR_INVALID_PARAMETER as i32);
    }
    let result = unsafe { WaitForSingleObject(handle, 0) };
    unsafe { CloseHandle(handle) };
    // WAIT_OBJECT_0 is the only positive evidence of exit. WAIT_TIMEOUT means still running;
    // any error is conservatively alive so an ambiguous observation cannot kill a child.
    result != WAIT_OBJECT_0
}

/// Permission denial means the process exists. Invalid/nonpositive PIDs never name a parent.
#[cfg(any(unix, windows))]
pub fn pid_alive(pid: i32) -> bool {
    if pid <= 0 {
        return false;
    }
    #[cfg(unix)]
    {
        unix_probe_alive(nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(pid),
            None,
        ))
    }
    #[cfg(windows)]
    {
        windows_probe_alive(pid as u32)
    }
}

/// Desktop child handles carry unsigned PIDs; reject values the signed platform probe cannot use.
#[cfg(any(unix, windows))]
pub fn pid_alive_u32(pid: u32) -> bool {
    i32::try_from(pid).is_ok_and(pid_alive)
}

#[cfg(test)]
mod tests {
    #[test]
    fn unsigned_process_ids_preserve_zero_and_unrepresentable_refusal() {
        assert!(!super::pid_alive_u32(0));
        assert!(!super::pid_alive_u32(u32::MAX));
    }

    #[cfg(unix)]
    #[test]
    fn permission_denial_is_alive_and_absence_is_not() {
        use nix::errno::Errno;
        assert!(super::unix_probe_alive(Ok(())));
        assert!(super::unix_probe_alive(Err(Errno::EPERM)));
        assert!(!super::unix_probe_alive(Err(Errno::ESRCH)));
        assert!(!super::pid_alive(0));
        assert!(!super::pid_alive(-1));
    }

    #[cfg(windows)]
    #[test]
    fn windows_probe_tracks_new_and_exited_children_under_concurrent_spawns() {
        // Observe each newly created process by its kernel handle. Also count any discrepancy
        // with the former tasklist snapshot probe, without turning that race into an assertion.
        let misses: usize = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        let mut snapshot_misses = 0;
                        for _ in 0..13 {
                            let mut child = std::process::Command::new("ping")
                                .args(["-n", "30", "127.0.0.1"])
                                .stdout(std::process::Stdio::null())
                                .spawn()
                                .expect("spawn fixture parent");
                            let pid = child.id();
                            let direct_alive = super::pid_alive_u32(pid);
                            let csv = std::process::Command::new("tasklist")
                                .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
                                .output();
                            if csv.as_ref().is_ok_and(|output| {
                                !String::from_utf8_lossy(&output.stdout)
                                    .contains(&format!("\"{pid}\""))
                            }) {
                                snapshot_misses += 1;
                            }
                            child.kill().expect("kill fixture parent");
                            child.wait().expect("reap fixture parent");
                            assert!(direct_alive, "freshly spawned PID {pid} must be alive");
                            assert!(!super::pid_alive_u32(pid), "reaped PID {pid} must be dead");
                        }
                        snapshot_misses
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().expect("probe thread"))
                .sum()
        });
        eprintln!(
            "52 concurrent-spawn comparisons: former tasklist probe missed {misses} live parents"
        );
    }
}
