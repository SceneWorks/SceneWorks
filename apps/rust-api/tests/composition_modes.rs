//! SW-7065 / LANE-6 / M7: executable process-boundary tests for both `sceneworks-rust-api`
//! composition profiles — API-only (`--no-default-features`) and desktop/sidecar (`worker`).
//!
//! Strictly Tier 0 (weights-free, isolated temp dirs, zero external network).
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        match self.0.as_mut() {
            Some(child) => child.try_wait(),
            None => Ok(None),
        }
    }

    fn terminate(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.terminate();
    }
}

fn isolated_api_command(root: &Path) -> Command {
    let data_dir = root.join("data");
    let config_dir = root.join("config");
    let credentials_dir = root.join("credentials");
    let hf_home = root.join("hf-home");
    let hf_hub = hf_home.join("hub");
    std::fs::create_dir_all(&data_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    std::fs::create_dir_all(&credentials_dir).unwrap();
    std::fs::create_dir_all(&hf_hub).unwrap();

    let mut command = Command::new(env!("CARGO_BIN_EXE_sceneworks-rust-api"));
    command.env_clear();
    for key in [
        "PATH",
        "SystemRoot",
        "TEMP",
        "TMP",
        "HOME",
        "USERPROFILE",
        "PMETAL_METALLIB_PATH",
        "PMETAL_MLX_PREBUILT_DIR",
    ] {
        if let Some(value) = std::env::var_os(key) {
            command.env(key, value);
        }
    }
    command
        .env("SCENEWORKS_DATA_DIR", &data_dir)
        .env("SCENEWORKS_CONFIG_DIR", &config_dir)
        .env("SCENEWORKS_CREDENTIALS_DIR", &credentials_dir)
        .env("HF_HOME", &hf_home)
        .env("HF_HUB_CACHE", &hf_hub)
        .env("HUGGINGFACE_HUB_CACHE", &hf_hub)
        .env("SCENEWORKS_API_HOST", "127.0.0.1")
        .env("SCENEWORKS_API_PORT", "0")
        .env("SCENEWORKS_API_ACCESS_TOKEN", "");
    command
}

fn run_oneshot(mut command: Command, timeout: Duration) -> Output {
    let mut stdout = tempfile::tempfile().unwrap();
    let mut stderr = tempfile::tempfile().unwrap();
    let mut child = command
        .stdout(Stdio::from(stdout.try_clone().unwrap()))
        .stderr(Stdio::from(stderr.try_clone().unwrap()))
        .spawn()
        .unwrap();
    let deadline = Instant::now() + timeout;
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("oneshot command did not exit within {timeout:?}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    let mut output = child.wait_with_output().unwrap();
    stdout.seek(SeekFrom::Start(0)).unwrap();
    stderr.seek(SeekFrom::Start(0)).unwrap();
    stdout.read_to_end(&mut output.stdout).unwrap();
    stderr.read_to_end(&mut output.stderr).unwrap();
    output
}

fn extract_loopback_address(log: &str) -> Option<String> {
    let marker = "127.0.0.1:";
    for line in log.lines() {
        if !line.contains("api_ready") {
            continue;
        }
        if let Some(start) = line.find(marker) {
            let rest = &line[start + marker.len()..];
            let port: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if !port.is_empty() {
                return Some(format!("127.0.0.1:{port}"));
            }
        }
    }
    None
}

fn wait_for_api_ready(child: &mut ChildGuard, log_path: &Path, timeout: Duration) -> String {
    let deadline = Instant::now() + timeout;
    loop {
        let log = std::fs::read_to_string(log_path).unwrap_or_default();
        if let Some(address) = extract_loopback_address(&log) {
            return address;
        }
        if let Some(status) = child.try_wait().unwrap() {
            panic!("sceneworks-rust-api exited early ({status:?}) before api_ready:\n{log}");
        }
        if Instant::now() >= deadline {
            panic!("timed out waiting for api_ready:\n{log}");
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[cfg(not(feature = "worker"))]
mod api_only_modes {
    use super::*;

    #[test]
    fn gpu_check_refuses_cleanly_in_api_only_build() {
        let temp = tempfile::tempdir().unwrap();
        let mut command = isolated_api_command(temp.path());
        command.env("SCENEWORKS_GPU_CHECK", "1");
        let output = run_oneshot(command, Duration::from_secs(10));
        assert_eq!(output.status.code(), Some(2));
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("API-only") && stdout.contains("worker"),
            "unexpected gpu_check stdout: {stdout:?}"
        );
    }

    #[test]
    fn worker_only_mode_refuses_cleanly_in_api_only_build() {
        let temp = tempfile::tempdir().unwrap();
        let mut command = isolated_api_command(temp.path());
        command.env("SCENEWORKS_WORKER_ONLY", "1");
        let output = run_oneshot(command, Duration::from_secs(10));
        assert_eq!(output.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("SCENEWORKS_WORKER_ONLY=1") && stderr.contains("API-only"),
            "unexpected worker_only stderr: {stderr:?}"
        );
    }

    #[test]
    fn inprocess_utility_worker_fails_fast_in_api_only_build() {
        let temp = tempfile::tempdir().unwrap();
        let mut command = isolated_api_command(temp.path());
        command.env("SCENEWORKS_RUN_UTILITY_INPROCESS", "true");
        let output = run_oneshot(command, Duration::from_secs(10));
        assert!(
            !output.status.success(),
            "in-process utility worker must fail fast in API-only builds"
        );
        let combined = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            combined.contains("SCENEWORKS_RUN_UTILITY_INPROCESS=true")
                && combined.contains("API-only"),
            "unexpected failure output: {combined:?}"
        );
    }

    #[tokio::test]
    async fn api_only_server_serves_health_and_refuses_worker_embedded_voice_registration() {
        let temp = tempfile::tempdir().unwrap();
        let log_path = temp.path().join("api.log");
        let log_file = std::fs::File::create(&log_path).unwrap();
        let mut command = isolated_api_command(temp.path());
        command
            .env("SCENEWORKS_RUN_UTILITY_INPROCESS", "false")
            .stdout(Stdio::from(log_file.try_clone().unwrap()))
            .stderr(Stdio::from(log_file));
        let mut child = ChildGuard::new(command.spawn().unwrap());
        let address = wait_for_api_ready(&mut child, &log_path, Duration::from_secs(15));

        let client = reqwest::Client::new();
        let health = client
            .get(format!("http://{address}/api/v1/health"))
            .send()
            .await
            .expect("health request succeeds");
        assert_eq!(health.status(), reqwest::StatusCode::OK);

        let voice = client
            .post(format!("http://{address}/api/v1/projects/p1/voices"))
            .json(&serde_json::json!({
                "name": "API-only voice",
                "referenceAudioAssetId": "asset-1",
            }))
            .send()
            .await
            .expect("voice registration request succeeds");
        assert_eq!(voice.status(), reqwest::StatusCode::NOT_IMPLEMENTED);
        let body: serde_json::Value = voice.json().await.expect("json error body");
        assert_eq!(body["code"], "worker_not_embedded", "{body}");

        child.terminate();
    }
}

#[cfg(feature = "worker")]
mod desktop_worker_modes {
    use super::*;

    #[test]
    fn gpu_check_enters_embedded_worker_preflight_in_desktop_build() {
        let temp = tempfile::tempdir().unwrap();
        let mut command = isolated_api_command(temp.path());
        command.env("SCENEWORKS_GPU_CHECK", "1");
        let output = run_oneshot(command, Duration::from_secs(15));
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            !stdout.contains("API-only"),
            "desktop sidecar build must not report API-only refusal: {stdout:?}"
        );
        assert!(
            matches!(output.status.code(), Some(0..=2)),
            "unexpected gpu_check exit code: {:?} stdout={stdout:?}",
            output.status.code()
        );
    }

    #[test]
    fn worker_only_mode_enters_worker_runtime_in_desktop_build() {
        let temp = tempfile::tempdir().unwrap();
        let mut command = isolated_api_command(temp.path());
        command
            .env("SCENEWORKS_WORKER_ONLY", "1")
            // Trigger deterministic settings parse refusal inside `sceneworks_worker::run`
            // without opening network sockets or running inference.
            .env("SCENEWORKS_DOWNLOAD_STALL_TIMEOUT_SECONDS", "not-a-number");
        let output = run_oneshot(command, Duration::from_secs(10));
        assert!(
            !output.status.success(),
            "invalid worker setting must exit non-zero inside worker runtime"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("API-only")
                && stderr.contains("SCENEWORKS_DOWNLOAD_STALL_TIMEOUT_SECONDS"),
            "desktop sidecar build must enter sceneworks_worker::run rather than API-only refusal: {stderr:?}"
        );
    }

    #[tokio::test]
    async fn desktop_build_starts_with_inprocess_utility_worker_and_serves_health() {
        let temp = tempfile::tempdir().unwrap();
        let log_path = temp.path().join("api-worker.log");
        let log_file = std::fs::File::create(&log_path).unwrap();
        let mut command = isolated_api_command(temp.path());
        command
            .env("SCENEWORKS_RUN_UTILITY_INPROCESS", "true")
            .env("SCENEWORKS_UTILITY_WORKERS", "1")
            .stdout(Stdio::from(log_file.try_clone().unwrap()))
            .stderr(Stdio::from(log_file));
        let mut child = ChildGuard::new(command.spawn().unwrap());
        let address = wait_for_api_ready(&mut child, &log_path, Duration::from_secs(20));

        let client = reqwest::Client::new();
        let health = client
            .get(format!("http://{address}/api/v1/health"))
            .send()
            .await
            .expect("health request succeeds");
        assert_eq!(health.status(), reqwest::StatusCode::OK);

        child.terminate();
    }
}
