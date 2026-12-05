//! DLSS 5 setup (SW-F396): which `video2dlssnr` folder the GPU worker may use, and whether it can
//! run on this computer.
//!
//! SceneWorks does not ship or download that program or NVIDIA's DLL. This is the only place a
//! folder can be chosen, with a native picker and a native confirmation, so neither the webview nor
//! a LAN request can name the program that runs. The folder reaches the worker in its spawn
//! environment, only after the files, signature, driver and card pass [`evaluate`].
//!
//! The decision is pure and tested on every host; reading the machine is Windows only.

#[cfg(any(windows, test))]
use std::collections::BTreeMap;

#[cfg(any(windows, test))]
use sceneworks_core::dlss5;
use serde::Serialize;
use tauri::AppHandle;

use crate::settings::{self, confirm_native_action, pick_folder, set_dlss5_dir};

/// What Settings shows.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Dlss5Status {
    /// False where DLSS 5 can never run. Settings then shows nothing about it.
    supported: bool,
    folder: Option<String>,
    ready: bool,
    message: String,
    /// The running worker uses another folder than the saved one.
    worker_outdated: bool,
}

/// The folder the running worker was started with. None without a worker, or when it got none.
#[cfg(windows)]
static WORKER_FOLDER: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

#[cfg(windows)]
fn set_worker_folder(folder: Option<String>) {
    *WORKER_FOLDER.lock().expect("DLSS 5 worker folder lock") = folder;
}

/// The worker is being stopped, so the folder it used no longer matters.
pub fn worker_stopping() {
    #[cfg(windows)]
    set_worker_folder(None);
}

#[cfg(any(windows, test))]
fn worker_is_outdated(worker: Option<&str>, saved: Option<&str>) -> bool {
    worker.is_some() && worker != saved
}

/// A card's place on the PCI bus, the one identity `nvidia-smi` and Direct3D share. Two identical
/// cards differ only by it.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PciAddress {
    /// The PCI segment in the high bits, as Windows numbers buses.
    bus: u32,
    device: u32,
    function: u32,
}

#[cfg(any(windows, test))]
#[derive(Clone, Debug, PartialEq)]
struct NvidiaGpu {
    /// The `nvidia-smi` index, which is the worker's GPU id.
    id: String,
    name: String,
    pci: PciAddress,
    driver: (u32, u32),
    compute_cap: f32,
}

/// `nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,compute_cap --format=csv,noheader`.
/// A row that can't be read in full is left out.
#[cfg(any(windows, test))]
fn parse_gpus(output: &str) -> Vec<NvidiaGpu> {
    output
        .lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            let [id, name, pci, driver, compute_cap] = fields.as_slice() else {
                return None;
            };
            let mut driver = driver.split('.').map(str::parse);
            Some(NvidiaGpu {
                id: (*id).to_owned(),
                name: (*name).to_owned(),
                pci: parse_pci(pci)?,
                driver: (driver.next()?.ok()?, driver.next()?.ok()?),
                compute_cap: compute_cap.parse().ok()?,
            })
        })
        .collect()
}

/// `00000000:C1:00.0`: segment, bus, device and function, in hexadecimal.
#[cfg(any(windows, test))]
fn parse_pci(value: &str) -> Option<PciAddress> {
    let hex = |part: &str| u32::from_str_radix(part, 16).ok();
    let (rest, function) = value.rsplit_once('.')?;
    let [segment, bus, device] = rest.split(':').collect::<Vec<_>>()[..] else {
        return None;
    };
    Some(PciAddress {
        bus: (hex(segment)? << 8) | hex(bus)?,
        device: hex(device)?,
        function: hex(function)?,
    })
}

/// What was read from the folder and the machine.
#[cfg(any(windows, test))]
#[derive(Clone, Debug, Default)]
struct Facts {
    missing: Vec<&'static str>,
    nvidia_signed: bool,
    gpus: Vec<NvidiaGpu>,
    /// Cards in the order the tool's `--adapter` counts them.
    adapters: Vec<PciAddress>,
}

/// The cards the tool can run on as worker GPU id to tool adapter, or the first problem to fix.
#[cfg(any(windows, test))]
fn evaluate(facts: &Facts) -> Result<BTreeMap<String, u32>, String> {
    if !facts.missing.is_empty() {
        return Err(format!(
            "Missing from this folder: {}.",
            facts.missing.join(", ")
        ));
    }
    if !facts.nvidia_signed {
        return Err(format!(
            "{} does not have a valid NVIDIA signature. Replace it with an unmodified copy.",
            dlss5::MODEL_DLL
        ));
    }
    let (major, minor) = dlss5::MIN_DRIVER;
    if facts.gpus.is_empty() {
        return Err(format!(
            "No NVIDIA card could be read. Install NVIDIA driver {major}.{minor} or newer."
        ));
    }
    let cards: Vec<&NvidiaGpu> = facts
        .gpus
        .iter()
        .filter(|gpu| gpu.compute_cap >= dlss5::MIN_COMPUTE_CAP)
        .collect();
    let Some(card) = cards.first() else {
        let names: Vec<&str> = facts.gpus.iter().map(|gpu| gpu.name.as_str()).collect();
        return Err(format!(
            "DLSS 5 needs an RTX 50-series card or an RTX PRO Blackwell card. This PC has: {}.",
            names.join(", ")
        ));
    };
    // One NVIDIA driver serves every card.
    if card.driver < dlss5::MIN_DRIVER {
        return Err(format!(
            "NVIDIA driver {}.{:02} is too old. Install {major}.{minor} or newer.",
            card.driver.0, card.driver.1
        ));
    }
    let ready: BTreeMap<String, u32> = cards
        .iter()
        .filter_map(|gpu| {
            let adapter = facts.adapters.iter().position(|pci| *pci == gpu.pci)?;
            Some((gpu.id.clone(), adapter as u32))
        })
        .collect();
    if ready.is_empty() {
        return Err(format!(
            "Windows does not offer {} as a graphics adapter.",
            card.name
        ));
    }
    Ok(ready)
}

#[cfg(any(windows, test))]
fn ready_message(gpus: &[NvidiaGpu], ready: &BTreeMap<String, u32>) -> String {
    let cards: Vec<String> = gpus
        .iter()
        .filter(|gpu| ready.contains_key(&gpu.id))
        .map(|gpu| format!("GPU {} ({})", gpu.id, gpu.name))
        .collect();
    format!("Ready on {}.", cards.join(", "))
}

/// The worker's spawn environment. Both names are always set, so a value the desktop inherited never
/// reaches the worker.
#[cfg(any(windows, test))]
fn environment(
    folder: Option<&str>,
    ready: &Result<BTreeMap<String, u32>, String>,
) -> [(&'static str, String); 2] {
    let (folder, adapters) = match (folder, ready) {
        (Some(folder), Ok(ready)) => (folder.to_owned(), dlss5::format_adapters(ready)),
        _ => Default::default(),
    };
    [
        (dlss5::TOOL_DIR_ENV, folder),
        (dlss5::ADAPTERS_ENV, adapters),
    ]
}

/// [`environment`] for the folder saved in Settings.
#[cfg(windows)]
pub fn worker_environment() -> [(&'static str, String); 2] {
    let folder = settings::load_settings().dlss5_dir;
    let ready = match &folder {
        Some(folder) => evaluate(&machine::read(folder)),
        None => Err(String::new()),
    };
    if let (Some(_), Err(problem)) = (&folder, &ready) {
        tracing::warn!(event = "dlss5_not_ready", %problem, "DLSS 5 is off for this worker");
    }
    set_worker_folder(folder.clone().filter(|_| ready.is_ok()));
    environment(folder.as_deref(), &ready)
}

#[cfg(windows)]
fn status(folder: Option<String>) -> (Dlss5Status, BTreeMap<String, u32>) {
    let (ready, message) = match &folder {
        None => (BTreeMap::new(), "Choose the folder that holds it.".into()),
        Some(folder) => {
            let facts = machine::read(folder);
            match evaluate(&facts) {
                Ok(ready) => {
                    let message = ready_message(&facts.gpus, &ready);
                    (ready, message)
                }
                Err(problem) => (BTreeMap::new(), problem),
            }
        }
    };
    let worker = WORKER_FOLDER
        .lock()
        .expect("DLSS 5 worker folder lock")
        .clone();
    let status = Dlss5Status {
        supported: true,
        worker_outdated: worker_is_outdated(worker.as_deref(), folder.as_deref()),
        folder,
        ready: !ready.is_empty(),
        message,
    };
    (status, ready)
}

#[cfg(not(windows))]
fn status(_folder: Option<String>) -> (Dlss5Status, std::collections::BTreeMap<String, u32>) {
    Default::default()
}

async fn blocking<T: Send + 'static>(task: impl FnOnce() -> T + Send + 'static) -> T {
    tauri::async_runtime::spawn_blocking(task)
        .await
        .expect("desktop command task panicked")
}

/// The saved folder and what its files, the driver and the cards say. Runs nothing from the folder.
#[tauri::command]
pub async fn get_dlss5_status() -> Dlss5Status {
    blocking(|| status(settings::load_settings().dlss5_dir).0).await
}

/// Pick the tool folder. The webview passes no path and can't answer either dialog.
#[tauri::command]
pub async fn choose_dlss5_folder(app: AppHandle) -> Result<Dlss5Status, String> {
    blocking(move || {
        let current = settings::load_settings().dlss5_dir;
        if !cfg!(windows) {
            return Err("DLSS 5 is available on Windows only.".to_owned());
        }
        let Some(folder) = pick_folder(&app) else {
            return Ok(status(current).0);
        };
        let body = format!(
            "Folder: {folder}\n\nSceneWorks will run video2dlssnr.exe from this folder. It is not \
             made or checked by SceneWorks. Continue only if you trust it."
        );
        if !confirm_native_action(&app, "Use this DLSS 5 tool?", &body) {
            return Ok(status(current).0);
        }
        set_dlss5_dir(Some(folder.clone()))?;
        Ok(status(Some(folder)).0)
    })
    .await
}

/// Forget the folder. Its files stay where they are.
#[tauri::command]
pub async fn clear_dlss5_folder() -> Result<Dlss5Status, String> {
    blocking(|| {
        set_dlss5_dir(None)?;
        Ok(status(None).0)
    })
    .await
}

/// [`get_dlss5_status`], then start the tool on every ready card to see that it really runs there.
#[tauri::command]
pub async fn check_dlss5() -> Dlss5Status {
    #[cfg_attr(not(windows), allow(unused_mut, unused_variables))]
    let (mut status, ready) = blocking(|| status(settings::load_settings().dlss5_dir)).await;
    #[cfg(windows)]
    if let Some(folder) = &status.folder {
        for (gpu, adapter) in ready {
            if let Err(problem) = machine::probe(folder, adapter).await {
                status.ready = false;
                status.message = format!("GPU {gpu}: {problem}");
                break;
            }
        }
    }
    status
}

/// Reading the folder, the driver and the cards.
#[cfg(windows)]
mod machine {
    use super::{dlss5, parse_gpus, Facts, PciAddress};
    use std::convert::Infallible;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::time::Duration;

    use sceneworks_core::media_process::{self, ProcessError};
    use windows::core::PCWSTR;
    use windows::Wdk::Graphics::Direct3D::{
        D3DKMTCloseAdapter, D3DKMTOpenAdapterFromLuid, D3DKMTQueryAdapterInfo,
        D3DKMT_ADAPTERADDRESS, D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMLUID,
        D3DKMT_QUERYADAPTERINFO, KMTQAITYPE_ADAPTERADDRESS,
    };
    use windows::Win32::Foundation::{HWND, LUID};
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory6, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
    };
    use windows::Win32::Security::Cryptography::{
        CertGetNameStringW, CERT_NAME_SIMPLE_DISPLAY_TYPE,
    };
    use windows::Win32::Security::WinTrust::{
        WTHelperGetProvCertFromChain, WTHelperGetProvSignerFromChain,
        WTHelperProvDataFromStateData, WinVerifyTrust, WINTRUST_ACTION_GENERIC_VERIFY_V2,
        WINTRUST_DATA, WINTRUST_DATA_0, WINTRUST_FILE_INFO, WTD_CHOICE_FILE, WTD_REVOKE_NONE,
        WTD_STATEACTION_CLOSE, WTD_STATEACTION_VERIFY, WTD_UI_NONE,
    };

    /// The probe takes about six seconds on an RTX PRO 6000.
    const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

    pub(super) fn read(folder: &str) -> Facts {
        let folder = Path::new(folder);
        let missing: Vec<&str> = dlss5::REQUIRED_FILES
            .into_iter()
            .filter(|name| !folder.join(name).is_file())
            .collect();
        if !missing.is_empty() {
            return Facts {
                missing,
                ..Facts::default()
            };
        }
        let gpus = crate::settings::run_capture(
            "nvidia-smi",
            &[
                "--query-gpu=index,name,pci.bus_id,driver_version,compute_cap",
                "--format=csv,noheader",
            ],
        );
        Facts {
            missing,
            nvidia_signed: signer(&folder.join(dlss5::MODEL_DLL)).as_deref()
                == Some("NVIDIA Corporation"),
            gpus: parse_gpus(&gpus.unwrap_or_default()),
            adapters: adapters().unwrap_or_else(|error| {
                tracing::warn!(event = "dlss5_adapters_unreadable", %error, "no graphics adapters");
                Vec::new()
            }),
        }
    }

    /// Start the tool's own check on one card.
    pub(super) async fn probe(folder: &str, adapter: u32) -> Result<(), String> {
        let mut command = tokio::process::Command::new(Path::new(folder).join(dlss5::TOOL_EXE));
        command
            .args(["--probe-nr", "--adapter", &adapter.to_string()])
            // Don't flash a console window (CREATE_NO_WINDOW).
            .creation_flags(0x0800_0000);
        let output = media_process::run_command(
            command,
            None,
            PROBE_TIMEOUT,
            std::future::pending::<Infallible>(),
            media_process::read_tail,
        )
        .await
        .map_err(|error| match error {
            ProcessError::Spawn(error) => format!("{} did not start: {error}.", dlss5::TOOL_EXE),
            ProcessError::Io(error) => format!("the check did not finish: {error}"),
            ProcessError::Control(never, _) => match never {},
        })?;
        if output.status.success() {
            return Ok(());
        }
        let log = format!(
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Err(dlss5::tool_failure(&log, &output.status.to_string()))
    }

    /// Graphics adapters in the order the tool counts them (`EnumAdapterByGpuPreference`, high
    /// performance first).
    fn adapters() -> windows::core::Result<Vec<PciAddress>> {
        let factory: IDXGIFactory6 = unsafe { CreateDXGIFactory1() }?;
        let mut found = Vec::new();
        for index in 0.. {
            let adapter: Result<IDXGIAdapter1, _> = unsafe {
                factory.EnumAdapterByGpuPreference(index, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            };
            // The list ends with DXGI_ERROR_NOT_FOUND.
            let Ok(adapter) = adapter else { break };
            let luid = unsafe { adapter.GetDesc1() }?.AdapterLuid;
            // A software adapter has no PCI address, but it still takes up an index.
            found.push(pci_address(luid).unwrap_or(PciAddress {
                bus: u32::MAX,
                device: u32::MAX,
                function: u32::MAX,
            }));
        }
        Ok(found)
    }

    fn pci_address(luid: LUID) -> Option<PciAddress> {
        let mut open = D3DKMT_OPENADAPTERFROMLUID {
            AdapterLuid: luid,
            ..Default::default()
        };
        let mut address = D3DKMT_ADAPTERADDRESS::default();
        unsafe {
            D3DKMTOpenAdapterFromLuid(&mut open).ok().ok()?;
            let mut query = D3DKMT_QUERYADAPTERINFO {
                hAdapter: open.hAdapter,
                Type: KMTQAITYPE_ADAPTERADDRESS,
                pPrivateDriverData: (&raw mut address).cast(),
                PrivateDriverDataSize: size_of::<D3DKMT_ADAPTERADDRESS>() as u32,
            };
            let read = D3DKMTQueryAdapterInfo(&mut query);
            let _ = D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER {
                hAdapter: open.hAdapter,
            });
            read.ok().ok()?;
        }
        Some(PciAddress {
            bus: address.BusNumber,
            device: address.DeviceNumber,
            function: address.FunctionNumber,
        })
    }

    /// Who signed `path`, only when Windows trusts the signature and it matches the file's contents.
    fn signer(path: &Path) -> Option<String> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let mut file = WINTRUST_FILE_INFO {
            cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
            pcwszFilePath: PCWSTR(wide.as_ptr()),
            ..Default::default()
        };
        let mut data = WINTRUST_DATA {
            cbStruct: size_of::<WINTRUST_DATA>() as u32,
            dwUIChoice: WTD_UI_NONE,
            // Offline computers can't look up revocation.
            fdwRevocationChecks: WTD_REVOKE_NONE,
            dwUnionChoice: WTD_CHOICE_FILE,
            Anonymous: WINTRUST_DATA_0 { pFile: &mut file },
            dwStateAction: WTD_STATEACTION_VERIFY,
            ..Default::default()
        };
        let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
        // SAFETY: `file`, `wide` and `data` outlive both calls; the provider's data is read only
        // between VERIFY and CLOSE, which is when it is valid.
        unsafe {
            let trusted = WinVerifyTrust(HWND::default(), &mut action, (&raw mut data).cast()) == 0;
            let name = trusted.then(|| signer_name(&data)).flatten();
            data.dwStateAction = WTD_STATEACTION_CLOSE;
            WinVerifyTrust(HWND::default(), &mut action, (&raw mut data).cast());
            name
        }
    }

    unsafe fn signer_name(data: &WINTRUST_DATA) -> Option<String> {
        unsafe {
            let provider = WTHelperProvDataFromStateData(data.hWVTStateData);
            if provider.is_null() {
                return None;
            }
            let signer = WTHelperGetProvSignerFromChain(provider, 0, false, 0);
            if signer.is_null() {
                return None;
            }
            let certificate = WTHelperGetProvCertFromChain(signer, 0).as_ref()?.pCert;
            let mut name = [0u16; 256];
            let length = CertGetNameStringW(
                certificate,
                CERT_NAME_SIMPLE_DISPLAY_TYPE,
                0,
                None,
                Some(&mut name),
            );
            // The length counts the terminating zero.
            Some(String::from_utf16_lossy(
                &name[..(length as usize).saturating_sub(1)],
            ))
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_signature_counts_only_while_the_file_is_unmodified() {
            // An embedded Microsoft signature that every supported Windows has.
            let signed = std::env::var_os("SystemRoot")
                .map(std::path::PathBuf::from)
                .unwrap()
                .join("System32/ntoskrnl.exe");
            let name = signer(&signed).expect("ntoskrnl.exe is signed");
            assert!(name.starts_with("Microsoft"), "{name}");

            let dir = tempfile::tempdir().unwrap();
            let altered = dir.path().join("altered.exe");
            let mut bytes = std::fs::read(&signed).unwrap();
            let middle = bytes.len() / 2;
            bytes[middle] ^= 0xFF;
            std::fs::write(&altered, bytes).unwrap();
            assert_eq!(signer(&altered), None);
            // Not signed at all: this test binary.
            assert_eq!(signer(&std::env::current_exe().unwrap()), None);
        }

        /// Run by hand on a set-up PC, with `SCENEWORKS_DLSS5_DIR` naming the tool folder.
        #[test]
        #[ignore = "needs a Blackwell card and the user's tool"]
        fn the_tool_runs_on_every_ready_card() {
            let folder = std::env::var(dlss5::TOOL_DIR_ENV).unwrap();
            let facts = read(&folder);
            println!("{facts:#?}");
            let ready = super::super::evaluate(&facts).expect("ready");
            println!("{}", super::super::ready_message(&facts.gpus, &ready));
            for adapter in ready.into_values() {
                tauri::async_runtime::block_on(probe(&folder, adapter)).expect("the probe passes");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMI: &str = "0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 00000000:21:00.0, 621.47, 12.0\r\n\
                       1, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 00000000:C1:00.0, 621.47, 12.0\r\n";

    fn pci(bus: u32) -> PciAddress {
        PciAddress {
            bus,
            device: 0,
            function: 0,
        }
    }

    fn ready_facts() -> Facts {
        Facts {
            missing: Vec::new(),
            nvidia_signed: true,
            gpus: parse_gpus(SMI),
            adapters: vec![pci(0x21), pci(0xC1)],
        }
    }

    #[test]
    fn identical_cards_are_matched_by_pci_address_not_by_order() {
        let mut facts = ready_facts();
        assert_eq!(
            evaluate(&facts),
            Ok(BTreeMap::from([("0".into(), 0), ("1".into(), 1)]))
        );
        // Windows may list the second card first, with another vendor's card between them.
        facts.adapters = vec![pci(0xC1), pci(0x05), pci(0x21)];
        assert_eq!(
            evaluate(&facts),
            Ok(BTreeMap::from([("0".into(), 2), ("1".into(), 0)]))
        );
        // A card Windows does not list is left out rather than guessed.
        facts.adapters = vec![pci(0xC1)];
        let ready = evaluate(&facts).unwrap();
        assert_eq!(ready, BTreeMap::from([("1".into(), 0)]));
        assert_eq!(
            ready_message(&facts.gpus, &ready),
            "Ready on GPU 1 (NVIDIA RTX PRO 6000 Blackwell Workstation Edition)."
        );
        facts.adapters.clear();
        assert!(evaluate(&facts).unwrap_err().contains("graphics adapter"));
    }

    #[test]
    fn a_pci_segment_is_part_of_the_bus_number() {
        assert_eq!(parse_pci("00000000:C1:00.0"), Some(pci(0xC1)));
        assert_eq!(parse_pci("00000002:01:1F.3").unwrap().bus, 0x201);
        assert_eq!(parse_pci("[N/A]"), None);
    }

    #[test]
    fn every_problem_is_named() {
        let problem = |change: fn(&mut Facts)| {
            let mut facts = ready_facts();
            change(&mut facts);
            evaluate(&facts).unwrap_err()
        };
        assert_eq!(
            problem(|facts| facts.missing = vec![dlss5::MODEL_DLL]),
            "Missing from this folder: nvngx_dlssnr.dll."
        );
        assert!(problem(|facts| facts.nvidia_signed = false)
            .starts_with("nvngx_dlssnr.dll does not have a valid NVIDIA signature."));
        assert!(problem(|facts| facts.gpus.clear()).starts_with("No NVIDIA card could be read."));
        assert_eq!(
            problem(|facts| facts.gpus = parse_gpus(&SMI.replace("621.47", "616.02"))),
            "NVIDIA driver 616.02 is too old. Install 616.56 or newer."
        );
        assert!(problem(|facts| {
            facts.gpus = parse_gpus("0, NVIDIA GeForce RTX 4090, 00000000:21:00.0, 621.47, 8.9");
        })
        .ends_with("This PC has: NVIDIA GeForce RTX 4090."));
    }

    #[test]
    fn a_mixed_pc_is_ready_on_its_supported_card_only() {
        let mut facts = ready_facts();
        facts.gpus[0].compute_cap = 8.9;
        assert_eq!(evaluate(&facts), Ok(BTreeMap::from([("1".into(), 1)])));
    }

    #[test]
    fn a_worker_is_outdated_once_its_folder_is_changed_or_cleared() {
        assert!(worker_is_outdated(Some("D:/old"), Some("D:/new")));
        assert!(worker_is_outdated(Some("D:/old"), None));
        assert!(!worker_is_outdated(Some("D:/old"), Some("D:/old")));
        // A worker without DLSS 5, or none at all, is not using an old folder.
        assert!(!worker_is_outdated(None, Some("D:/new")));
    }

    #[test]
    fn the_worker_gets_a_folder_only_when_it_is_ready() {
        let blank = [
            ("SCENEWORKS_DLSS5_DIR", String::new()),
            ("SCENEWORKS_DLSS5_ADAPTERS", String::new()),
        ];
        let ready = evaluate(&ready_facts());
        assert_eq!(
            environment(Some("D:/tools"), &ready),
            [
                ("SCENEWORKS_DLSS5_DIR", "D:/tools".to_owned()),
                ("SCENEWORKS_DLSS5_ADAPTERS", "0=0,1=1".to_owned()),
            ]
        );
        assert_eq!(environment(Some("D:/tools"), &Err("old".into())), blank);
        assert_eq!(environment(None, &ready), blank);
    }
}
