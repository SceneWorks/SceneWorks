//! DLSS 5 (NVIDIA Neural Rendering) for the Image Editor (SW-F396): the typed `image_dlss5` job
//! contract, and the setup the desktop shell hands its GPU workers.
//!
//! The pass runs the USER'S OWN copy of `video2dlssnr` as a separate process. SceneWorks does not
//! ship, host or download that program or NVIDIA's `nvngx_dlssnr.dll`. Which program runs is
//! therefore decided in exactly one place: the desktop shell reads the folder its user confirmed in
//! a native dialog and passes it in the worker's spawn environment ([`TOOL_DIR_ENV`]). No request or
//! job payload carries a path.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// The program the worker runs.
pub const TOOL_EXE: &str = "video2dlssnr.exe";
/// The tool's loader for NVIDIA's DLL. It must sit beside the program.
pub const TOOL_SHIM: &str = "nvngx.dll_dlssnr.dll";
/// NVIDIA's Neural Rendering model. The only one of the three files that NVIDIA signs.
pub const MODEL_DLL: &str = "nvngx_dlssnr.dll";
/// Every file the tool folder must hold.
pub const REQUIRED_FILES: [&str; 3] = [TOOL_EXE, TOOL_SHIM, MODEL_DLL];

/// The oldest NVIDIA driver that can run Neural Rendering.
pub const MIN_DRIVER: (u32, u32) = (616, 56);
/// The compute capability of the only supported cards: the RTX 50-series generation (Blackwell).
pub const MIN_COMPUTE_CAP: f32 = 12.0;

/// Spawn environment: the confirmed tool folder. Set only by the desktop shell, and only when its
/// setup check passes.
pub const TOOL_DIR_ENV: &str = "SCENEWORKS_DLSS5_DIR";
/// Spawn environment: the Direct3D adapter of every ready GPU, see [`format_adapters`].
pub const ADAPTERS_ENV: &str = "SCENEWORKS_DLSS5_ADAPTERS";

/// Smallest side the pass accepts. A 64 px image makes the driver reset the device, which disturbs
/// everything else on that GPU; 256 px is the smallest size verified to run.
pub const MIN_SIDE: u32 = 256;
/// Largest side verified to run (8192×2048 and 256×8192).
pub const MAX_SIDE: u32 = 8192;
/// Largest area verified to run (4096×4096). The model refuses 8192×8192.
pub const MAX_PIXELS: u64 = 4096 * 4096;

/// GPU memory one pass needs, in GiB. Measured on driver 621.47 as 0.27 GiB at 256², 0.54 at 1024²,
/// 0.83 at 2048² and 1.99 at 4096², with some room added.
pub fn required_vram_gb(width: u32, height: u32) -> f64 {
    0.6 + 0.1 * (f64::from(width) * f64::from(height) / 1_000_000.0)
}

/// Refuse a pass that needs more GPU memory than `free_gb`, the GiB free on the card.
pub fn check_free_vram(width: u32, height: u32, free_gb: f64) -> Result<(), String> {
    let required = required_vram_gb(width, height);
    if free_gb >= required {
        return Ok(());
    }
    Err(format!(
        "Not enough GPU memory for DLSS 5: this {width}×{height} image needs about \
         {required:.1} GB and {free_gb:.1} GB is free."
    ))
}

/// The tool's `--adapter` is an index into Direct3D's high-performance adapter order, not the
/// `nvidia-smi` index that names a SceneWorks worker's GPU. The shell matches the two by PCI address
/// and passes the result as `gpu=adapter` pairs (`"0=1,1=0"`), ready GPUs only.
pub fn format_adapters(adapters: &BTreeMap<String, u32>) -> String {
    adapters
        .iter()
        .map(|(gpu, adapter)| format!("{gpu}={adapter}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// The Direct3D adapter of `gpu_id` in a [`format_adapters`] value; `None` when that GPU is not ready.
pub fn adapter_for_gpu(adapters: &str, gpu_id: &str) -> Option<u32> {
    adapters.split(',').find_map(|pair| {
        let (gpu, adapter) = pair.split_once('=')?;
        (gpu.trim() == gpu_id)
            .then(|| adapter.trim().parse().ok())
            .flatten()
    })
}

/// The model's look.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Dlss5Style {
    #[default]
    Default,
    Natural,
    Cinematic,
}

impl Dlss5Style {
    /// The tool's `--nr-style` value.
    pub fn index(self) -> u8 {
        match self {
            Dlss5Style::Default => 0,
            Dlss5Style::Natural => 1,
            Dlss5Style::Cinematic => 2,
        }
    }
}

const fn one() -> f32 {
    1.0
}

/// The settings of one pass. Every amount runs from 0 to 2, with 1 as the model's normal result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Dlss5Settings {
    #[serde(default)]
    pub style: Dlss5Style,
    /// How much of the result to keep: 0 is the original, above 1 exaggerates the change.
    #[serde(default = "one")]
    pub strength: f32,
    #[serde(default = "one")]
    pub structure: f32,
    #[serde(default = "one")]
    pub tone: f32,
    /// Skin structure. Absent leaves skin to the model. A value also turns on the model's automatic
    /// mask, because the tool ignores the skin amount without it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skin: Option<f32>,
}

impl Default for Dlss5Settings {
    fn default() -> Self {
        Self {
            style: Dlss5Style::Default,
            strength: one(),
            structure: one(),
            tone: one(),
            skin: None,
        }
    }
}

impl Dlss5Settings {
    pub fn validate(&self) -> Result<(), String> {
        let amounts = [
            ("strength", Some(self.strength)),
            ("structure", Some(self.structure)),
            ("tone", Some(self.tone)),
            ("skin", self.skin),
        ];
        for (name, amount) in amounts {
            if amount.is_some_and(|amount| !(0.0..=2.0).contains(&amount)) {
                return Err(format!("{name} must be between 0 and 2"));
            }
        }
        Ok(())
    }

    /// The tool's arguments for these settings.
    ///
    /// Strength uses the tool's blend (`--nr-detail`). Its `--nr-intensity` stops having any effect
    /// above 1. `--nr-arch-spoof 0` keeps the tool's older-card workaround off.
    pub fn tool_args(&self) -> Vec<String> {
        let mut args: Vec<String> = [
            ("--nr-style", self.style.index().to_string()),
            ("--nr-detail", self.strength.to_string()),
            ("--nr-local-structure", self.structure.to_string()),
            ("--nr-local-tone", self.tone.to_string()),
            ("--nr-arch-spoof", "0".to_owned()),
        ]
        .into_iter()
        .flat_map(|(flag, value)| [flag.to_owned(), value])
        .collect();
        if let Some(skin) = self.skin {
            args.extend([
                "--nr-auto-mask".to_owned(),
                "--nr-skin".to_owned(),
                skin.to_string(),
            ]);
        }
        args
    }
}

/// The typed `image_dlss5` job payload.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageDlss5JobPayload {
    pub project_id: String,
    pub source_asset_id: String,
    #[serde(default)]
    pub settings: Dlss5Settings,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
}

impl ImageDlss5JobPayload {
    /// Parse and validate a job payload. Fields the job store attaches are not part of the contract
    /// and are ignored.
    pub fn from_job_payload(payload: &Map<String, Value>) -> Result<Self, String> {
        let parsed: Self = serde_json::from_value(Value::Object(payload.clone()))
            .map_err(|error| format!("invalid image_dlss5 request: {error}"))?;
        if parsed.project_id.trim().is_empty() {
            return Err("projectId is required".to_owned());
        }
        if parsed.source_asset_id.trim().is_empty() {
            return Err("sourceAssetId is required".to_owned());
        }
        parsed.settings.validate()?;
        Ok(parsed)
    }
}

/// Refuse an image size outside the verified range, before the tool sees it.
pub fn check_image_size(width: u32, height: u32) -> Result<(), String> {
    if width.min(height) < MIN_SIDE {
        return Err(format!(
            "DLSS 5 needs an image at least {MIN_SIDE} pixels on each side; this one is {width}×{height}."
        ));
    }
    if width.max(height) > MAX_SIDE || u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(format!(
            "DLSS 5 works on images up to 4096×4096 pixels in area and {MAX_SIDE} pixels on a side; \
             this one is {width}×{height}."
        ));
    }
    Ok(())
}

/// Why a run failed. The tool prints `ERROR:` lines and, for a Direct3D failure, the reason on the line after.
pub fn tool_failure(log: &str, status: &str) -> String {
    let lines: Vec<&str> = log.lines().map(str::trim).collect();
    let Some(index) = lines.iter().rposition(|line| line.starts_with("ERROR:")) else {
        return format!("The DLSS 5 tool stopped unexpectedly ({status}).");
    };
    let mut reason = lines[index]
        .trim_start_matches("ERROR:")
        .trim()
        .trim_end_matches('.')
        .to_owned();
    if let Some(detail) = lines
        .get(index + 1)
        .filter(|line| line.starts_with("HRESULT"))
    {
        reason = format!("{reason} ({})", detail.trim_end_matches('.'));
    }
    format!("The DLSS 5 tool reported: {reason}.")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(payload: Value) -> Result<ImageDlss5JobPayload, String> {
        ImageDlss5JobPayload::from_job_payload(payload.as_object().expect("object"))
    }

    #[test]
    fn adapters_round_trip_and_miss_unready_gpus() {
        let adapters = BTreeMap::from([("0".to_owned(), 1), ("1".to_owned(), 0)]);
        let wire = format_adapters(&adapters);
        assert_eq!(wire, "0=1,1=0");
        assert_eq!(adapter_for_gpu(&wire, "0"), Some(1));
        assert_eq!(adapter_for_gpu(&wire, "1"), Some(0));
        assert_eq!(adapter_for_gpu(&wire, "2"), None);
        assert_eq!(adapter_for_gpu("", "0"), None);
    }

    #[test]
    fn defaults_are_the_default_style_at_normal_strength_without_a_mask() {
        let payload = parse(json!({ "projectId": "p", "sourceAssetId": "a" })).expect("valid");
        assert_eq!(payload.settings, Dlss5Settings::default());
        let args = payload.settings.tool_args().join(" ");
        assert_eq!(
            args,
            "--nr-style 0 --nr-detail 1 --nr-local-structure 1 --nr-local-tone 1 --nr-arch-spoof 0"
        );
    }

    #[test]
    fn a_skin_amount_turns_on_the_mask_it_depends_on() {
        let payload = parse(json!({
            "projectId": "p", "sourceAssetId": "a",
            "settings": { "style": "cinematic", "strength": 1.5, "skin": 0.5 }
        }))
        .expect("valid");
        let args = payload.settings.tool_args().join(" ");
        assert!(args.starts_with("--nr-style 2 --nr-detail 1.5 "), "{args}");
        assert!(args.ends_with("--nr-auto-mask --nr-skin 0.5"), "{args}");
    }

    #[test]
    fn bad_settings_and_unknown_settings_are_refused() {
        for settings in [
            json!({ "strength": 2.1 }),
            json!({ "structure": -0.1 }),
            json!({ "skin": 3 }),
            json!({ "style": "extreme" }),
            // Nothing in a request can name a program or a folder.
            json!({ "toolDir": "C:/evil" }),
        ] {
            let result =
                parse(json!({ "projectId": "p", "sourceAssetId": "a", "settings": settings }));
            assert!(result.is_err(), "{settings}");
        }
        assert!(parse(json!({ "projectId": " ", "sourceAssetId": "a" })).is_err());
        assert!(parse(json!({ "projectId": "p", "sourceAssetId": "" })).is_err());
    }

    #[test]
    fn a_pass_the_card_has_no_room_for_is_refused_with_the_numbers() {
        assert_eq!(check_free_vram(4096, 4096, 2.5), Ok(()));
        assert_eq!(
            check_free_vram(4096, 4096, 1.5).unwrap_err(),
            "Not enough GPU memory for DLSS 5: this 4096×4096 image needs about 2.3 GB and 1.5 GB is free."
        );
        // The same card still has room for a smaller picture.
        assert_eq!(check_free_vram(1024, 1024, 1.5), Ok(()));
    }

    #[test]
    fn only_verified_image_sizes_are_accepted() {
        for (width, height) in [(256, 256), (4096, 4096), (8192, 2048), (256, 8192)] {
            assert!(check_image_size(width, height).is_ok(), "{width}x{height}");
        }
        for (width, height) in [
            (64, 64),
            (255, 1024),
            (8192, 8192),
            (8193, 256),
            (4097, 4096),
        ] {
            assert!(check_image_size(width, height).is_err(), "{width}x{height}");
        }
    }

    #[test]
    fn a_failure_names_the_tools_own_reason() {
        assert_eq!(
            tool_failure(
                "Device ready
ERROR: gpu.cpp:890  failed: Map
    HRESULT 0x887A0005: Suspended.
",
                "exit code: 1"
            ),
            "The DLSS 5 tool reported: gpu.cpp:890  failed: Map (HRESULT 0x887A0005: Suspended)."
        );
        assert_eq!(
            tool_failure(
                "Device ready
",
                "exit code: 0xc0000005"
            ),
            "The DLSS 5 tool stopped unexpectedly (exit code: 0xc0000005)."
        );
    }
}
