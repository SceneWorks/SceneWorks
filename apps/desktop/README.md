# SceneWorks Desktop

SceneWorks Desktop packages the full SceneWorks AI image, video, and audio studio
as a single native application — no Docker, no terminal, no Python to install. It
is a [Tauri](https://tauri.app) shell (`net.trefry.sceneworks`, v0.7.3) that bundles
the SceneWorks API and runs generation on a native, platform-specific engine:

- **macOS** runs on Apple's **MLX** engine (Apple Silicon only).
- **Windows** runs on the native **candle / CUDA** engine (NVIDIA only).
- **Linux** runs on the native **candle / CUDA** engine (NVIDIA x86_64 only).

There is **no Python virtual environment**. Windows and Linux include a portable
API so the workspace can open without NVIDIA libraries when GPU setup fails.

> **Looking to run SceneWorks as a server instead?** See
> [Desktop vs. server](#desktop-vs-server) below and the root
> [README](../../README.md) for the Docker Compose stack.

---

## Table of contents

- [Hardware requirements](#hardware-requirements)
- [Install](#install)
- [First run](#first-run)
- [Where your files live](#where-your-files-live)
- [Keeping models on an external drive](#keeping-models-on-an-external-drive)
- [GPU memory tuning (macOS)](#gpu-memory-tuning-macos)
- [DLSS 5 in the Image Editor (Windows, experimental)](#dlss-5-in-the-image-editor-windows-experimental)
- [Supported features & known limitations](#supported-features--known-limitations)
- [Desktop vs. server](#desktop-vs-server)
- [Troubleshooting](#troubleshooting)

---

## Hardware requirements

SceneWorks generation is GPU-only on every platform. **There is no CPU
fallback.** Linux and Windows v1 require NVIDIA/CUDA; AMD/ROCm support is
tracked separately in Shortcut epic 10386.

### Windows

| Requirement | Detail |
| --- | --- |
| OS | Windows 10 or 11 (64-bit) |
| GPU for generation | NVIDIA, CUDA-capable |
| Driver for generation | **576.02 or newer** |
| VRAM | Per model class — see [VRAM by model](#vram-by-model). 12 GB runs most images; video and the larger image models want 24 GB+ |
| Disk | ~3 GB for the bundled GPU runtime downloaded on first run, plus model weights (tens of GB depending on what you pull) |

Blackwell (sm_120) GPUs are supported. The bundled CUDA 12.9 runtime forward-JITs
older PTX, so recent NVIDIA architectures work with a current driver.

### Linux

| Requirement | Detail |
| --- | --- |
| Architecture | x86_64 |
| Supported distro baseline | **Ubuntu 22.04 LTS or Ubuntu 24.04 LTS** |
| Best-effort distros | Fedora and Arch Linux (not release-gated; package names and WebKitGTK integration may differ) |
| Webview | **WebKitGTK 4.1** (`libwebkit2gtk-4.1-0` on Ubuntu) with GTK 3 |
| GPU for generation | **NVIDIA/CUDA only** for v1, Ampere (sm_80) through Blackwell (sm_120) |
| CUDA build baseline | `CUDA_COMPUTE_CAP=80`; packaged kernels provide the forward-compatible coverage used through Blackwell. Turing (sm_75) is not built or validated |
| Driver | **575.51.03 or newer** (checked before the first-run download) |
| Host packages | WebKitGTK 4.1, GTK 3, GStreamer libav, and **FFmpeg** (required for generated-video finalization) |
| VRAM | Per model class; 12 GB runs most images, while video and larger models want 24 GB+ |
| Disk | ~2 GB for the app-managed GPU runtime, plus model weights |

SceneWorks downloads its pinned CUDA 12.9/cuDNN 9/ONNX Runtime user-space
libraries. A system CUDA toolkit is not required; only the NVIDIA driver is.
Pre-Ampere GPUs, including Turing (sm_75), are outside the v1 package baseline.
AMD/ROCm and CPU-only generation are not a silent fallback: startup stops with
a requirement message before downloading the GPU runtime.

### macOS

| Requirement | Detail |
| --- | --- |
| OS | macOS **26.2 or newer** |
| Chip | **Apple Silicon** (M-series). Max / Ultra tiers recommended for video |
| Unified memory | **64 GB minimum**; **96 GB+ recommended** for video and the largest image models |
| Disk | Model weights only (tens of GB depending on what you pull) — no GPU runtime download on macOS |

Intel Macs are not supported (no MLX). See
[GPU memory tuning (macOS)](#gpu-memory-tuning-macos) for getting the most out of
unified memory.

### VRAM by model

There is no fixed "VRAM per tier" number — each model declares its own memory
floor. In the app, open **Model Manager**: every model shows its estimated
download size and minimum memory. Under the hood these come from the built-in
catalog (`config/manifests/builtin.models.jsonc`, `limits.minMemoryGb`). As a
rough guide:

- **Images** range from lightweight SDXL-class models up to ~30–60 GB for the
  largest models (SenseNova U1 wants 96 GB+ unified
  memory on Apple Silicon).
- **Video** (LTX-2.3, Wan 2.2) is the most demanding path; budget 24 GB+ VRAM on
  Windows and 96 GB+ unified memory on Mac for comfortable headroom.

If a job needs more memory than the device has, it fails with a precise reason
rather than hanging — see [Troubleshooting](#troubleshooting).

---

## Install

### Windows

1. Download and run the SceneWorks installer (`.exe`, NSIS). It can install
   per-user or per-machine.
2. If Microsoft Edge **WebView2** is not already present, the installer fetches
   and installs it silently.
3. Launch **SceneWorks** from the Start menu.

The CUDA runtime is **not** in the installer (it is too large for the installer
format), so the first launch downloads it — see [First run](#first-run).

### macOS

1. Open the SceneWorks `.dmg` and drag **SceneWorks** to **Applications**.
2. Launch it. The app is signed with a Developer ID and notarized, so it opens
   without a Gatekeeper override.

### Linux

Choose either Linux x86_64 package:

- Install the `.deb` on Ubuntu 22.04 or 24.04 with
  `sudo apt install ./SceneWorks_*.deb`. APT installs the declared
  `libwebkit2gtk-4.1-0`, `libgtk-3-0`, `gstreamer1.0-libav`, and `ffmpeg`
  runtime dependencies. The GStreamer libav plugin supplies the H.264 decoder
  used by WebKitGTK for MP4 preview playback; FFmpeg finalizes generated video.
- Make the AppImage executable with `chmod +x SceneWorks_*.AppImage`, then run
  it directly. The AppImage carries its GTK/WebKitGTK playback runtime, but the
  host must provide the `ffmpeg` executable (`sudo apt install ffmpeg` on
  Ubuntu). Release AppImages participate in the same signed in-app auto-update
  flow as the macOS and Windows builds.

The `.deb` does **not** self-update. Until SceneWorks publishes an APT repository,
install a newer `.deb` from the GitHub release when upgrading; installing it over
an existing package preserves the per-user SceneWorks data directories.

Both packages require an NVIDIA driver, but not a system CUDA toolkit. SceneWorks
downloads its pinned CUDA user-space runtime on first launch.

#### Build Linux packages locally

Linux bundles must be built on Linux. Use Ubuntu 22.04 as the baseline so the
AppImage remains compatible with both Ubuntu 22.04 and 24.04. Install the
[Tauri v2 Linux prerequisites](https://v2.tauri.app/start/prerequisites/), the
repository's normal Node/Rust prerequisites, and the GStreamer libav plugin:

```sh
sudo apt install gstreamer1.0-libav
```

The plugin must be present on the build host because Tauri copies the available
GStreamer playback libraries into the AppImage when
`bundleMediaFramework: true`. Then install dependencies for both apps and run
the opt-in package command:

```sh
npm --prefix apps/web ci
npm --prefix apps/desktop ci
npm --prefix apps/desktop run build:linux
```

This writes the AppImage and Debian package under
`target/release/bundle/{appimage,deb}/`. The ordinary
`npm --prefix apps/desktop run build` command produces the same two formats on
Linux because Tauri automatically merges `tauri.linux.conf.json`.

An Ubuntu 22.04 WSL2/WSLg distro can run the same commands for iterative
packaging and GUI checks. It does not replace the final install and launch smoke
test on a native Ubuntu 22.04/24.04 desktop.

SceneWorks sets `WEBKIT_DISABLE_DMABUF_RENDERER=1` before creating its Linux
webview. This avoids the blank-canvas and black-video failures that some
WebKitGTK/compositor/NVIDIA combinations exhibit with DMA-BUF. An explicitly
pre-set `WEBKIT_DISABLE_DMABUF_RENDERER` value is always preserved. To opt back
into DMA-BUF without setting WebKit's variable directly, launch with
`SCENEWORKS_WEBKIT_DMABUF=1`; use that override only after verifying canvas and
video playback on the target driver and desktop session.

The Debian package intentionally uses the host's WebKitGTK 4.1 and GTK 3 through
the package dependencies above, including `gstreamer1.0-libav` for H.264 video
decoding. The AppImage follows Tauri's portable model: WebKitGTK and GTK are
bundled from the Ubuntu 22.04 build host, and Tauri's additional GStreamer
playback libraries are included (`bundleMediaFramework: true`). This keeps MP4
previews working on a stock supported Ubuntu install rather than relying on
multimedia plugins that happen to be present on the build or user machine.

AppImage packaging excludes host NVIDIA driver libraries, including `libcuda.so`
and NVML, through `apps/desktop/.appimageignore`. The host's installed NVIDIA
driver supplies those libraries; the CUDA toolkit, cuDNN, and playback libraries
remain bundled or provisioned as above. Both Linux packaging workflows inspect
the finished AppImages before uploading them or attaching them to a release:

```sh
npm --prefix apps/desktop run check:linux-drivers -- --appimage /absolute/path/SceneWorks.AppImage
```

The check requires Linux for extraction, but no GPU or FUSE mount. It rejects
driver libraries and driver symlinks anywhere in the image. Exclusion happens
while creating the SquashFS image, before Tauri creates updater signatures.

Inspect a built Debian package's dependency declaration with:

```sh
dpkg-deb -f target/release/bundle/deb/*.deb Depends
```

---

## First run

On first launch, choose your workspace paths. SceneWorks checks the GPU and
prepares the generation worker before opening the workspace. If GPU setup fails,
SceneWorks opens the workspace with local CPU tools and shows the reason GPU
features are unavailable.

### Windows

For generation, SceneWorks checks for a supported NVIDIA GPU and driver 576.02 or
newer. On the first successful check, it downloads the CUDA 12.9 runtime, cuDNN,
and ONNX Runtime GPU provider (~2.7 GB) to `%APPDATA%\SceneWorks\gpu-runtime`.
Later launches reuse a complete, version-matched installation.

### Linux

For generation, SceneWorks checks for a supported NVIDIA GPU and driver 575.51.03
or newer. The first successful check downloads the pinned Linux CUDA 12.9, cuDNN
9, cuFFT, nvJitLink, NVRTC and ONNX Runtime GPU files (~1.9 GB) to
`$XDG_DATA_HOME/SceneWorks/gpu-runtime` (default
`~/.local/share/SceneWorks/gpu-runtime`). Later launches reuse a complete installation.

To enable GPU generation on a disconnected Windows or Linux machine, pre-stage
the runtime for that platform. See [Offline / air-gapped install](docs/offline-install.md).

### macOS

SceneWorks checks Metal before starting the included MLX worker.

### All platforms

- The first-run splash lets you pick where your **data**, **config**, and
  **model cache** live (or accept the defaults below).
- **Model weights are not bundled.** Download the models you want from
  **Model Manager** inside the app. The first generation with a given model pulls
  its weights into the cache, so it is slower than subsequent runs.

---

## Where your files live

SceneWorks stores data under per-user OS locations. You can override the data and
config locations on the first-run splash (or later in **Settings**); the
environment variables in parentheses override them for advanced setups.

### Windows

| What | Location |
| --- | --- |
| Projects & app data | `%APPDATA%\SceneWorks\data` (`SCENEWORKS_DATA_DIR`) |
| Config & manifests | `%APPDATA%\SceneWorks\config` (`SCENEWORKS_CONFIG_DIR`) |
| Cache | `%LOCALAPPDATA%\SceneWorks\cache` |
| Logs | `%LOCALAPPDATA%\SceneWorks\logs` |
| GPU runtime | `%APPDATA%\SceneWorks\gpu-runtime` |
| Model weights | `%USERPROFILE%\.cache\huggingface` (`HF_HOME`) |

### macOS

| What | Location |
| --- | --- |
| Projects & app data | `~/Library/Application Support/SceneWorks/data` (`SCENEWORKS_DATA_DIR`) |
| Config & manifests | `~/Library/Application Support/SceneWorks/config` (`SCENEWORKS_CONFIG_DIR`) |
| Cache | `~/Library/Caches/SceneWorks` |
| Logs | `~/Library/Logs/SceneWorks` |
| Model weights | `~/.cache/huggingface` (`HF_HOME`) |

### Linux

| What | Location |
| --- | --- |
| Projects & app data | `$XDG_DATA_HOME/SceneWorks` (default `~/.local/share/SceneWorks`) |
| Config & manifests | `$XDG_CONFIG_HOME/SceneWorks` (default `~/.config/SceneWorks`) |
| Cache | `$XDG_CACHE_HOME/SceneWorks` (default `~/.cache/SceneWorks`) |
| Logs | `$XDG_STATE_HOME/SceneWorks/logs` (default `~/.local/state/SceneWorks/logs`) |
| GPU runtime | `$XDG_DATA_HOME/SceneWorks/gpu-runtime` |
| Model weights | `$XDG_CACHE_HOME/SceneWorks/huggingface` (`HF_HOME`) |

Model weights default to the shared Hugging Face cache so SceneWorks reuses
anything already downloaded by other tools on the machine (and vice versa). Point
`HF_HOME` (or the splash field) at a larger drive if your boot volume is tight.

If you point it at an external or network drive, read
[Keeping models on an external drive](#keeping-models-on-an-external-drive) next — SceneWorks can
keep its own working copies of the models you actually use so they still load when that drive is
disconnected.

## Keeping models on an external drive

Your **model library** is the Hugging Face folder above: the authoritative copy of every model you
have downloaded. It can live on an external or network drive. When it does, SceneWorks can also
keep a **local copy** of each model you actually generate with, inside its own storage, so that
model keeps working when the drive is not attached.

Two locations, two different jobs:

| | Model library | Local model copies |
| --- | --- | --- |
| What it is | every model you have downloaded | working copies of the models you have actually used |
| Where | wherever you pointed `HF_HOME` | inside SceneWorks' own data folder |
| Managed by | you (and any other tool sharing the cache) | SceneWorks, within a size limit you set |
| Survives the drive being unplugged | no | yes |

### Turning it on

**Settings → Local model copies → "Keep a working copy of models from external libraries."**
It is **off by default**, and **takes effect after a restart**. You also set the size limit
("use at most N GiB") and how long an unused copy is kept ("remove copies unused for N days")
there.

Copies are made in the background, after a generation finishes — never in the middle of one, and
never by downloading anything. SceneWorks copies bytes that are already on your drive. Nothing is
copied until you have generated with that model at least once, so the cache only ever fills with
models you actually use.

If the local copies would land on the *same* volume as the library, Settings says so: they then
protect against neither a disconnect nor a slow drive, and only use extra space.

### What each badge means

In **Model Manager**, every model shows where it will load from:

| Badge | Meaning |
| --- | --- |
| **local copy** | a SceneWorks-owned copy is on this machine; loads even if the library is disconnected |
| **on external library** | installed, and will load from the library drive |
| **library disconnected** | installed, but the library holding it is not attached right now |
| **incomplete** | the library is attached but this model's files are not all there |
| **not installed** | not downloaded yet |

Use **Keep locally** to pin a copy so automatic cleanup never removes it, and **Remove local copy**
to reclaim its space. Removing a local copy never touches the model library — the model stays
installed and simply goes back to loading from the drive.

### Limits worth knowing

- Two models keep an **optional** extra component (currently Qwen-Image and ACE-Step v1.5 Turbo)
  that is *not* copied locally. The model itself still works while the drive is disconnected; a
  generation that needs that optional component does not.
- A model whose download was recorded without an exact revision cannot be served from a local copy
  and always loads from the library.
- LoRAs and control overlays are not part of this feature; they always load from the library.

Service credentials (gated Hugging Face / Civitai tokens) are **not** stored in
these folders — they go in the per-user OS keychain (Windows Credential Manager,
macOS Keychain, or Linux Secret Service through GNOME Keyring/KWallet). Add them
under **Settings → Service credentials**.

---

## GPU memory tuning (macOS)

On Apple Silicon, CPU and GPU share one pool of unified memory. macOS caps how
much of that pool the GPU may "wire" (hold resident). For the largest models —
especially video on 64 GB machines — raising that cap can be the difference
between a job running and a job failing on allocation.

The current cap is shown in **Settings** (alongside total unified memory).
SceneWorks reads it but does not change it. To raise it yourself:

```sh
# Example: allow the GPU to wire up to ~56 GB on a 64 GB machine.
sudo sysctl iogpu.wired_limit_mb=57344
```

Pick a value in MB that leaves headroom for macOS and other apps. A common
starting point is ~85–90% of total unified memory:

- 64 GB → try `57344` (56 GB)
- 96 GB → try `86016` (84 GB)
- 128 GB → try `114688` (112 GB)

**Tradeoffs and cautions:**

- Setting it too high starves macOS and other apps; the system can become
  unstable or swap heavily. Increase gradually and watch memory pressure in
  Activity Monitor.
- The setting is **not persistent** — it resets on reboot. Re-run the command, or
  add it to a launch daemon if you want it to stick.
- This only helps when the GPU was being throttled by the wired limit; it does not
  create memory that isn't there. If a model's floor exceeds your total unified
  memory, more weights/quantization or a smaller model is the answer.

---

## DLSS 5 in the Image Editor (Windows, experimental)

The Image Editor can run NVIDIA's DLSS 5 Neural Rendering over a picture. It adds
light, material and skin detail, and the result is a new layer.

SceneWorks does not include or download the tool. Put these three files in one
folder of your own:

- `video2dlssnr.exe` and `nvngx.dll_dlssnr.dll`, from the video2dlssnr project
- `nvngx_dlssnr.dll`, an unmodified copy signed by NVIDIA

You also need an RTX 50-series or RTX PRO Blackwell card and NVIDIA driver 616.56 or
newer.

1. Open **Settings → Device → DLSS 5**, click **Choose…** and pick the folder.
2. Click **Check**. It starts the tool on each supported card and says what is wrong
   if it can't run.
3. Restart the inference worker when asked.
4. In the Image Editor, open the **DLSS 5** tool, pick a style and click **Apply
   DLSS 5**.

Pictures must be at least 256 pixels on each side. The folder can be chosen only in
the desktop app. Browsers on your network can use the tool but can't change it.

---

## Supported features & known limitations

SceneWorks advertises capabilities per device, so the UI only offers what the
current machine can actually run.

Windows and Linux run the same `backend-candle` build, so they advertise the same
capability set.

| Capability | macOS (MLX) | Windows / Linux (candle / CUDA) |
| --- | --- | --- |
| Image generate / edit / detail | ✅ | ✅ |
| Image VQA / interleave | ✅ | ✅ |
| Video generate / extend / bridge | ✅ | ✅ |
| Audio generate (speech / SFX / music / voice clone) | ✅ | ✅ |
| Person replace (VACE) | ✅ (native MLX `wan_vace`) | ✅ (native candle `wan_vace`) |
| Pose / keypoint / person detect & track | ✅ | ✅ |
| Person-track **segmentation** (replace masks) | ✅ (MLX SAM3, SAM2 opt-in) | ✅ (candle SAM3) |
| Image / video upscale | ✅ | ✅ |
| Standalone **image segmentation** (`image_segment`) | ✅ | ⏳ not yet ported off-Mac |
| DLSS 5 in the Image Editor (your own tool) | — | Windows with an RTX 50-series or RTX PRO Blackwell card |
| LoRA training (image & video) | ✅ | ✅ (see Training Quickstart) |

Notes:

- **Person replacement (VACE).** On Mac this runs end-to-end on the native MLX
  `wan_vace` provider (validated on Apple Silicon, including character-LoRA runs).
  On Windows and Linux it runs the candle `wan_vace` provider in-process. Both are
  native; there is no Python/torch worker to fall back to on any platform, so a
  model or payload shape outside the native lane is refused with a reason rather
  than silently downgraded. The candle VACE provider does not accept LoRAs or
  on-the-fly quantization, so those shapes stay Mac-only.
- **Audio** synthesis is candle-native and ships on every desktop build, including
  the macOS one — speech, sound effects, music, and voice cloning run in-process on
  all three platforms.
- **Segmentation.** The SAM3 masks behind Replace-Person run on both lanes (native
  MLX on Mac, candle off-Mac), so a person track carries real masks everywhere. The
  standalone `image_segment` utility job is still Mac-only MLX, and the SAM2
  box-prompt segmenter is a Mac-only opt-in.
- **LoRA training** is supported on every platform. See
  [TRAINING_QUICKSTART.md](../../documents/TRAINING_QUICKSTART.md) for per-target
  notes, dataset sizes, and VRAM/disk guidance.

### Windows GPU validation

| Tier | GPU | Status | Notes |
| --- | --- | --- | --- |
| High-end | NVIDIA RTX PRO 6000 Blackwell (96 GB) | ✅ Validated | Full happy path end-to-end: Qwen image (~36 s incl. load), native LTX-2.3 text-to-video (~80 s for a 2 s 768×512 clip), and 720p timeline export |
| Other CUDA | RTX 30/40-series, etc. | ⏳ Untested | Expected to work with driver ≥ 576.02; not yet formally validated |
| No NVIDIA GPU | — | ❌ Unsupported | Generation requires an NVIDIA GPU; no CPU/AMD fallback |

Performance numbers are indicative of the validated hardware and will vary by GPU,
model, and settings.

---

## Desktop vs. server

SceneWorks ships in two forms from the same codebase:

| | **Desktop** (this app) | **Server** (Docker) |
| --- | --- | --- |
| Install | One installer, no Docker | `docker compose` stack |
| Engine | MLX (Mac) / candle CUDA (Windows and Linux), in-app | candle CUDA worker container (NVIDIA + container toolkit) |
| Access | Local app window, loopback only | Web UI over the network (opt-in, token-gated) |
| Credentials | OS keychain | `0600 credentials.json` / env vars |
| Paths | Per-user OS app-data dirs | Fixed `/sceneworks/*` volumes |
| Best for | A single creator on one workstation | Shared/remote GPUs, multiple users, headless hosts |

**Use the desktop app** when you want a turnkey studio on your own Windows, Linux, or Mac
workstation. **Use the server stack** when the GPU lives on another machine, when
several people share it, or when you want a headless/LAN deployment. The Docker
stack lives at the repo root (`docker-compose.yml`); see the root
[README](../../README.md) for setup and access-control details.

---

## Troubleshooting

### Where the logs are

| Platform | Logs directory |
| --- | --- |
| macOS | `~/Library/Logs/SceneWorks/` |
| Windows | `%LOCALAPPDATA%\SceneWorks\logs\` |
| Linux | `$XDG_STATE_HOME/SceneWorks/logs/` (default `~/.local/state/SceneWorks/logs/`) |

Key files: `api.log` (the API), and the engine worker log — `mlx-worker.log` on
macOS, `candle-worker.log` on Windows/Linux. The current session's logs are also visible
in-app on the **Logs** screen.

### Common issues

**Windows: "GPU features on Windows require an NVIDIA (CUDA) GPU."**
No supported NVIDIA GPU was detected. The local workspace remains available.
Generation on Windows requires a supported NVIDIA GPU.

**Windows: "requires NVIDIA driver 576.02 or newer."**
Your driver is below the floor for the bundled CUDA 12.9 runtime. Update your
NVIDIA driver from the GeForce/Studio app or nvidia.com, then relaunch.

**Windows: "GPU runtime setup failed."**
The first-run CUDA runtime download did not complete (network/disk). Check your
connection and free space, then restart SceneWorks. The download resumes
into `%APPDATA%\SceneWorks\gpu-runtime`. On a machine with no internet access, pre-stage
the runtime instead — see [Offline / air-gapped install](docs/offline-install.md).

**Linux: "GPU runtime setup failed" / "missing shared libraries."**
The first-run runtime download or ELF dependency check did not complete. Retry
after checking network and disk space. The message names each library `ldd` could
not resolve; install whichever package provides them and relaunch — if that is
`libgomp`, the GNU OpenMP runtime is `sudo apt install libgomp1` on Debian/Ubuntu
or `sudo dnf install libgomp` on Fedora/RHEL. On an immutable/atomic distribution
(Bazzite, Silverblue, Bluefin, …) there is no `dnf`/`apt` writing into the running
system: layer the package with `rpm-ostree install <package>` and reboot — a
layered package only arrives on the next boot — or start SceneWorks from a
toolbox/distrobox container that already has it. A name beginning `libcuda` or
`libnvidia-ml` is installed by the NVIDIA driver rather than by a distribution
package, so install or update the driver and reboot instead. Offline machines can
copy a provisioned Linux runtime as described in
[Offline / air-gapped install](docs/offline-install.md).

**Linux: "GPU features on Linux require an NVIDIA (CUDA) GPU."**
Linux v1 supports NVIDIA GPUs from Ampere through Blackwell with driver
575.51.03 or newer. If `nvidia-smi` is missing or does not list the GPU, install
or update the NVIDIA driver and restart SceneWorks. AMD/ROCm (epic 10386),
CPU-only generation, and Turing (sm_75) are not supported by this v1 package.

**Linux: generated video fails during finalization / `ffmpeg` is missing.**
Install FFmpeg (`sudo apt install ffmpeg` on Ubuntu, `sudo dnf install ffmpeg`
on Fedora after enabling the appropriate multimedia repository, or
`sudo pacman -S ffmpeg` on Arch), then retry the job.

**"The external model library holding this installed model is disconnected."**
The drive holding your model library is not attached, and this model has no local copy. Reconnect
the drive and retry — the job is refused rather than re-downloading, and your installed models and
their download receipts are left exactly as they were. Nothing is lost by unplugging the drive.
To make a model survive this, generate with it once while the drive is attached and leave
[Local model copies](#keeping-models-on-an-external-drive) on, or press **Keep locally** on it in
Model Manager.

**A model shows "library disconnected" even though the drive is plugged in.**
The folder is there but it is not the same library SceneWorks recorded — a different drive
mounted at the same path, or the library was moved. SceneWorks fails closed here rather than
guessing, because guessing wrong would silently re-download or serve the wrong weights. The
reconnect prompt offers to point SceneWorks at the library's new location; it re-binds the
identity without downloading anything or rewriting any receipts. Moving the library to a new path
on the *same* drive is recognized automatically and needs no action.

**Generation still works but Settings shows no storage numbers / the cache card looks stuck.**
The cache status view is temporarily unavailable while SceneWorks is copying a model into local
storage or running its periodic cleanup. It recovers on its own once that finishes; the numbers
are cosmetic and nothing is wrong with the copies themselves.

**"The local API did not start in time."**
The bundled API didn't become healthy within the startup window. Retry from the
setup screen; if it persists, check `api.log` in the logs directory above.

**A model out-of-memories (OOM) / a job fails with a memory reason.**
The model's memory floor exceeds what's available. Options:
- Choose a smaller or more heavily quantized model in **Model Manager** (model
  cards show the minimum memory).
- On macOS, raise the GPU wired limit — see
  [GPU memory tuning (macOS)](#gpu-memory-tuning-macos).
- Close other GPU-heavy apps to free memory.

Because each engine enforces what it can actually serve, an unservable job fails
**loudly with a precise reason** rather than hanging — check the worker log for
the exact cause.

**A Mac video / replace-person job seems stuck "queued."**
The MLX worker claims one job at a time; a long job in flight holds the slot.
Check `mlx-worker.log` — if nothing is being claimed, the worker may not be idle.

**Gated model won't download (401 / auth error).**
Add the service token under **Settings → Service credentials** (e.g.
`huggingface.co` for gated Hugging Face repos). Credential changes take effect on
the next worker restart.

**Linux: "Secret Service is unavailable or locked."**
SceneWorks stores desktop tokens through the freedesktop Secret Service API. Start
and unlock GNOME Keyring or KWallet in your graphical login session, and make sure
the app has a D-Bus user session, then save the token again. Minimal window-manager
or headless sessions need to launch a compatible Secret Service daemon first; use
the server deployment's restricted credential file instead when no desktop secret
store is available.

To validate persistence on a Linux desktop, save a temporary Hugging Face token,
quit SceneWorks completely, relaunch it, and confirm Settings still shows the
credential without “token missing.” Maintainers can also exercise the native
write/new-entry/read/delete flow with:

```sh
cargo test -p sceneworks-desktop linux_secret_service_round_trip -- --ignored
```
