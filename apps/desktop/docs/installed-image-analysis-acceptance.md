# Installed image analysis acceptance

Use a package built with the qualified detector binding and a dedicated no-NVIDIA test host. This witness drives the installed Tauri window through its splash and React startup with native WebDriver. It opens the Advanced and Simple Library previews and both catalog and direct-file Image Editor sources. It reads the isolated jobs database in read-only mode to identify the CPU worker and compare the staged original SHA-256 to each fixture. It also opens the visible diagnostic views and compares the base PNG dimensions with the encoded raster dimensions before EXIF orientation.

Use Node 22.13 or newer and the [official Tauri WebDriver](https://tauri.app/develop/tests/webdriver/manual-setup/). On Linux use matching WebKitGTK WebDriver and Xvfb. On Windows use [Microsoft Edge Driver matching the installed WebView2 Runtime](https://learn.microsoft.com/microsoft-edge/webview2/how-to/webdriver). Set `TAURI_DRIVER` and `TAURI_NATIVE_DRIVER` to absolute paths if they are outside PATH. Stage all tools, the package and fixtures before enforcing the network boundary.

Use one isolated evidence directory for online staging and the later success run. Use a different empty evidence directory for the missing-detector run. The script seeds storage and the completed setup marker in this isolated profile, launches Tauri through WebDriver and verifies the actual Library workspace is available. The ordinary startup witness still leaves the setup marker unset.

The fixture JSON lives beside the source images. Each image entry has a relative `path`, lowercase `sha256`, expected `interpretation`, reference `expectedScore` and `scoreTolerance` in points, a `regionalExpected` Boolean, and a `diagnosticSize` array. Use a non-square JPEG with EXIF orientation 6 and a longest stored dimension above 4096 px. Use a distinct PNG for the upscaled asset. Supply approved reference scores and interpretations for those exact encoded files and include at least one `inconclusive` reference. Per-fixture tolerances check installed parity independently of the detector qualification cohort. Set `regionalExpected` from the applicable qualification evidence and installed feature contract. This field checks the outcome and does not enable regional analysis. For a diagnostic size, scale the longest stored edge down to at most 1024 px and round the other edge to its nearest pixel. The JSON also holds the qualified `detectorVersion` and a `models` array. Each model entry holds its Hub `repo`, a `path` relative to the evidence directory's `profile` and the approved `sha256`. The script verifies all listed bytes before the offline launch.

While still online, run the script with `--stage-detector` and the same application, evidence directory and fixture JSON as the success run. This calls the normal `POST /api/v1/models/image_ai_detector_pair/download` route, waits for both model download jobs, and verifies file hashes and their installation receipts. It runs no analysis jobs. On Linux run that staging command under `xvfb-run -a` outside the isolated network namespace.

The two snapshot paths under `profile/cache/huggingface/hub` are:

- `models--Thermostatic--community-forensics-frontier-detector-2026-08/snapshots/16db135220b318d811b207db576d90368980b595/community_forensics_frontier_fp16.onnx`
- `models--TensorFold--detectra-v1/snapshots/2bbc31161daa46932e05ee6f96e7016ee817bbde/model.onnx`

The normal install also writes `.sceneworks-download-complete.json` for each repository under the desktop data directory's `models` tree. Keep these receipts with the isolated profile. Retain `model-stage.json` alongside the offline receipt.

## Strict loopback-only acceptance

On Linux start a task-owned network namespace with only loopback and run the installed application, both drivers, and the witness in that namespace. From the repository:

```sh
tauri_driver="${TAURI_DRIVER:-$(command -v tauri-driver)}"
native_driver="${TAURI_NATIVE_DRIVER:-$(command -v WebKitWebDriver)}"
sudo unshare --net bash -c '
  ip link set lo up
  exec runuser -u "$1" -- xvfb-run -a env TAURI_DRIVER="$2" TAURI_NATIVE_DRIVER="$3" \
    "$4" apps/desktop/scripts/check-installed-image-analysis.mjs "$5" "$6" "$7" "$8"
' _ "$(id -un)" "$tauri_driver" "$native_driver" "$(command -v node)" \
  "$installed_app" "$evidence_dir" "$fixture_json" --qualified
```

On a dedicated Windows guest, disable or disconnect its network interfaces before invoking the test and use its local console. The command fails if it sees any active non-loopback interface.

```powershell
node apps/desktop/scripts/check-installed-image-analysis.mjs $app $evidence $fixture --qualified
```

Repeat separately with `--missing-detector` and a fresh profile without the snapshots. It requires visible repair guidance, no score or submitted analysis job, the matching HTTP 409 `model_artifact_incomplete` response, and an enabled AI Image Analysis download action under Utility Models.

## Hosted Windows program egress proof

The supported hosted variant applies temporary outbound block rules to the installed executables, exact WebView2 runtime, WebDriver processes and Node. It audits the active rules before and after the test and verifies that the live API and WebView2 runtime paths match the covered programs. GitHub Actions connectivity and Windows system services, including delegated DNS, stay available. Report this receipt as program egress blocked on a connected guest.

```powershell
./apps/desktop/scripts/check-installed-image-analysis-windows.ps1 `
  -App $app -Evidence $evidence -Fixture $fixture -TauriDriver $tauriDriver `
  -EdgeDriver $edgeDriver -WebView2 $webView2 -Mode '--qualified'
```

Retain `image-analysis.json` and, on hosted Windows, `firewall.json`. The Windows wrapper publishes the final result only after it verifies the same run ID, audits active rules after the WebView test, and removes its rules. The pending result alone is incomplete. The result records whether the WebView responded within 2.5 seconds while the worker was running. A fast job can finish before that observation, in which case use the separately recorded browser responsiveness proof. For a failed test inspect `webview-failure.png` and the isolated desktop and API logs. This test does not run on macOS because Apple's stock WebView has no external Tauri WebDriver. Native macOS acceptance uses the installed app on an isolated machine.
