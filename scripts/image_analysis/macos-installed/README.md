# Dedicated macOS installed acceptance

Use the existing `macos-package` manual run to build the ad-hoc app. The package run stops after assembling and verifying the bundle. Dispatch the separate `macos-installed` backend only for approved independent E4 qualification. Set `mac_go=false` and give the dispatch ref commit and its locked inference commit as `source_sha` and `inference_sha`. If the package was built before the acceptance workflow changes, give its producer commit as `installed_inputs.packageSha`. The dispatch commit must descend from the package commit and may differ only in the allowlisted acceptance workflow and witness files.

The `installed_inputs` JSON requires `macos` with the package **artifact ID**, and the same `e4`, `e4Sha`, `e4Digest`, `fixture`, `fixtureSha`, and `fixtureDigest` fields as the Windows/Linux lane. Use the `sha256:` prefix on archive digests. The job checks producer identity, Actions digests, the E4 point targets, the frozen model files, the app signature, and the actual Metal and ONNX Runtime resources. With `build_only=true` it ends after cache staging and a native startup and network rehearsal.

For approved scoring, set `build_only=false` and use the primary macOS console runner. The existing `signing` label places the job there. GitHub grants the job read-only permissions and injects no release secrets. The job needs a logged-in graphical session and an already authorized Accessibility context. Hardened library validation requires the worker and its ONNX Runtime library to carry the same Developer ID team. The ad-hoc package supports the startup rehearsal.

Use the absolute runner-owned `cv-macos-installed-<run>-<attempt>` directory as `RUN_ROOT`. Verify the Actions artifact archive against the digest from its authenticated API metadata, then read `APP_ZIP_SHA256` from its `SHA256SUMS`. After the job authenticates the package and writes `ready-to-seal`, run the following command from the trusted console and reviewed checkout using the existing SceneWorks Developer ID key:

```sh
python3.12 -I -B scripts/image_analysis/macos-installed/seal.py sign "$RUN_ROOT" --archive-sha256 "$APP_ZIP_SHA256"
```

The job verifies the resulting side-by-side copy against the authenticated ad-hoc app and retains the signing verification receipt. The signed copy carries the same executable code, resources and hardened entitlements. The launcher checks that copy's tree digest and Developer ID requirement before using it for the two isolated launches.

If the Actions service lacks direct Accessibility trust, set `installed_inputs.macosAxBroker` to `true` before dispatch. From the trusted console and reviewed checkout, start this command against the exact run and attempt shown by Actions:

```sh
python3.12 -B scripts/image_analysis/macos-installed/ax_broker.py "$RUN_ROOT"
```

The runner waits for the local broker for up to four minutes. The broker requires the existing console trust, independently compiles its read-only helper, authenticates the Unix peer and observes only the WebView subtree of the exact claimed PID and verified copy from that run. Finish normal CUA navigation in the task bundle. The broker exits and removes its socket when the launcher finishes, or at its bounded deadline.

The first isolated launch creates the test workspace and imports the two exact fixtures. The launcher stops that process group and starts the same app and task profile again so the WebView reads the populated catalog on startup. The run prints the path to `installed-evidence/native/operator.json` for this second launch. Select its copied app path in the native UI driver and match the loopback origin against its WebView URL. At each checkpoint, leave the named surface visible and create the `capture-<checkpoint>` file beside `operator.json`. Wait for the runner to write `ready-<checkpoint>.json` before taking the next action.

1. Open the paired image in the Advanced Library fullscreen preview and choose Original. Request `1-source`, then click **Analyze for AI**.
2. Switch to Simple, open the paired Library image, and choose Upscaled. Request `2-source`, then click **Analyze for AI**.
3. Switch back to Advanced and reopen the Original preview. Request `3-preview`, use **Edit**, and wait for the catalog image and its **Source** button in Image Editor. Request `3-source`, then click **Analyze for AI**.
4. Open Image Editor's **Open image** File tab. Request `4-file`. Open the native file-upload control and use Command–Shift–G. Set the path field to `nativeUpload` from the run file, confirm the selected JPEG, and record the native Open panel showing that selection in the CUA evidence. Click Open. Wait for the exact JPEG name and the large-image WebKit working-size notice. Request `4-source`, then click **Analyze for AI**.
5. After the fourth result, return to the Advanced Library fullscreen preview and select Original. Request `5-source`. When ready, press **Analyze for AI** once and leave the repair dialog open. The witness temporarily withholds a verified checkpoint only from the task cache, records install or repair guidance, checks that the one matching API request returned HTTP 409 and that the queue gained no job, then restores and verifies the checkpoint. The installed code maps this repair detail to `model_artifact_incomplete`. The API request log records the HTTP status and omits the response code field.

Submit within 45 seconds of each source checkpoint. The witness saves the actual packaged process's AX tree, native variant state and editor source markers before the new job appears. Keep the analysis result visible and select each available diagnostic tab. Close the result after the runner prints `Observed native flow` and writes the corresponding `flow-<n>.json`. The witness checks that all four jobs match their recorded checkpoints, expected source hashes, registered CPU worker, score tolerance, meaning and diagnostic output. The identical source must produce identical results through all three entry points. The two fixtures cover Strong evidence and Inconclusive. A numeric score mismatch produces a separate failed report after collecting the remaining observations.

The app and inherited API/utility workers have external INET denied by Seatbelt. The harness checks successful loopback and rejection of a non-loopback address before launch work. The result includes the CPU worker ID even if the packaged app registers its usual idle MLX worker. Delegated WebKit and native file-panel XPC processes fall outside that inheritance guarantee. The evidence therefore covers application and native scorer egress and the loopback WebView origin. Full renderer network isolation requires an isolated, disconnected GUI host.

The retained artifact includes the producer and package receipts, accessibility evidence, native app logs, before-run network probe, checkpoint digests, process-group shutdown receipt, and the final result. An uploaded artifact without `image-analysis.json` is incomplete.


## Local API score diagnostic

Set `installed_inputs.macosScoreProbe` to `true` with `build_only=false` to measure the qualified fixtures through the exact Developer ID–sealed app's loopback API. The same package, qualification, fixture, model and offline checks apply. Complete the console seal as usual. Skip the Accessibility broker and UI actions for this mode.

The diagnostic submits the two seeded catalog assets with the normal image-analysis route and verifies each recorded source SHA-256 and CPU worker assignment. Use `macos-score-probe.json` for actual scores, expected values, signed and absolute deltas, bands and diagnostic comparisons. The per-source `score-probe-*.json` receipts and PNGs are retained as well. `allFixtureParity` reports whether both results meet the frozen fixture references. The job's success means the measurements completed. Full installed UI acceptance still requires the four-flow witness and its `image-analysis.json`.
