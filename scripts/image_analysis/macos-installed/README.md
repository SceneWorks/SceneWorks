# Dedicated macOS installed acceptance

Use the existing `macos-package` manual run to build the ad-hoc app. The package run stops after assembling and verifying the bundle. Dispatch the separate `macos-installed` backend only for approved independent E4 qualification. Set `mac_go=false` and give the dispatch ref commit and its locked inference commit as `source_sha` and `inference_sha`. If the package was built before the acceptance workflow changes, give its producer commit as `installed_inputs.packageSha`. The dispatch commit must descend from the package commit and may differ only in the allowlisted acceptance workflow and witness files.

The `installed_inputs` JSON requires `macos` with the package **artifact ID**, and the same `e4`, `e4Sha`, `e4Digest`, `fixture`, `fixtureSha`, and `fixtureDigest` fields as the Windows/Linux lane. Use the `sha256:` prefix on archive digests. The job checks producer identity, Actions digests, the E4 point targets, the frozen model files, the app signature, and the actual Metal and ONNX Runtime resources. With `build_only=true` it ends after cache staging and a native startup and network rehearsal.

The provider workflow and its oracle use the fixed `cv-validation` label for branch-controlled native Mac jobs. It is assigned to the secondary Mac, org runner `nax-macos-2` (registration 5281). Keep the label exclusive to hosts without production signing or notarization material. Build-only uses the ad-hoc package for the startup rehearsal. Approved scoring uses `build_only=false` and a logged-in validation console. Hardened loading requires the worker and ONNX Runtime to carry the same Developer ID team.

### Prepare the sealed package separately

Independently approve the exact package source and obtain the unsigned archive from the successful `macos-package` run at that commit. Verify the outer Actions artifact archive against its authenticated API digest. Verify the inner app ZIP against the artifact's `SHA256SUMS` and retain that digest as `APP_ZIP_SHA256`. Transfer only the approved unsigned ZIP to the signing host. Treat the validation runner's job directory as separate from the signing host.

From the signing host's trusted repository, use the immutable, reviewed signer from commit `569ad9b6a7ddec94e2b9dd0196be5c962eabad02`. Its SHA-256 is pinned below. `TRUSTED_REPO` is a trusted local clone containing that Git object. `APP_ZIP` points to the independently approved archive on the signing host. These commands read the pinned blob and prepare a private input snapshot without checking out or executing the dispatch ref.

```sh
set -eu
seal_work="$(mktemp -d -t sceneworks-validation-seal)"
mkdir "$seal_work/macos-package"
cp "$APP_ZIP" "$seal_work/macos-package/SceneWorks-macos-arm64.zip"
git -C "$TRUSTED_REPO" show \
  569ad9b6a7ddec94e2b9dd0196be5c962eabad02:scripts/image_analysis/macos-installed/seal.py > "$seal_work/signer.py"
printf '%s  %s\n' e3e4577715c0d2a04909c65d83af59c5b10295fedae07cc6ab0e5e0d10ccbc53 \
  "$seal_work/signer.py" | shasum -a 256 -c -
printf '%s  %s\n' "$APP_ZIP_SHA256" "$seal_work/macos-package/SceneWorks-macos-arm64.zip" | shasum -a 256 -c -
python3.12 -I -B - "$seal_work/signer.py" "$seal_work" "$APP_ZIP_SHA256" <<'PYTHON'
from pathlib import Path
from runpy import run_path
import sys

signer = run_path(sys.argv[1])
root = Path(sys.argv[2])
archive = root / "macos-package" / signer["ZIP"]
if signer["file_sha"](archive) != sys.argv[3]:
    raise SystemExit("Approved app ZIP checksum mismatch")
signer["extract_archive"](archive, root / "macos-app")
signer["sign"](root, sys.argv[3])
PYTHON
```

Transfer only the generated `macos-team-app` directory containing `SceneWorks.app` and `seal.json` to the validation console. Wait for the job's `ready-to-seal` marker in its absolute run-specific `RUN_ROOT`. On that console, set `SEALED_COPY` to the transferred directory and stage it atomically.

```sh
set -eu
test -f "$RUN_ROOT/ready-to-seal"
test ! -e "$RUN_ROOT/macos-team-app"
handoff="$(mktemp -d "$RUN_ROOT/.sealed-app.XXXXXX")"
/usr/bin/ditto "$SEALED_COPY" "$handoff/macos-team-app"
mv "$handoff/macos-team-app" "$RUN_ROOT/macos-team-app"
rmdir "$handoff"
```

The job's verifier checks the external copy against the authenticated ad-hoc package, including its Developer ID team, executable payloads, resources and hardened entitlements. The launcher verifies the sealed tree digest again. The prior signed proof ran on the M5 Max before this routing change. [Signed installed acceptance run](https://github.com/SceneWorks/SceneWorks/actions/runs/46323046159).

For full UI acceptance, work from the validation host’s console. If the Actions service lacks direct Accessibility trust, set `installed_inputs.macosAxBroker` to `true` before dispatch. From the trusted console and reviewed checkout, start this command against the exact run and attempt shown by Actions:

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

Set `installed_inputs.macosScoreProbe` to `true` with `build_only=false` to measure the qualified fixtures through the exact Developer ID–sealed app's loopback API. The same package, qualification, fixture, model and offline checks apply. Transfer the independently sealed copy as above. Skip the Accessibility broker and UI actions for this mode.

The diagnostic submits the two seeded catalog assets with the normal image-analysis route and verifies each recorded source SHA-256 and CPU worker assignment. Use `macos-score-probe.json` for actual scores, expected values, signed and absolute deltas, bands and diagnostic comparisons. The per-source `score-probe-*.json` receipts and PNGs are retained as well. `allFixtureParity` reports whether both results meet the frozen fixture references. The job's success means the measurements completed. Full installed UI acceptance still requires the four-flow witness and its `image-analysis.json`.
