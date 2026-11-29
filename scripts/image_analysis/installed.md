# Windows and Linux installed acceptance

Manually dispatch Native CV provider validation with `backend=installed` at the acceptance workflow commit. Supply that commit as `source_sha` and its Cargo.lock inference revision as `inference_sha`. Keep `build_only=true` for preflight without analysis. Linux verifies inputs and package metadata. Windows also installs the verified NSIS and probes native UI Automation, without downloading a detector or running analysis. Set it to false for installed scoring after independent E4 qualification and a working platform transport.

Supply `installed_inputs` as one JSON object. Use real values for every quoted placeholder.

```json
{
  "linux": "<Ubuntu desktop package artifact ID>",
  "windows": "<Windows NSIS artifact ID>",
  "e4": "<robust-confirmation artifact ID>",
  "e4Sha": "<full qualification producer commit>",
  "e4Digest": "sha256:<qualification archive digest>",
  "fixture": "<installed-image-analysis-fixtures artifact ID>",
  "fixtureSha": "<full fixture producer commit>",
  "fixtureDigest": "sha256:<fixture archive digest>"
}
```

To start as soon as one package is ready, set `platform` in `installed_inputs` to `"windows"` or `"linux"` and supply that platform's artifact ID. The other package ID is optional for this run. Omitting `platform` schedules both hosts and requires both package IDs. Separate runs require the same qualification and fixture evidence for combined acceptance.

By default the requested package producers must match `source_sha`. To reuse packages from an earlier commit, include their common full commit as `packageSha` in `installed_inputs`. The job compares it with the dispatch commit in the same repository. It accepts changes only to the CV validation workflow and the individually listed installed-witness files in `installed-inputs.mjs`. The source receipt records both commits and the changed paths.

Each artifact must come from a manual SceneWorks run. Use the independent qualification run's exact artifact, including its frozen model decision, corpus and category counts. The dispatch checks those counts against the launch targets and uses the corpus manifest committed at the tested revision.

Prepare the fixture artifact in a same-repository manual workflow after qualification. Its root must contain `fixture.json` and the files named in it. Follow the [installed WebView fixture contract](../../apps/desktop/docs/installed-image-analysis-acceptance.md) for score references, tolerances, encoded files and model metadata. Add this object to the fixture JSON so a fixture prepared for a different scorer fails before installation.

```json
"qualification": {
  "artifactId": "<the same E4 artifact ID>",
  "frozenSha256": "<SHA-256 of the archived frozen-mixture.json bytes>"
}
```

Linux installs the Ubuntu 22.04 deb and exercises the app in a network namespace with only loopback. Windows installs the x64 NSIS and uses native UI Automation with the hosted program firewall witness. The Windows online stage uses the normal Model Manager API, records the real WebView2 runtime executable selected by the installed app, and seeds JPEG and PNG catalog inputs. Subsequent isolated launches cover preview variants, catalog and native file picker sources, and the visible missing-model error and retry. The Windows receipt pairs accessible diagnostic selection and geometry with the exact loopback PNG bytes; it cannot inspect the renderer Blob itself. Linux retains the WebDriver Blob proof. A product pass requires successful jobs on both platforms and the staged, qualified and missing-detector receipts in each platform's evidence.

### Windows native WebView preflight

Use `platform="windows"` and `build_only=true` to test the current archived installer without a model run. The probe starts the ordinary installed Windows app, uses the registered Evergreen WebView2 runtime and an isolated browser data directory, and verifies the desktop and UI Automation client share an interactive session. It uses the visible WebView to create an isolated workspace and open the Models screen, then verifies the workspace via loopback. Retain `webview-session.json` and `native-probe.json`. They capture the observed browser executable/version, exact Windows session, UI Automation actions, and CPU API readiness when present.

The archived app resets `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS` before WebView2 initialization. This removes the EdgeDriver debugging argument required for a WebDriver session, even with matching driver and runtime versions. The native probe needs neither EdgeDriver nor a debugging port. It also runs before any Windows model staging in a scoring job. The installed workflow resolves the native UI test only after this probe passes. Its evidence covers the UI transport, independently of installed scoring.
