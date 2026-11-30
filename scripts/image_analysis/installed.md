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

Each artifact must come from a manual SceneWorks run. Use the independent qualification run's exact artifact, including its frozen model decision, corpus and category counts. The dispatch checks those counts against the launch targets and uses the corpus manifest committed at the tested revision. It verifies the qualification receipt against the inference pin from that run's exact source commit and verifies the installed app against the current dispatch pin.

Prepare the fixture artifact in a same-repository manual workflow after qualification. Its root must contain `fixture.json` and the files named in it. Follow the [installed WebView fixture contract](../../apps/desktop/docs/installed-image-analysis-acceptance.md) for score references, tolerances, encoded files and model metadata. Add this object to the fixture JSON so a fixture prepared for a different scorer fails before installation.

```json
"qualification": {
  "artifactId": "<the same E4 artifact ID>",
  "frozenSha256": "<SHA-256 of the archived frozen-mixture.json bytes>"
}
```

Linux installs the Ubuntu 22.04 deb and exercises the app in a network namespace with only loopback. Windows installs the x64 NSIS and uses native UI Automation with the hosted program firewall witness. The Windows online stage uses the normal Model Manager API, records the real WebView2 runtime executable selected by the installed app, and seeds JPEG and PNG catalog inputs. Subsequent isolated launches cover preview variants, catalog and native file picker sources, and the visible missing-model error and retry. The Windows receipt pairs accessible diagnostic selection and geometry with the exact loopback PNG bytes; it cannot inspect the renderer Blob itself. Linux retains the WebDriver Blob proof. A product pass requires successful jobs on both platforms and the staged, qualified and missing-detector receipts in each platform's evidence.

### Windows native WebView preflight

Use `platform="windows"` and `build_only=true` to test the current archived installer without a model run. The probe starts the ordinary installed Windows app, uses the registered Evergreen WebView2 runtime and an isolated browser data directory, and verifies the desktop and UI Automation client share an interactive session. It uses the visible WebView to create an isolated workspace, identifies the loaded Advanced or Simple navigation, and verifies the workspace via loopback. The scoring witness explicitly selects each interface and opens the real Utility Models tab for missing-weight recovery. Retain `webview-session.json` and `native-probe.json`. They capture the observed browser executable/version, exact Windows session, UI Automation actions, and CPU API readiness when present.

The archived app resets `WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS` before WebView2 initialization. This removes the EdgeDriver debugging argument required for a WebDriver session, even with matching driver and runtime versions. The native probe needs neither EdgeDriver nor a debugging port. It also runs before any Windows model staging in a scoring job. The installed workflow resolves the native UI test only after this probe passes. Its evidence covers the UI transport, independently of installed scoring.

### CPU precision diagnostic

Dispatch `cv-provider-validation.yml` with `backend=image-analysis-precision`, the exact dispatch commit as `source_sha`, its locked `inference_sha`, and `mac_go=false`. Supply these frozen fixture fields in `installed_inputs`.

```json
{"fixture":"15329509355","fixtureSha":"9151952e3611d2dd2bfc56b79f0a0b181ed95ceb","fixtureDigest":"sha256:f6a187224dfff028081e4ecad358544845ad191e849178fad17e630b71db6fc3"}
```

With `build_only=true`, both hosted jobs verify their CPU architecture, fixture tensors and pinned model files. Set `build_only=false` for the dedicated diagnostic. Each architecture measures the original graph at default optimization, the original graph with optional optimizations disabled, and a copy with weights and floating-point computation promoted to FP32. The two receipts record the ORT build, CPU kernel input/output types, per-model logits and error against the frozen x64 scores. Installed acceptance still requires the signed product workflow.

For the same-host kernel diagnostic, use the same inputs with `backend=image-analysis-arm-kernels`. The two targets are a hosted M1 and the non-signing Mac selected by `cv-validation`. The receipt records the validation host’s actual CPU brand and architecture. The earlier M5 Max evidence remains historical. Each runs the unchanged graphs through CPython and the product's pinned Rust ORT binding. Separate Rust processes load the archived app's C ABI library and the CPython 3.12 wheel's standalone C ABI library. Each runtime records the default score and the score with the per-session setting `mlas.disable_kleidiai=1`. The evidence includes both component margins, the original model and tensor digests, the loaded runtime identities and the host's SME capabilities.

For qualification with staged Art Institute JPEGs, put the verified `sw-f385-aic-<task>` directory in the validation Mac’s `DEV_HOST_ROOT/hosts/<LocalHostName>/t/` or the shared `DEV_HOST_ROOT/t/`. Pass its name as `analysis_artic_cache_task`. The ARTIC job uses `cv-validation` for both cached and online modes and verifies staged JPEGs against the frozen manifest.
