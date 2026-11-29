# Dedicated macOS installed acceptance

Use the existing `macos-package` manual run to build the ad-hoc app. The package run stops after assembling and verifying the bundle. Dispatch the separate `macos-installed` backend only for approved independent E4 qualification. Set `mac_go=false` and give the dispatch ref commit and its locked inference commit as `source_sha` and `inference_sha`. If the package was built before the acceptance workflow changes, give its producer commit as `installed_inputs.packageSha`. The dispatch commit must descend from the package commit and may differ only in the allowlisted acceptance workflow and witness files.

The `installed_inputs` JSON requires `macos` with the package **artifact ID**, and the same `e4`, `e4Sha`, `e4Digest`, `fixture`, `fixtureSha`, and `fixtureDigest` fields as the Windows/Linux lane. Use the `sha256:` prefix on archive digests. The job checks producer identity, Actions digests, the E4 point targets, the frozen model files, the app signature, and the actual Metal and ONNX Runtime resources. With `build_only=true` it ends after cache staging and a native startup and network rehearsal.

For approved scoring, set `build_only=false` and use the primary macOS console runner. The existing `signing` label places the job there. The job uses read-only permissions and no release credentials. It needs a logged-in graphical session and an already authorized Accessibility context. It fails if those are unavailable.

The run prints the path to `installed-evidence/native/operator.json` once it creates the test workspace and imports both exact fixtures. Select the exact copied app path from that file in the native UI driver. Match the loopback origin against the document's WebView URL. The witness awaits these four user actions, in order.

1. Open the paired image in the Advanced Library fullscreen preview and choose Original.
2. Switch to Simple, open the paired Library image, and choose Upscaled.
3. Switch back to Advanced, reopen Original, and use Edit to load it in Image Editor.
4. Open Image Editor's File chooser. Use the native file-upload control and Command–Shift–G. Set the path field to `nativeUpload` from the run file, confirm the selected JPEG, and click Open. Wait for the JPEG name and the large-image WebKit working-size notice.

In each flow, click **Analyze for AI** from that selected surface. Leave the result visible and select each available tab. Keep each diagnostic image visible long enough for the witness to record it. Close the result only after the runner prints `Verified native flow` and writes the corresponding `flow-<n>.json`. One run should contain four analysis jobs. The witness independently checks the source byte hash, registered CPU worker, exact score within the fixture's tolerance, meaning, diagnostic availability, PNG digests and dimensions, and visible WKWebView labels. The identical source must produce identical results through all three entry points. The two fixtures cover Strong evidence and Inconclusive.

The app and inherited API/utility workers have external INET denied by Seatbelt. The harness checks successful loopback and rejection of a non-loopback address before launch work. The result includes the CPU worker ID even if the packaged app registers its usual idle MLX worker. Delegated WebKit and native file-panel XPC processes fall outside that inheritance guarantee. The evidence therefore covers application and native scorer egress and the loopback WebView origin. Full renderer network isolation requires an isolated, disconnected GUI host.

The retained artifact includes the producer and package receipts, accessibility evidence, native app logs, before-run network probe, and the final result. An uploaded artifact without `image-analysis.json` is incomplete.
