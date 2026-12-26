# SceneWorks Agent Notes

## Host scratch and build folders

<!-- dev-host -->
- Each self-hosted host keeps disposable state under one root, `DEV_HOST_ROOT`:
  `/Volumes/DevHost/dev-host` on each Mac (its own internal volume with a quota)
  and `D:\dev-host` on the Windows CUDA host. Models stay on Tower at
  `/Volumes/Models/huggingface/hub`.
- Layout: this host's own state sits under `hosts/<host>/`: `build/` (sticky Cargo
  build slots), `t/` (scratch and `TMPDIR`), `cache/` (Xcode DerivedData, cargo and
  Playwright caches) and `locks/`. Shared at the root: `weights/` and `campaigns/`.
  The daily `dev-host cleanup` deletes idle entries older than 7 days and trims
  `build/` and `t/` to the budgets in `dev-host.conf`.
- On a Mac, agent sessions get their build folder automatically. Claude Code runs the
  `.claude/settings.json` SessionStart hook; Codex runs the `~/.zshenv` block below.
  Both call `scripts/dev-host/session-env.sh`, which runs `dev-host check` and then
  exports `CARGO_TARGET_DIR` (this worktree's build slot) and `TMPDIR` from
  `dev-host env`. Don't build into `<worktree>/target/`. Anywhere else, run
  `eval "$(dev-host env --project sceneworks --worktree "$PWD")"` before cargo.
  Code that reads build output never assumes `<repo>/target`: scripts use
  `scripts/lib/cargo-target-dir.mjs` (`cargoTargetDir()`, `cargoBinary()`, or the CLI
  from shell and workflow steps, `--github-env SCENEWORKS_TARGET_DIR`). A script that
  launches cargo takes `cargoBuildEnv(worktree, { project })` (the dev-host slot, or
  cargo's default where no `DEV_HOST_ROOT` exists), never a private target folder. The
  one exception is a campaign whose receipts re-hash the built binary when it resumes
  (the H3 fine-tune scripts): it builds into its own output folder, marked `allow-path`.
- CI: each self-hosted macOS or Windows job that builds Rust has a "Use the dev-host
  build slot" step after its toolchain step (`dev-host env --format github >> "$GITHUB_ENV"`;
  on Windows a PowerShell step uses `DEV_HOST_BIN`, else `C:\dev-host-tools\dev-host.exe`, else
  PATH). Release builds never use a slot: `release.yml` (signing Mac) and `release-sidecars.yml`
  (Windows) build in a fresh `$RUNNER_TEMP/release-target`, so no pull-request job's cached output
  reaches a release.
- The Codex block in `~/.zshenv` (host setup, once per Mac):

  ```sh
  if [[ -n ${CODEX_THREAD_ID:-} && ( -z ${CARGO_TARGET_DIR:-} ||
        ( $CARGO_TARGET_DIR == $DEV_HOST_ROOT/* && $TMPDIR != $DEV_HOST_ROOT/* ) ) ]]; then
    _dh_top=$(git rev-parse --show-toplevel 2>/dev/null)
    [[ -x $_dh_top/scripts/dev-host/session-env.sh ]] &&
      eval "$(CARGO_TARGET_DIR= "$_dh_top"/scripts/dev-host/session-env.sh sh "$CODEX_THREAD_ID")"
    unset _dh_top
  fi
  ```

- Put scratch work in a task-owned directory under
  `$DEV_HOST_ROOT/hosts/<host>/t/`, never in a `t/` at the root: cleanup does not
  empty that one. Cleanup deletes entries idle for 7 days, so move results worth
  keeping to `campaigns/<project>/<id>/evidence`. Don't create other
  drive-root temp, cache or campaign folders. A script line that must keep a
  machine path outside the root carries a `dev-host: allow-path <reason>` comment.
- Never search from `/` or `$HOME` (`find /`, `find ~`): the walk reaches iCloud
  Drive and downloads gigabytes. Name the folders to search.
<!-- /dev-host -->

- On Windows, model downloads use `E:\huggingface`. Temporary generated model/proof output
  belongs in task-owned work storage and is removed once its published output is
  verified. Never sweep the shared Hugging Face cache as task cleanup.
- At completion, clean up owned disposable output after evidence publication;
  preserve active work and explain any intentionally retained paths. Use the
  existing dev-host cleanup tooling for legacy migration and abandoned work.

## Releases

- Follow [RELEASING.md](RELEASING.md) for the official release, hotfix,
  inference-pin, publication, and failed-candidate recovery workflow.
- Every published release, including a hotfix, patch or version-only release,
  finishes by merging `release/next` back into `main` through a protected PR
  and merge commit. Verify released ancestry and version metadata on remote
  main before closeout. This is part of release delivery, with no extra approval;
  preserve published tags and versioned branches unchanged.

## Feature epics

- An instruction to run an epic authorizes autonomous end-to-end delivery,
  including necessary tracker/plan updates, dependency and CI repairs, review
  fixes, PRs, merges and closeout. Do not ask how to implement a story or request
  routine approvals. Resolve decisions from the greater architecture and established
  patterns; repair demonstrably wrong patterns and affected contracts. Escalate
  only an actual system wall such as missing access, credentials, required external
  resources or an enforced tool permission. Keep independent work moving.
- **Two-anchor memory rule.** Memory evidence is two measured anchors per model
  quant (model, quant tier, backend; a variant or decoder that loads different
  weights is its own model quant): the **fully resident** fit (no memory
  optimization engaged; for an engine that stages every request, its staged
  fit) and the **fully optimized** fit (every equivalent optimization the
  engine implements, engaged at once). Derive every composition between them,
  every request geometry and every job mode from those two anchors with the
  established estimator. Never derive from one anchor alone and never execute
  the Cartesian grid. Where an engine implements no optimization, one capture
  is both anchors. One optional supplement: a still-image model quant may carry
  a `resident_large` measurement, the same fully resident composition rendered
  at a strictly larger size, because two anchors measured at one size say
  nothing about how memory grows with the canvas. It only prices larger resident
  requests (the resident anchor plus the measured per-pixel growth, extended past
  the larger size only where the provider publishes a saturated attention score
  cap); it is never a resident, optimized or minimum anchor, never required, and
  a model quant without one prices exactly as before. Record exact
  settings/device and measured provenance; label estimates and uncertainty
  explicitly. This sampling exception does not reduce implementation scope,
  meaningful correctness tests, or required CI.
- Follow [FEATURE_DEVELOPMENT.md](FEATURE_DEVELOPMENT.md) for epic integration
  branches, story PR targets, mirrored inference work, final merge ordering, and
  the CI protections required before using this workflow.
- Its *Current repository state* table is the branch-protection reference.
  Neither repository has a merge queue; both `main` branches use
  `strict: false`. All feature rulesets, including deletion guards, are removed
  in both repositories. Fast-forward updates and no force-push remain workflow
  practices. Main protections are unchanged.
  The skills (`shortcut-plan`, `sceneworks-epic`, `shortcut-story`) are the
  executable procedure; the document is the contract.
  Track every story separately, but batch small related stories into one canonical
  story branch, one independently reviewed PR, and one CI cycle. Parallel agents
  implement locally in isolation; one coordinator owns all publication. Complete
  review, batched fixes, and focused local validation before the first push.
  Terminal fixes, relevant main sync, and the final pin fast-forward directly
  from an owned feature checkout: no terminal helper PR. Keep required final-head
  CI and full epic acceptance. Feature batches still wait for inference `CI gate`
  and applicable SceneWorks workflow lanes, even without required contexts;
  missing or pending checks do not pass. Review the whole delta once per repository and
  follow up only on changed areas. Never force-push shared feature branches.
- The pin-keyed verification gates were **deliberately dismantled** on
  2026-08-15/16 (sc-19758, sc-19751, `e14171984`). A script that exists but is
  disabled or unwired is the designed state — never a blocker, never something
  to wire up or re-enable. Measurement work (capability dumps, calibration,
  memory matrix, canaries) runs once at epic end or on explicit request, never
  per code change. See the *Gate teardown* note in FEATURE_DEVELOPMENT.md's
  *Current state* section.

## Pull Requests

- For this repository, create pull requests with authenticated `gh pr create` directly.
- Do not try the GitHub connector PR creation first; it repeatedly fails with `Resource not accessible by integration` and then requires falling back to `gh` anyway.

## Code Review Rules

- Trace changed behavior from its normal entry points through affected callers
  and contracts. Check existing inputs, saved data, and failure and retry paths.
  If an important regression lacks coverage, name the specific case a test
  should exercise.
- Check for an existing shared implementation before accepting a new code path.
  Flag copied logic, parallel implementations, and fixes applied to only one
  caller when the shared implementation can handle the same behavior. Cite the
  existing path and explain what could diverge if both paths remain.
- For model changes, check that the model uses the shared paths for request
  validation, routing, weight downloads and loading, job lifecycle, and error
  handling wherever those paths apply. Put model-specific behavior behind the
  existing interfaces. If a shared path lacks required behavior, prefer extending
  it. A separate path needs a concrete model or backend constraint and should
  keep the common parts in shared code.
- Check that changes respect module boundaries and keep a single owner for
  shared state. Flag obsolete branches or fallbacks left by the change when
  they can send callers through stale behavior or obscure the active path.
- Check affected trust boundaries. Flag missing authorization, unchecked paths
  or URLs used for file or network access, secrets written to logs, and invalid
  inputs that bypass shared validation.
- Check the cost of changed hot paths and resource use. Flag repeated weight
  reads, hashes, or downloads, blocking I/O in async code, unnecessary copies
  of large buffers, and unbounded concurrency when they have a concrete impact.
- Tie each finding to a changed line. Explain the concrete failure or maintenance
  risk and suggest the smallest practical fix. Match severity to impact and
  state what would verify any material uncertainty.

## SceneWorks runner discovery

For SceneWorks, inference, and ChatWorks, discover the live Actions pool rather than using a remembered runner count. Query both registration scopes with pagination:

```sh
gh api --paginate orgs/SceneWorks/actions/runners
gh api --paginate repos/SceneWorks/REPOSITORY/actions/runners
gh api --paginate orgs/SceneWorks/actions/runner-groups
```

For each relevant organization group, check its runners and repository access (`orgs/SceneWorks/actions/runner-groups/GROUP_ID/runners` and, for selected visibility, `.../repositories`). Combine organization runners accessible to the target repository with repository runners, keep each runner's registration scope with its ID, then match every workflow `runs-on` label and any group/workflow restrictions. Either inventory alone can undercount the usable pool. Surface failed inventory/access queries instead of treating them as zero runners.

Report registered/online, label-compatible, and currently idle counts separately. `busy` is transient; submit ready work and let Actions queue it. A `cuda` label does not imply `real-weights`, a runner name is not automatically a label, and multiple listeners do not imply multiple physical GPUs. Preserve existing device restrictions and required workflow concurrency.

The CUDA pool was consolidated into the organization `self-hosted-gpu` group on
2026-10-24: `cuda-windows`, `cuda-windows-2`, `cuda-windows-3`, and
`cuda-windows-4`, accessible to SceneWorks, inference, and ChatWorks. Only the
first two carry `real-weights`. Treat this as a dated baseline and verify live
inventory before reporting capacity.

Read [Host and Runner Guidance](docs/host-and-runner-guidance.md) for the complete
dated inventory, physical host relationships, cache/shell details, and hosted
versus self-hosted execution lanes. Refresh changing facts before use.
