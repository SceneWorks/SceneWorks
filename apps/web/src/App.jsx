import { subscribeJobSubmitWarnings } from "./api/jobs.js";
import { jobsApi } from "./api/jobsResources.js";
import { retainPageJobs, pageNeedsJobDetails } from "./pageJobState.js";
import { useBatchController } from "./hooks/useBatchController.js";
import { isSettingsRefusal, SettingsRefusal } from "./components/SettingsRefusal.jsx";
import { hydrationDomainsForRoute } from "./appHydration.js";
import { useAppDomainValue } from "./context/useAppDomainValue.js";
import { navSections, viewTitles, ProjectSwitcher } from "./components/shell/ShellChrome.jsx";
import { PAGE_FOR_SIMPLE_SCREEN } from "./shellPages.js";
import { useThemeAccent } from "./hooks/useThemeAccent.js";
import { useWebView2RepaintPump } from "./hooks/useWebView2RepaintPump.js";
import { useShellHydration } from "./hooks/useShellHydration.js";
import { useFullAssetHydration } from "./hooks/useFullAssetHydration.js";
import { useCatalogAssetById } from "./hooks/useCatalogAssetById.js";
import { useJobCreators } from "./hooks/useJobCreators.js";
import { useJobActions } from "./hooks/useJobActions.js";
import { useSendToStudio } from "./hooks/useSendToStudio.js";
import { useAssetActions } from "./hooks/useAssetActions.js";
import { usePromptRunners } from "./hooks/usePromptRunners.js";

import { systemApi } from "./api/systemResources.js";

import { projectsApi } from "./api/projectsResources.js";

import { AppVersion, useAppUpdate } from "./components/AppVersion.jsx";
import React, { useCallback, useEffect, useInsertionEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { isAbortError } from "./api.js";
import { recordStartupMark } from "./startupTiming.js";
import { setServerValidatorVersion } from "./portableValidationState.js";

import { AccentPicker } from "./components/AccentPicker.jsx";
import { Icon } from "./components/Icons.jsx";
import { InteractionLoadError, lazyInteraction, lazyScreen } from "./components/LazyScreen.jsx";
import { AccessGate } from "./components/AccessGate.jsx";
import { useHelpHistory, useHelpNavigation } from "./help/useHelpNavigation.js";
import { readHelpAddress } from "./help/helpAddress.js";
import { HelpActionsContext, useHelpActions } from "./help/helpActions.js";
import { HELP_GATE_PAGES } from "./help/helpPages.js";
import { Logo } from "./components/Logo.jsx";
import { StatusDot } from "./components/StatusDot.jsx";
import { isLibraryAsset, terminalStatuses } from "./constants.js";
import { isEditorJob } from "./jobTypes.js";

import { sortNewest } from "./sorters.js";
import { useCharacters } from "./hooks/useCharacters.js";
import { usePresets } from "./hooks/usePresets.js";
import { useSavedVoices } from "./hooks/useSavedVoices.js";
import { usePromptBatches } from "./hooks/usePromptBatches.js";
import { useTraining } from "./hooks/useTraining.js";
import { useModelsAndLoras } from "./hooks/useModelsAndLoras.js";
import { usePersonTracks } from "./hooks/usePersonTracks.js";
import { useTimelines } from "./hooks/useTimelines.js";
import { useAccessGate } from "./hooks/useAccessGate.js";
import { useDropNavigationGuard } from "./hooks/useDropNavigationGuard.js";
import { useWorkflowDropRequests } from "./hooks/useWorkflowDropRequests.js";
import {
  persistWorkflowEmbedPreference,
  readEmbedWorkflowInImages,
  readWorkflowEmbedNoticeSeen,
  subscribeWorkflowEmbedFlags,
  writeEmbedWorkflowInImages,
  writeWorkflowEmbedNoticeSeen,
} from "./workflowEmbedPreferences.js";
import { useJobEvents } from "./hooks/useJobEvents.js";
import { AppStaticContext, AppLiveContext } from "./context/AppContext.js";

import { DEFAULT_CAPABILITIES, generationModelsForType } from "./modelEligibility.js";
import { isAccentId } from "./accents.js";
import { writeDefaultGenerationQuality } from "./generationQuality.js";
import { persistNavigationPreferences, putUiPreferences } from "./uiPreferences.js";
import { seedLastTiersFromServer } from "./lastTierStore.js";
import { seedH3ExpanderModelFromServer } from "./h3ExpanderModelStore.js";
import { seedSimpleStudiosFromServer } from "./simpleStudioStore.js";
import { seedStudioSettingsFromServer } from "./hooks/useStudioSettings.js";
import { UpgradeError } from "./requestUpgrade.js";
import {
  dropUpscaledVariants,
  findFoldedAssetById,
  foldUpscaledAssetVariants,
  restrictFoldedToScope,
} from "./assetVariants.js";
import { buildWorkersById } from "./workers.js";
import { createEditorScratchRegistry } from "./editorScratch.js";
import { ConfirmHost } from "./appConfirm.jsx";
import {
  adoptModelLibrary,
  createModelLibraryGate,
  fetchModelLibraryStatus,
  relocateModelLibrary,
  setModelLibraryHandler,
  validateModelLibrary,
} from "./modelLibrary.js";
import { isDesktop as isDesktopShell, tauriInvoke } from "./runtime.js";
import { SimpleModeSwitch } from "./simple/SimpleModeSwitch.jsx";
import { useViewportWidth } from "./simple/useContainerWidth.js";
import {
  ADVANCED_MODE,
  SIMPLE_MODE,
  readStoredSimpleDefault,
  resolveUiMode,
  uiModeLockedToSimple,
  writeStoredSimpleDefault,
} from "./simple/uiMode.js";
import { mergeFreshJobs, buildLocalJobStack, canWorkerTakeWork, isActiveWorker, isAudioGenerationJob, isImageGenerationJob, isInterleaveJob, isPlaceholderOnlyGpuWorker, isSelectableGpuWorker, isVideoGenerationJob, localJobStackLimit } from "./appHelpers.js";
import { hasVisibleLocalFailureForView, selectEditorMediaAssets } from "./appStateHelpers.js";

// Simple UI (design handoff "Simple UI for creative studios") — an ALTERNATIVE shell that
// renders instead of this workspace when the sidebar switch is on Simple. The workspace
// below is unchanged apart from that switch in its footer.

// Desktop (Tauri) shell detection (unified helper, epic 4484 story 6). The first-run
// setup wizard is desktop-only; web/Docker (and a remote LAN browser) keep the
// existing first-run project gate. Tauri commands persist the wizard state (the API
// binds a random port each launch, so localStorage — keyed to the origin — can't be
// relied on across launches).

// Lazy-load the canvas editor so Konva (canvas-based, heavy) stays out of the
// initial bundle and the jsdom test path — it only loads when the view is opened.
const LibraryScreen = lazyScreen(
  () => import("./screens/LibraryScreen.jsx"),
  "LibraryScreen",
  "Assets",
);
const FullscreenPreview = lazyInteraction(
  () => import("./components/assetPanels.jsx"),
  "FullscreenPreview",
  "Asset preview",
  { modal: true },
);
const ImageStudio = lazyScreen(
  () => import("./screens/ImageStudio.jsx"),
  "ImageStudio",
  "Image Studio",
);
const VideoStudio = lazyScreen(
  () => import("./screens/VideoStudio.jsx"),
  "VideoStudio",
  "Video Studio",
);
const AudioStudio = lazyScreen(
  () => import("./screens/AudioStudio.jsx"),
  "AudioStudio",
  "Audio Studio",
);
const CharacterStudio = lazyScreen(
  () => import("./screens/CharacterStudio.jsx"),
  "CharacterStudio",
  "Characters",
);
const DocumentStudio = lazyScreen(
  () => import("./screens/DocumentStudio.jsx"),
  "DocumentStudio",
  "Document Studio",
);
const loadTrainingScreens = () => import("./screens/TrainingStudio.jsx");
const TrainingStudio = lazyScreen(loadTrainingScreens, "TrainingStudio", "Training Studio");
const TrainingDataSetsLibrary = lazyScreen(
  loadTrainingScreens,
  "TrainingDataSetsLibrary",
  "Data Sets",
);
const PresetManagerScreen = lazyScreen(
  () => import("./screens/PresetManagerScreen.jsx"),
  "PresetManagerScreen",
  "Presets",
);
const PoseLibraryScreen = lazyScreen(
  () => import("./screens/PoseLibraryScreen.jsx"),
  "PoseLibraryScreen",
  "Pose Library",
);
const KeyPointLibraryScreen = lazyScreen(
  () => import("./screens/KeyPointLibraryScreen.jsx"),
  "KeyPointLibraryScreen",
  "Key Point Library",
);
const EditorScreen = lazyScreen(
  () => import("./screens/EditorScreen.jsx"),
  "EditorScreen",
  "Video Editor",
);
const ImageEditor = lazyScreen(
  () => import("./screens/ImageEditor.jsx"),
  "ImageEditor",
  "Image Editor",
);
const VectorStudio = lazyScreen(
  () => import("./screens/VectorStudio.jsx"),
  "VectorStudio",
  "Vector Studio",
);
const QueueScreen = lazyScreen(
  () => import("./screens/QueueScreen.jsx"),
  "QueueScreen",
  "Queue",
);
const ModelManagerScreen = lazyScreen(
  () => import("./screens/ModelManagerScreen.jsx"),
  "ModelManagerScreen",
  "Models",
);
const DatasetCatalogsScreen = lazyScreen(
  () => import("./screens/DatasetCatalogsScreen.jsx"),
  "DatasetCatalogsScreen",
  "Dataset Catalogs",
);
const SettingsScreen = lazyScreen(
  () => import("./screens/SettingsScreen.jsx"),
  "SettingsScreen",
  "Settings",
);
const StatsScreen = lazyScreen(
  () => import("./screens/StatsScreen.jsx"),
  "StatsScreen",
  "Generation Stats",
);
const LogsScreen = lazyScreen(
  () => import("./screens/LogsScreen.jsx"),
  "LogsScreen",
  "Logs",
);
const LicensesScreen = lazyScreen(
  () => import("./screens/LicensesScreen.jsx"),
  "LicensesScreen",
  "Licenses",
);
// In-app help (SW-7491): the Help screen and its whole topic corpus load on first open.
const HelpScreen = lazyScreen(
  () => import("./help/HelpScreen.jsx"),
  "HelpScreen",
  "Help",
);
const SetupWizard = lazyScreen(
  () => import("./screens/SetupWizard.jsx"),
  "SetupWizard",
  "Setup Wizard",
);
const FirstRunProjectGate = lazyScreen(
  () => import("./components/shell/FirstRunProjectGate.jsx"),
  "FirstRunProjectGate",
  "Create your first workspace",
);
const SimpleShell = lazyScreen(
  () => import("./simple/SimpleShell.jsx"),
  "SimpleShell",
  "Simple UI",
);
const ModelLibraryDialog = lazyInteraction(
  () => import("./components/ModelLibraryDialog.jsx"),
  "ModelLibraryDialog",
  "Model library recovery",
);
// Shown only after the user relocates the model library (sc-19709).
const ModelLibraryRestartDialog = lazyInteraction(
  () => import("./components/ModelLibraryRestartDialog.jsx"),
  "ModelLibraryRestartDialog",
  "Model library restart",
);
const WorkflowEmbedDecisionModal = lazyInteraction(
  () => import("./components/WorkflowEmbedNotice.jsx"),
  "WorkflowEmbedDecisionModal",
  "Workflow sharing choice",
);
// SW-7472: the full-window Prompt Builder. Loaded only when a studio opens it.
const PromptBuilderScreen = lazyInteraction(
  () => import("./screens/promptBuilder/PromptBuilderScreen.jsx"),
  "PromptBuilderScreen",
  "Prompt Builder",
  { modal: true },
);
// SW-7473: the main-navigation entry's target-studio picker.
const PromptBuilderTargetPicker = lazyInteraction(
  () => import("./screens/promptBuilder/PromptBuilderTargetPicker.jsx"),
  "PromptBuilderTargetPicker",
  "Prompt Builder",
  { modal: true },
);
const NO_HELD_CATALOGS = Object.freeze([]);

export { navSections, viewTitles } from "./components/shell/ShellChrome.jsx";

function shellQueueSummary(summary) {
  if (!summary || !("activeJobs" in summary)) return summary;
  const { activeJobs, ...shell } = summary;
  return { ...shell, counts: { ...shell.counts, active: activeJobs.length } };
}

export function App() {
  const [health, setHealth] = useState(null);
  const [projects, setProjects] = useState([]);
  const [projectsLoaded, setProjectsLoaded] = useState(false);
  // Desktop first-run wizard gate: null = unknown (still reading on desktop),
  // true = no wizard needed (web, or already completed), false = show the wizard.
  const [setupCompleted, setSetupCompleted] = useState(isDesktopShell ? null : true);
  const [activeProject, setActiveProject] = useState(null);
  // A help address (`#help/<topic>/<anchor>`, SW-7492) opens Help at load, in either UI.
  const [helpAddressAtLoad] = useState(() => readHelpAddress(window.location.hash));
  const [activeView, setActiveView] = useState(helpAddressAtLoad ? "Help" : "Library");
  // True once BOTH preference reads have settled: the public one (shell paint, last view) and the
  // token-gated one (studio settings, tier picks, builder sessions). Every durable studio writer
  // waits on it, so nothing writes its defaults over a server copy this client has not read yet.
  const [navigationHydrated, setNavigationHydrated] = useState(false);
  const preferenceReadsRef = useRef({ public: false, private: false, view: null });
  // Bumped when the durable studio snapshot is seeded into the localStorage cache (sc-15425).
  // Part of the studios' React key, so a studio that mounted before the seed landed
  // remounts and re-reads it. See the seed call in the private ui-preferences effect.
  const [studioRestoreEpoch, setStudioRestoreEpoch] = useState(0);
  const [simpleActiveScreen, setSimpleActiveScreen] = useState(helpAddressAtLoad ? "help" : "image");
  // Help's open topic, section and return-to page (SW-7491), shared by both shells.
  const help = useHelpNavigation(helpAddressAtLoad);
  // The page each UI showed before Help, where the browser's Back out of Help returns (SW-7492).
  const pageBeforeHelpRef = useRef({ advancedView: "Library", simpleScreen: "image" });
  const [jobs, setStoredJobs] = useState([]);
  const jobsRef = useRef([]);
  const pageJobPolicyRef = useRef({ route: "Library", simple: false, projectId: null });
  const setJobs = useCallback((update) => {
    setStoredJobs((current) => {
      const incoming = typeof update === "function" ? update(current) : update;
      const next = retainPageJobs(incoming, pageJobPolicyRef.current);
      jobsRef.current = next;
      return next;
    });
  }, []);
  const [localGenerationJobIds, setLocalGenerationJobIds] = useState({ image: [], video: [], audio: [], document: [] });
  const [workers, setWorkers] = useState([]);
  const [queueSummary, setStoredQueueSummary] = useState(null);
  const setQueueSummary = useCallback((summary) => {
    const { route, simple } = pageJobPolicyRef.current;
    if (!summary || route === "Queue" || (simple && route === "queue")) {
      setStoredQueueSummary(summary);
    } else {
      setStoredQueueSummary(shellQueueSummary(summary));
    }
  }, []);
  // Platform capability gating: inert until the capabilities endpoint responds, while keeping a
  // separate readiness bit so consumers do not mistake the temporary fallback for authoritative
  // capability facts.
  const [macCapabilities, setMacCapabilities] = useState(DEFAULT_CAPABILITIES);
  const [macCapabilitiesAuthoritative, setMacCapabilitiesAuthoritative] = useState(false);
  const [macCapabilitiesError, setMacCapabilitiesError] = useState("");
  const [macCapabilitiesLoading, setMacCapabilitiesLoading] = useState(false);
  // The generation pickers must not treat the hand-authored fallback catalog as proof that a
  // model is present on this machine. Until GET /models completes its install/availability sweep,
  // keep the studios in an explicit initializing state instead (the request may legitimately take
  // tens of seconds on a cold start). A settled refresh keeps the last authoritative catalog live.
  const [trainingTargets, setTrainingTargets] = useState({ schemaVersion: 1, targets: [] });
  const [trainingPresets, setTrainingPresets] = useState({ schemaVersion: 1, presets: [] });
  const [trainingTargetsError, setTrainingTargetsError] = useState("");
  const [trainingPresetsError, setTrainingPresetsError] = useState("");
  const [loadedAssets, setStoredAssets] = useState([]);
  const assetsResidentRef = useRef(true);
  const setAssets = useCallback((update) => {
    if (assetsResidentRef.current || (Array.isArray(update) && update.length === 0)) setStoredAssets(update);
  }, []);
  const [loadedAssetsProjectId, setLoadedAssetsProjectId] = useState(null);
  const [assetLoadState, setAssetLoadState] = useState({
    projectId: null,
    status: "idle",
    error: "",
  });
  const [storedSelectedAssetId, setSelectedAssetId] = useState(null);
  // Scope project data during render, not in a passive effect. On A → B (or A
  // → no project), B's first render therefore cannot observe A's assets or raw
  // selection while B's catalog request is still pending.
  const assets = useMemo(
    () => (loadedAssetsProjectId === activeProject?.id ? loadedAssets : []),
    [activeProject?.id, loadedAssets, loadedAssetsProjectId],
  );
  const hasLibraryConsumerAsset = useMemo(
    () => assets.some(isLibraryAsset),
    [assets],
  );
  const selectedAssetId =
    loadedAssetsProjectId === activeProject?.id ? storedSelectedAssetId : null;
  // A project switch renders before its passive refresh effect runs. Treat that
  // first render as loading instead of briefly presenting the previous
  // project's settled state (or a misleading empty catalog).
  const activeAssetLoadState = useMemo(
    () =>
      activeProject && assetLoadState.projectId === activeProject.id
        ? assetLoadState
        : {
            projectId: activeProject?.id ?? null,
            status: activeProject ? "loading" : "idle",
            error: "",
          },
    [activeProject, assetLoadState],
  );
  const [projectFilter, setProjectFilter] = useState("all");
  const [requestedGpu, setRequestedGpu] = useState("auto");
  const [latestGenerationSetId, setLatestGenerationSetId] = useState(null);
  const [previewAsset, setPreviewAsset] = useState(null);
  // The collection the fullscreen preview was launched from, as an ordered list
  // of asset ids. Navigation (next/previous and the discard-advance) stays bound
  // to this set so scrolling never escapes into the Library or another
  // character's assets. `null` falls back to "all assets" for any legacy caller
  // that opens the preview without a scope.
  const [previewScopeIds, setPreviewScopeIds] = useState(null);
  // Scope entries the navigable (non-trashed) catalog lacked WHEN THE VIEWER OPENED, by
  // id: `{ asset, inCatalog }` with the launcher's own object. Covers dataset-owned
  // file/Parquet imports (synthetic ids, never in the catalog) and trashed library
  // members the launcher deliberately showed. Decided once at open, so an asset that
  // was navigable then and is purged/trashed while the viewer is open drops out.
  const [previewScopeSnapshot, setPreviewScopeSnapshot] = useState(null);
  // Latest navigable folded set and catalog ids, read by the stable openPreview.
  const foldedPreviewAssetsRef = useRef([]);
  const catalogAssetIdsRef = useRef(new Set());
  // Which way the user last scrolled in the fullscreen preview, so discarding an
  // asset advances in that same direction.
  const previewDirectionRef = useRef("next");
  // SW-7466: the dataset editor's preview controller (training/datasetPreviewController.js) when
  // the viewer was opened from a dataset, which puts it in dataset mode. Prev/next keep it.
  const [previewDataset, setPreviewDataset] = useState();
  const closePreview = useCallback(() => {
    setPreviewScopeIds(null);
    setPreviewScopeSnapshot(null);
    setPreviewDataset();
    setPreviewAsset(null);
  }, []);
  // Open the fullscreen preview bound to the collection it was launched from.
  // `scopeAssets` is the exact list the calling gallery rendered (folded or not);
  // we snapshot its ids so navigation tracks the live asset state but never
  // wanders outside that collection. Passing no scope clears it (global nav).
  // sc-4194: useCallback so the context-exposed setPreviewAsset identity is stable.
  const openPreview = useCallback((asset, scopeAssets, datasetController) => {
    if (!asset) return closePreview();
    setPreviewDataset(datasetController);
    const fallback = new Map();
    if (Array.isArray(scopeAssets)) {
      for (const item of scopeAssets) {
        if (!findFoldedAssetById(foldedPreviewAssetsRef.current, item.id)) {
          fallback.set(item.id, { asset: item, inCatalog: catalogAssetIdsRef.current.has(item.id) });
        }
      }
    }
    setPreviewScopeSnapshot(fallback.size ? fallback : null);
    setPreviewScopeIds(
      Array.isArray(scopeAssets) && scopeAssets.length
        ? scopeAssets.map((item) => item.id)
        : null,
    );
    setPreviewAsset(asset);
  }, [closePreview]);
  const [studioLaunch, setStudioLaunch] = useState(null);
  // SW-7472: the open Prompt Builder, or null. A studio opens it with
  // `{ owner, studio, studioLabel, model, onReturn({ prompt, negative, format, mode }) }` and stays
  // mounted underneath, so `onReturn` writes into that studio's prompt without touching its other
  // settings. `studio` is the target studio's id ("image", "video" or "character"), which keys the
  // builder's stored session (SW-7477); `studioLabel` is only display text, and `model` is the
  // studio's selected model entry, which sets the prompt format (SW-7474).
  // The builder lives only as long as its owner: `owner` is a token unique to the opening studio
  // instance, and that studio calls `releasePromptBuilder(owner)` when it unmounts — whatever
  // unmounted it (navigation, project or UI-mode switch, the access gate, a settings refusal) — so
  // a return can never target a studio that is gone. A release from a stale owner is ignored.
  //
  // SW-7473: a launch also belongs to the SHELL that was on screen when it opened (`shell`,
  // "advanced" or "simple", stamped here so no caller can get it wrong). It renders only in that
  // shell and is dropped as soon as that shell is not the one rendered (see
  // `promptBuilderHostShell` below). The main-navigation entry's launch has no studio behind it, so
  // this shell rule is what ends it.
  const [promptBuilderLaunch, setPromptBuilderLaunch] = useState(null);
  const promptBuilderHostShellRef = useRef(null);
  const openPromptBuilder = useCallback((launch) => {
    setPromptBuilderLaunch(launch ? { ...launch, shell: promptBuilderHostShellRef.current } : null);
  }, []);
  const closePromptBuilder = useCallback(() => setPromptBuilderLaunch(null), []);
  // SW-7473: the Advanced main-navigation entry's target picker (the Simple shell owns its own).
  const [promptBuilderPickerOpen, setPromptBuilderPickerOpen] = useState(false);
  // Catalogs a dialog keeps loaded over whatever page it opens on: the picker lists every studio's
  // models and the project's characters from any page. `holdCatalogDomains` returns the release.
  const [heldCatalogDomains, setHeldCatalogDomains] = useState(NO_HELD_CATALOGS);
  const holdCatalogDomains = useCallback((domains) => {
    setHeldCatalogDomains(domains);
    return () => setHeldCatalogDomains((current) => (current === domains ? NO_HELD_CATALOGS : current));
  }, []);
  const releasePromptBuilder = useCallback((owner) => {
    setPromptBuilderLaunch((current) => (current && current.owner === owner ? null : current));
  }, []);
  // sc-8730: the launch channel INTO the Image Editor canvas (crop/upscale/refine
  // screen, activeView === "ImageEditor"). Mirrors studioLaunch but targets the
  // editor's openAsset(assetId) rather than Image Studio. `id` is a fresh UUID per
  // launch so relaunching the same asset still fires the editor's id-keyed effect.
  const [editorLaunch, setEditorLaunch] = useState(null);
  // sc-4198: a small notices store replaces the single `error` string that used to
  // double as a message bus — the fragile "lora import:"/"lora training:" startsWith
  // protocol. Each notice has a stable `kind`; pushing a kind replaces only that kind
  // and dismissing clears only that kind, so an unrelated success (or a background SSE
  // refresh) no longer wipes an unread, still-relevant notice of a different kind.
  const [notices, setNotices] = useState([]);
  const pushNotice = useCallback((kind, message) => {
    const text = String(message ?? "");
    setNotices((current) => {
      const others = current.filter((notice) => notice.kind !== kind);
      return text ? [...others, { kind, message: text }] : others;
    });
  }, []);
  const dismissNoticeKind = useCallback((kind) => {
    setNotices((current) => {
      // Bail to the same array when nothing matches — callers run this on hot
      // paths (e.g. every media-ticket refresh), and returning a fresh array
      // would force a no-op re-render of the whole app each time.
      const next = current.filter((notice) => notice.kind !== kind);
      return next.length === current.length ? current : next;
    });
  }, []);
  // Back-compat: the existing setError(msg)/setError("") call sites map onto the
  // "general" notice kind — a truthy message replaces it, "" dismisses only it.
  const setError = useCallback((message) => pushNotice("general", message), [pushNotice]);
  const pushMemoryWarning = useCallback((message) => pushNotice("memory-warning", message), [pushNotice]);
  useEffect(
    () => subscribeJobSubmitWarnings((_warning, _job, text) => pushMemoryWarning(text)),
    [pushMemoryWarning],
  );
  const [studioSettingsRefusal, setStudioSettingsRefusal] = useState(null);
  // Domain loaders and mutations own separate notice slots. A successful Models
  // request must never erase a Training or Characters failure (sc-14783).
  const setDomainError = useCallback(
    (domain, message) => pushNotice(`domain:${domain}`, message),
    [pushNotice],
  );
  const domainErrors = useMemo(
    () => ({
      assets: (message) => setDomainError("assets", message),
      characters: (message) => setDomainError("characters", message),
      loras: (message) => setDomainError("loras", message),
      models: (message) => setDomainError("models", message),
      personTracks: (message) => setDomainError("person-tracks", message),
      presets: (message) => setDomainError("presets", message),
      promptBatches: (message) => setDomainError("prompt-batches", message),
      savedVoices: (message) => setDomainError("saved-voices", message),
      timelines: (message) => setDomainError("timelines", message),
      trainingDatasets: (message) => setDomainError("training-datasets", message),
      trainingPresets: (message) => setDomainError("training-presets", message),
      trainingTargets: (message) => setDomainError("training-targets", message),
    }),
    [setDomainError],
  );
  // Remote-access gate (epic 4484), extracted to a hook (sc-9750): owns access probe,
  // host password/token, login-gate draft + error, and the media-ticket mint that must
  // settle before protected data loads. `authenticated`/`ready` gate the data + SSE
  // effects below; `token` threads through the data hooks and every apiFetch call site.
  const {
    access,
    token,
    passwordDraft,
    setPasswordDraft,
    authError,
    authenticated,
    gateStatus,
    ready,
    saveToken,
    lockRemote,
  } = useAccessGate({ setError, pushNotice, dismissNoticeKind });
  // The unavailable-model-library prompt (sc-19709). One gate for the whole app: it holds at most
  // one blocked action and resumes it at most once, so a reconnect (or an impatient second click)
  // can never turn one blocked generation into two jobs. Registered as the module-level handler so
  // every submission path — and the studios' selection check — reaches it without prop threading.
  // The relocation sequence's three seams, built once and shared by the blocked-action prompt
  // (below) and the Settings → Storage "Model library" control, which relocates with no blocked
  // action to resume but with exactly the same two-write ordering and undo.
  const modelLibraryRelocator = useMemo(
    () => ({
      validate: (path, options) => validateModelLibrary(token, path, options),
      adopt: (path, options) => relocateModelLibrary(token, path, options),
      // Durable persistence of a relocated library is desktop state: the API hands back the exact
      // HF_HOME the shell must store, in the same field, file and normalization as the first-run
      // storage step. Returns an undo so the gate can restore the previous location if the
      // server's re-bind then fails — the two copies must never disagree.
      //
      // Fails CLOSED when the previous location cannot be read, BEFORE the first durable write:
      // without a previous location there is no undo, so a re-bind failure afterwards would leave
      // the shell pointed at the new library while the gate reported the previous location still
      // in use — the disagreement this undo path exists to prevent, with the wrong message on top.
      persist: async (target) => {
        // Nothing to persist — the browser shell keeps no copy of the location. A NO-OP undo, not
        // `null`: the gate treats a missing undo as "changed and unrestorable", and here nothing
        // changed, so the previous location genuinely is still in use.
        if (!isDesktopShell || !target?.hfHome) return () => {};
        let before = null;
        try {
          before = await tauriInvoke("get_storage_setup");
        } catch (error) {
          throw new Error(
            `The current model library location could not be read, so nothing was changed. ${String(error)}`.trim(),
          );
        }
        const previous = before?.hfHome ?? before?.hfHomeDefault ?? null;
        if (!previous) {
          throw new Error(
            "The current model library location could not be read, so nothing was changed.",
          );
        }
        // Already persisted (a reformatted or replaced drive re-bound in place): nothing to write.
        // Compared against the shell's PERSISTED location, never the running API's: after an
        // unapplied relocation ("Later") the two differ, and re-adopting the running library
        // must still put the persisted copy back.
        if (before?.hfHome === target.hfHome) return () => {};
        await tauriInvoke("set_model_library", { path: target.hfHome });
        return () => tauriInvoke("set_model_library", { path: previous });
      },
    }),
    [token],
  );
  const modelLibraryGate = useMemo(
    () =>
      createModelLibraryGate({
        probe: () => fetchModelLibraryStatus(token),
        ...modelLibraryRelocator,
      }),
    [token, modelLibraryRelocator],
  );
  const modelLibraryState = useSyncExternalStore(
    modelLibraryGate.subscribe,
    modelLibraryGate.getState,
  );
  useEffect(() => setModelLibraryHandler(modelLibraryGate.block), [modelLibraryGate]);
  // The relocated library, held until the user answers the restart disclosure. The relocation is
  // already durable at this point — this only decides WHEN the app picks it up.
  const [modelLibraryRelocation, setModelLibraryRelocation] = useState(null);
  // True while the NATIVE folder picker is up. The prompt's auto re-probe pauses on it: a drive
  // that comes back while the user is choosing a folder must not resume the submission behind a
  // modal OS dialog the user cannot see past.
  const [modelLibraryPickerOpen, setModelLibraryPickerOpen] = useState(false);
  // What the user is told once the prompt's relocation is adopted. A re-bind of the library this
  // process already reads is in effect now (the gate resumed the blocked action), so there is no
  // restart to disclose, only which models now need downloading again. Any other location applies
  // after a restart, as before.
  // `refreshModels` comes from `useModelsAndLoras` further down; a ref lets the adoption handler
  // reach it without reordering the hooks.
  const refreshModelsRef = useRef(null);
  const settleModelLibraryAdoption = useCallback(
    (adopted) => {
      if (!adopted) return;
      const demoted = adopted.replacement?.demotedRepositories ?? [];
      const redownload = demoted.length
        ? ` ${demoted.length} ${demoted.length === 1 ? "model is" : "models are"} no longer on it and must be downloaded again: ${demoted.join(", ")}.`
        : "";
      if (adopted.restartRequired === false) {
        // In effect now: the server rebuilt its catalog, so the client's copy must follow, or a
        // demoted model keeps its stale "Ready" row and the re-download the notice asks for is
        // unreachable until a reload.
        refreshModelsRef.current?.().catch(() => {});
        pushNotice(
          "general",
          `SceneWorks is using the model library at ${adopted.libraryRoot ?? adopted.hfHome} again.${redownload}`,
        );
        return;
      }
      if (!adopted.hfHome) return;
      // `droppedSubmission`: the prompt path dropped whatever the user was submitting; the restart
      // disclosure says so. The Settings path below has no submission to drop.
      setModelLibraryRelocation({ ...adopted, droppedSubmission: true });
      // The notice outlives the dialog, so "Later" still leaves the reason visible.
      pushNotice(
        "general",
        `Model library set to ${adopted.hfHome} — restart SceneWorks to apply it. The generation you started was not queued; submit it again after the restart.${redownload}`,
      );
    },
    [pushNotice],
  );
  const chooseModelLibraryLocation = useCallback(async () => {
    if (!isDesktopShell) return;
    setModelLibraryPickerOpen(true);
    let picked = null;
    try {
      picked = await tauriInvoke("choose_folder").catch(() => null);
    } finally {
      setModelLibraryPickerOpen(false);
    }
    if (!picked) return;
    settleModelLibraryAdoption(await modelLibraryGate.relocate(picked));
  }, [modelLibraryGate, settleModelLibraryAdoption]);
  // "Use the library at this location": the configured library is present but is not the one
  // SceneWorks recorded (the drive was reformatted or replaced). The same guarded relocation as a
  // picked folder, so anything the library lacks still stops at the confirmation first.
  const useCurrentModelLibrary = useCallback(
    async (libraryPath) => {
      if (!isDesktopShell || !libraryPath) return;
      settleModelLibraryAdoption(await modelLibraryGate.relocate(libraryPath));
    },
    [modelLibraryGate, settleModelLibraryAdoption],
  );
  const confirmModelLibraryReplacement = useCallback(async () => {
    settleModelLibraryAdoption(await modelLibraryGate.confirmReplacement());
  }, [modelLibraryGate, settleModelLibraryAdoption]);
  // Settings → Storage → Model library → Change…: the same relocation (validate, persist, re-bind,
  // undo on failure) and the same restart disclosure as the prompt, with no blocked action. Resolves
  // to the adopted target, `null` when the picker was dismissed; rejects with the user-facing
  // message when the folder was refused or a write failed, for the Settings screen to show inline.
  // Unlike the prompt path there is no `modelLibraryPickerOpen` bracket: that flag only pauses the
  // gate's auto re-probe, and with no blocked action pending there is nothing a re-probe could
  // resume behind the native dialog.
  const changeModelLibrary = useCallback(async () => {
    if (!isDesktopShell) return null;
    const picked = await tauriInvoke("choose_folder").catch(() => null);
    if (!picked) return null;
    const adopted = await adoptModelLibrary(modelLibraryRelocator, picked);
    setModelLibraryRelocation({ ...adopted, droppedSubmission: false });
    return adopted;
  }, [modelLibraryRelocator]);
  // The drop guard that stops a stray file from navigating the webview (issue #1308) is
  // installed further down, next to `useWorkflowDrop` — it now hands the unclaimed file to
  // the workflow inspector (sc-15951), which needs the active project and `importAsset`.
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const sidebarChanged = useRef(false);
  const changeSidebarCollapsed = (next) => {
    sidebarChanged.current = true;
    setSidebarCollapsed(next);
    persistNavigationPreferences({ sidebarCollapsed: next });
  };
  const { theme, setTheme, changeTheme, accent, setAccent, changeAccent, context: themeAccentContext } = useThemeAccent();

  // Simple UI (design handoff). `simpleUiDefault` is the persisted "Use Simple UI by
  // default" preference — same durable contract as theme/accent (server copy in
  // ui-preferences.json + a localStorage instant-paint cache), because the desktop
  // shell's per-launch 127.0.0.1:<port> origin wipes origin-keyed localStorage.
  // `uiModeOverride` is this session's sidebar pick, which wins over the preference;
  // a phone viewport wins over both (the full workspace is unusable at that width).
  const [simpleUiDefault, setSimpleUiDefault] = useState(readStoredSimpleDefault);
  const [uiModeOverride, setUiModeOverride] = useState(null);
  const viewportWidth = useViewportWidth();
  const uiModeLocked = uiModeLockedToSimple(viewportWidth);
  const uiMode = resolveUiMode({
    simpleDefault: simpleUiDefault,
    override: uiModeOverride,
    width: viewportWidth,
  });
  const changeSimpleUiDefault = useCallback((next) => {
    setSimpleUiDefault(next);
    writeStoredSimpleDefault(next);
    putUiPreferences({ simpleUi: next }).catch(() => {});
  }, []);
  // Embedded workflow (sc-15953, epic 15945). `embedWorkflow` is the durable
  // `embedWorkflowInImages` preference; the WORKER reads it off ui-preferences.json at the PNG
  // write seam on every job, so a flip here lands on the next generation with no restart. Same
  // durable contract as theme/accent, and for a sharper reason: the desktop shell's per-launch
  // origin wipes localStorage, so a preference stored only there would silently revert to the ON
  // default on the next launch — turning a deliberate privacy opt-out back on.
  const [embedWorkflow, setEmbedWorkflow] = useState(readEmbedWorkflowInImages);
  // `workflowEmbedNoticeSeen` is the legacy persisted key, now used as the durable "choice made"
  // marker. Keeping the key preserves every prior decision across upgrades.
  const [workflowEmbedNoticeSeen, setWorkflowEmbedNoticeSeen] = useState(
    readWorkflowEmbedNoticeSeen,
  );
  const [workflowEmbedNoticeOpen, setWorkflowEmbedNoticeOpen] = useState(false);
  const [workflowEmbedDecisionSaving, setWorkflowEmbedDecisionSaving] = useState(false);
  const [workflowEmbedDecisionError, setWorkflowEmbedDecisionError] = useState("");
  const [settingsSharingFocusRequest, setSettingsSharingFocusRequest] = useState(0);
  const pendingWorkflowGenerationRef = useRef(null);
  const workflowEmbedHydrationWaitersRef = useRef([]);
  const workflowEmbedDecisionSavingRef = useRef(false);
  // Read by the generation gate below, which is memoized and would otherwise close over stale
  // values. The gate waits for durable hydration before it decides whether the modal is needed.
  const workflowEmbedRef = useRef({ hydrated: false, embed: true, seen: false });
  workflowEmbedRef.current.embed = embedWorkflow;
  workflowEmbedRef.current.seen = workflowEmbedNoticeSeen;
  // Both writes go through `persistWorkflowEmbedPreference`, which retries and then REPORTS. A
  // swallowed `.catch(() => {})` is wrong for this pair specifically: localStorage is only an
  // instant-paint mirror, and on the desktop shell it is wiped by the per-launch origin — so a
  // dropped PUT is not "saved locally", it is a privacy opt-out that reverts to ON at the next
  // launch, or a disclosure that fires again as though it had never been dismissed. Both are
  // things the user should be told about rather than discover.
  const changeEmbedWorkflow = useCallback(
    (next) => {
      setEmbedWorkflow(next);
      writeEmbedWorkflowInImages(next);
      persistWorkflowEmbedPreference({ embedWorkflowInImages: next }).catch(() => {
        pushNotice(
          "workflow-embed",
          "Could not save whether generated images include their recipe. The setting is active now but may revert when SceneWorks restarts.",
        );
      });
    },
    [pushNotice],
  );
  const settlePendingWorkflowGeneration = useCallback((allow) => {
    const pending = pendingWorkflowGenerationRef.current;
    if (!pending) return;
    pendingWorkflowGenerationRef.current = null;
    pending(Boolean(allow));
  }, []);

  const chooseWorkflowEmbedding = useCallback(
    async (next) => {
      if (workflowEmbedDecisionSavingRef.current) return;
      workflowEmbedDecisionSavingRef.current = true;
      setWorkflowEmbedDecisionSaving(true);
      setWorkflowEmbedDecisionError("");
      try {
        await persistWorkflowEmbedPreference({
          embedWorkflowInImages: Boolean(next),
          workflowEmbedNoticeSeen: true,
        });
        workflowEmbedRef.current.embed = Boolean(next);
        workflowEmbedRef.current.seen = true;
        setEmbedWorkflow(Boolean(next));
        setWorkflowEmbedNoticeSeen(true);
        writeEmbedWorkflowInImages(Boolean(next));
        writeWorkflowEmbedNoticeSeen(true);
        setWorkflowEmbedNoticeOpen(false);
        settlePendingWorkflowGeneration(true);
      } catch {
        setWorkflowEmbedDecisionError(
          "SceneWorks could not save your choice. Check the connection and try again.",
        );
      } finally {
        workflowEmbedDecisionSavingRef.current = false;
        setWorkflowEmbedDecisionSaving(false);
      }
    },
    [settlePendingWorkflowGeneration],
  );

  // A completed choice is mirrored to other mounted tabs so they cannot ask independently.
  useEffect(
    () =>
      subscribeWorkflowEmbedFlags(({ embed, seen }) => {
        setEmbedWorkflow(embed);
        // One-way: see `subscribeWorkflowEmbedFlags`. `seen` is a record that something was said,
        // and another tab clearing its storage is not evidence it never was.
        if (seen) {
          workflowEmbedRef.current.seen = true;
          setWorkflowEmbedNoticeSeen(true);
          setWorkflowEmbedNoticeOpen(false);
          settlePendingWorkflowGeneration(true);
        }
      }),
    [settlePendingWorkflowGeneration],
  );
  // The first undecided generation is held before its POST. A choice resumes that one request;
  // Settings cancels it so no image can be written with an unresolved preference.
  const confirmWorkflowEmbeddingBeforeGeneration = useCallback(async () => {
    if (!workflowEmbedRef.current.hydrated) {
      await new Promise((resolve) => {
        workflowEmbedHydrationWaitersRef.current.push(resolve);
      });
    }
    const state = workflowEmbedRef.current;
    if (state.seen) {
      return true;
    }
    if (pendingWorkflowGenerationRef.current) {
      return false;
    }
    setWorkflowEmbedDecisionError("");
    setWorkflowEmbedNoticeOpen(true);
    return new Promise((resolve) => {
      pendingWorkflowGenerationRef.current = resolve;
    });
  }, []);
  const activeProjectRef = useRef(null);

  const activeViewRef = useRef(activeView);
  const localGenerationJobIdsRef = useRef(localGenerationJobIds);
  const generatedAssetRefreshesRef = useRef(new Map());

  const healthRequestRef = useRef(null);

  // Latest purgeAsset, held in a ref so the App-level scratch-op survivor (sc-8850) can
  // purge orphaned scratch/result assets from the SSE handler without re-subscribing.
  const purgeAssetRef = useRef(null);

  // A screen (the Image Editor, sc-2434) can register a guard that runs before a
  // user-initiated navigation leaves it — e.g. to confirm discarding unsaved edits.
  // Programmatic setActiveView calls (post-generation hops) deliberately bypass it.
  const leaveGuardsRef = useRef(new Set());
  const registerLeaveGuard = useCallback((guard) => {
    leaveGuardsRef.current.add(guard);
    return () => { leaveGuardsRef.current.delete(guard); };
  }, []);
  // In-flight Image-Editor AI-op scratch registry (sc-8850). The editor stages an
  // ephemeral scratch asset per AI op and normally loads the result back + purges
  // everything itself. But navigating away mid-job unmounts the editor, so that
  // in-component purge never runs. This registry lives in App (survives the unmount) and
  // purges the tracked scratch/mask + result assets whenever such a job terminates and
  // the editor is no longer claiming it. It calls purgeAsset through a ref so it stays
  // stable across renders. See editorScratch.js for the full survivor behaviour.
  const editorScratchRegistryRef = useRef(null);
  if (!editorScratchRegistryRef.current) {
    editorScratchRegistryRef.current = createEditorScratchRegistry({
      purgeAsset: (asset) => purgeAssetRef.current?.(asset),
    });
  }
  const editorScratchRegistry = editorScratchRegistryRef.current;
  // Latest jobs list, so the claim-release sweep can read it without re-subscribing.
  const trackEditorScratchOp = useCallback(
    (jobId, assets, options) => editorScratchRegistry.track(jobId, assets, options),
    [editorScratchRegistry],
  );
  const releaseEditorScratchOp = useCallback(
    (jobId, resultJob = null) => editorScratchRegistry.release(jobId, resultJob),
    [editorScratchRegistry],
  );
  const registerEditorScratchClaim = useCallback(
    (getClaimedIds) => editorScratchRegistry.registerClaim(getClaimedIds, () => jobsRef.current),
    [editorScratchRegistry],
  );
  // An accepted page exit also closes the Prompt Builder (its own guard asked about its work), so
  // a builder with no studio behind it does not stay over the page the user moved to.
  const requestPageExit = useCallback((onAccepted) => {
    const guards = [...leaveGuardsRef.current];
    function proceed(index) {
      if (index === guards.length) {
        if (onAccepted() === false) return false;
        setPromptBuilderLaunch(null);
        return true;
      }
      const decision = guards[index]();
      if (decision && typeof decision.then === "function") {
        return decision.then((ok) => ok !== false && proceed(index + 1));
      }
      return decision !== false && proceed(index + 1);
    }
    return proceed(0);
  }, []);
  const navTo = useCallback((viewId) => {
    if (viewId === activeViewRef.current) return true;
    return requestPageExit(() => setActiveView(viewId));
  }, [requestPageExit]);
  // SW-7473 (E5): the main-navigation entry. After its picker names a target studio and model, the
  // builder opens with no studio behind it; its return opens that studio with the prompt applied.
  // The prompt travels through the ordinary studio launch, `{ id, view, promptBuilder: { model,
  // result } }`, which the target studio applies once (usePromptBuilderStudioLaunch); `result` is
  // the builder's return payload unchanged. In the Advanced shell the move to another page goes
  // through the page-exit guards; a refusal returns false and the builder stays open. The Simple
  // shell has no page guards and moves by screen id.
  // SW-7478: `batchLaunch` (`batch`, `batchText`) says whether the target studio runs a Batch
  // Roulette and holds its current batch list; the list returns the same way.
  const openPromptBuilderForStudio = useCallback(({ view, studio, label, model, ...batchLaunch }) => {
    // The shell on screen now is the one the builder belongs to (openPromptBuilder stamps the same).
    const shell = promptBuilderHostShellRef.current;
    openPromptBuilder({
      owner: {},
      studio,
      studioLabel: label,
      model: model ?? null,
      ...batchLaunch,
      onReturn: (result) => {
        // crypto.randomUUID exists only in a secure context, so plain-HTTP LAN mode has none.
        const id = globalThis.crypto?.randomUUID?.() ?? `prompt-builder-${Date.now()}-${Math.random().toString(36).slice(2)}`;
        const launch = { id, view, promptBuilder: { model: model?.id ?? null, result } };
        const land = () => {
          if (shell === "simple") setSimpleActiveScreen(view);
          else setActiveView(view);
          setStudioLaunch(launch);
        };
        if (shell === "simple" || view === activeViewRef.current) {
          land();
          return true;
        }
        return requestPageExit(land);
      },
    });
  }, [openPromptBuilder, requestPageExit]);
  const changeUiMode = useCallback((next) => {
    if (next === uiMode) return true;
    return requestPageExit(() => setUiModeOverride(next));
  }, [requestPageExit, uiMode]);
  const openWorkflowSharingSettings = useCallback(() => {
    requestPageExit(() => {
      setWorkflowEmbedNoticeOpen(false);
      setWorkflowEmbedDecisionError("");
      settlePendingWorkflowGeneration(false);
      setSettingsSharingFocusRequest((request) => request + 1);
      setSimpleActiveScreen("settings");
      setActiveView("Settings");
    });
  }, [requestPageExit, settlePendingWorkflowGeneration]);

  // A screen holding an unsaved draft (Training Studio / Data Sets, sc-11970) can register
  // a guard consulted before the active PROJECT is switched — which would otherwise silently
  // reset the screen and discard the draft. Distinct from the nav leave-guard above: project
  // switch bypasses navTo entirely, and page leave guards protect ordinary navigation as well as
  // on a project change. Like the nav guard, a promise defers the switch until the user
  // answers; only a falsy answer cancels it. The guard receives the target project.
  const projectSwitchGuardRef = useRef(null);
  const registerProjectSwitchGuard = useCallback((guard) => {
    projectSwitchGuardRef.current = guard;
    return () => {
      if (projectSwitchGuardRef.current === guard) projectSwitchGuardRef.current = null;
    };
  }, []);
  // Consult the project-switch guard (if any) then switch. Resolves to whether the switch
  // actually happened, so imperative callers — creating a NEW workspace (createProject) — can
  // gate their follow-up (navigating into it) on the user confirming the discard (sc-11970).
  const requestProjectSwitch = useCallback(async (project) => {
    // No-op re-selection (same project) and clears bypass the guard — nothing is discarded.
    if (!project || project.id === activeProjectRef.current?.id) {
      setActiveProject(project);
      return true;
    }
    const guard = projectSwitchGuardRef.current;
    if (guard) {
      const decision = guard(project);
      const proceed =
        decision && typeof decision.then === "function" ? await decision : decision !== false;
      if (!proceed) return false; // guard cancelled → user kept editing, nothing discarded
    }
    if (guard) { setActiveProject(project); return true; }
    return requestPageExit(() => setActiveProject(project));
  }, [requestPageExit]);
  // The ProjectSwitcher's onSelect fires the guarded switch and forgets the result.
  const selectProject = useCallback(
    (project) => {
      void requestProjectSwitch(project);
    },
    [requestProjectSwitch],
  );

  // Only the foreground route owns catalogs. The shell keeps job lifecycle state
  // separately so switching pages never interrupts work or its live progress.
  const hydrationRoute = isDesktopShell && setupCompleted === false && authenticated
    ? "Setup" : uiMode === SIMPLE_MODE ? simpleActiveScreen : activeView;
  const simpleHydrationRoute = hydrationRoute !== "Setup" && uiMode === SIMPLE_MODE;
  const residentDomains = useMemo(() => new Set(ready ? [
    ...hydrationDomainsForRoute(hydrationRoute, { simple: simpleHydrationRoute }),
    ...hydrationDomainsForRoute(hydrationRoute, { simple: simpleHydrationRoute, deferred: true }),
    ...heldCatalogDomains,
  ] : []), [hydrationRoute, simpleHydrationRoute, ready, heldCatalogDomains]);

  useInsertionEffect(() => {
    assetsResidentRef.current = residentDomains.has("assets");
    pageJobPolicyRef.current = {
      route: hydrationRoute, simple: simpleHydrationRoute, projectId: activeProject?.id,
      ownsScratch: (id) => editorScratchRegistry.owns(id),
    };
  }, [hydrationRoute, simpleHydrationRoute, activeProject?.id, editorScratchRegistry, residentDomains]);
  useLayoutEffect(() => {
    setJobs((current) => current);
    setStoredQueueSummary((current) => {
      if (!current || hydrationRoute === "Queue" || (simpleHydrationRoute && hydrationRoute === "queue")) return current;
      return shellQueueSummary(current);
    });
    closePreview();
    setStudioLaunch((current) => current?.view === hydrationRoute ? current : null);
    if (hydrationRoute !== "ImageEditor") setEditorLaunch(null);
  }, [hydrationRoute, simpleHydrationRoute, closePreview, setJobs]);

  // Detailed history is page data. Reacquire it on entry without reconnecting
  // or reducing the live job stream used for progress and background batches.
  useEffect(() => {
    if (!ready || !projectsLoaded || !pageNeedsJobDetails(hydrationRoute, simpleHydrationRoute)) return;
    const controller = new AbortController();
    jobsApi.list(token, { signal: controller.signal }).then((items) => {
      if (!controller.signal.aborted) setJobs((current) => mergeFreshJobs(current, items));
    }).catch((error) => {
      if (!isAbortError(error) && !controller.signal.aborted) setDomainError("jobs", error.message);
    });
    return () => controller.abort();
  }, [hydrationRoute, simpleHydrationRoute, activeProject?.id, projectsLoaded, ready, token, setJobs, setDomainError]);

  const { jobAction, cancelJobs, context: jobActionsContext } = useJobActions({ token, setJobs, setError });
  const backgroundImageBatch = useBatchController({ activeProject, jobs, jobAction, cancelJobs });
  // SW-7479: Video, Character and Simple Image Studio's Batch Roulette runs, owned here like Image
  // Studio's so a run keeps queueing and reporting progress when its studio is closed. Simple Image
  // has its own: a controller keeps the runtime it first loaded, and Image Studio's is its own.
  const backgroundVideoBatch = useBatchController({ activeProject, jobs, jobAction, cancelJobs });
  const backgroundCharacterBatch = useBatchController({ activeProject, jobs, jobAction, cancelJobs });
  const backgroundSimpleImageBatch = useBatchController({ activeProject, jobs, jobAction, cancelJobs });

  const { createVideoJob, context: jobCreatorsContext } = useJobCreators({
    token, activeProject, requestedGpu, setJobs, setError, onWarning: pushMemoryWarning, setActiveView, activeViewRef, confirmWorkflowEmbeddingBeforeGeneration
  });

  const { setCharacters, refreshCharacters, context: charactersContext } = useCharacters({
    resident: residentDomains.has("characters"),
    token,
    activeProject,
    activeProjectRef,
    setError: domainErrors.characters,
    requestedGpu,
    setActiveView,
  });

  const { setPresets, refreshPresets, context: presetsContext } = usePresets({ resident: residentDomains.has("presets"), token, activeProject, activeProjectRef, setError: domainErrors.presets });

  const { setSavedVoices, refreshSavedVoices, context: savedVoicesContext } = useSavedVoices({
    resident: residentDomains.has("savedVoices"),
    token,
    activeProject,
    activeProjectRef,
    setError: domainErrors.savedVoices,
  });

  const { setPromptBatches, refreshPromptBatches, context: promptBatchesContext } = usePromptBatches({
    resident: residentDomains.has("promptBatches"),
    token,
    activeProject,
    activeProjectRef,
    setError: domainErrors.promptBatches,
  });

  const { setTrainingDatasets, setTrainingDatasetsProjectId, setTrainingDatasetsError, refreshTrainingDatasets, context: trainingContext } = useTraining({
    resident: residentDomains.has("trainingDatasets"),
    token,
    activeProject,
    activeProjectRef,
    setError: domainErrors.trainingDatasets,
    setJobs,
  });

  const { refreshModels, refreshModelAndLoras, models, loras, setLoras, refreshLoras, createModelDownloadJob, createLoraDownloadJob, context: modelsAndLorasContext } = useModelsAndLoras({
    resident: residentDomains.has("models"),
    lorasResident: residentDomains.has("loras"),
    token,
    activeProject,
    activeProjectRef,
    setError: domainErrors.models,
    setLoraError: domainErrors.loras,
    setJobs,
    setActiveView,
  });
  useEffect(() => {
    refreshModelsRef.current = refreshModels;
  }, [refreshModels]);

  const { setPersonTracks, refreshPersonTracks, context: personTracksContext } = usePersonTracks({
    resident: residentDomains.has("personTracks"),
    token,
    activeProject,
    activeProjectRef,
    setError: domainErrors.personTracks,
    requestedGpu,
    setActiveView,
  });

  const { setTimelines, setTimelinesProjectId, setSelectedTimelineId, setActiveTimeline, refreshTimelines, enqueueTimelineGenerationApply, context: timelinesContext } = useTimelines({
    resident: residentDomains.has("timelines"),
    token,
    activeProject,
    activeProjectRef,
    setError: domainErrors.timelines,
    pushNotice,
    requestedGpu,
    setActiveView,
    createVideoJob,
  });

  // `usable !== false` fails closed on external ComfyUI base models (sc-10667): they
  // are surfaced in the catalog with a reason but not yet runnable (the per-family
  // loaders are sc-10668+), so they must not be offered as a generation target.
  // Manifest models never set `usable`, so they are unaffected.
  const imageModels = useMemo(() => {
    return generationModelsForType(models, "image");
  }, [models]);
  const videoModels = useMemo(() => generationModelsForType(models, "video"), [models]);
  // Audio models (epic 13400) are resolved from the authoritative live catalog and consumed by
  // Audio Studio (C0/C1). Per-mode eligibility comes from audioModelServesMode.
  const audioModels = useMemo(() => {
    return generationModelsForType(models, "audio");
  }, [models]);
  const selectedAsset = useMemo(
    () => assets.find((asset) => asset.id === selectedAssetId) ?? assets[0] ?? null,
    [assets, selectedAssetId],
  );
  // Discarded (trashed) assets are excluded from the fullscreen navigation so
  // they don't show up while scrolling; purged assets are already dropped from
  // `assets` entirely.
  const foldedPreviewAssets = useMemo(
    () => foldUpscaledAssetVariants(assets.filter((asset) => !asset.status?.trashed)),
    [assets],
  );
  foldedPreviewAssetsRef.current = foldedPreviewAssets;
  catalogAssetIdsRef.current = useMemo(() => new Set(assets.map((asset) => asset.id)), [assets]);
  // SW-7466: dataset mode never folds — the viewer shows the exact member asked for, so an original
  // whose upscale is in the catalog stays the original.
  const previewedAsset = useMemo(
    () => (previewAsset && !previewDataset ? findFoldedAssetById(foldedPreviewAssets, previewAsset.id) ?? previewAsset : previewAsset),
    [foldedPreviewAssets, previewAsset, previewDataset],
  );
  // The catalog holds summary listings; the asset open in the detail panel or the fullscreen
  // viewer is upgraded in place to its full envelope (recipe, generation set, adapter settings).
  useFullAssetHydration({
    assets,
    assetIds: [selectedAsset?.id, previewAsset?.id],
    token,
    setAssets,
    activeProjectRef,
  });
  // The ordered, folded set the preview can navigate — restricted to the launch
  // collection so scrolling never escapes into the Library or another character.
  const previewScopeAssets = useMemo(() => {
    // Fallback applies only to ids the navigable set lacked at open (see
    // previewScopeSnapshot). One that was in the catalog then (a trashed member) must
    // still be there; if it has since been purged it drops out.
    let fallbackById = null;
    if (previewScopeSnapshot && previewScopeIds) {
      const catalogIds = new Set(assets.map((asset) => asset.id));
      fallbackById = new Map();
      for (const [id, entry] of previewScopeSnapshot) {
        if (!entry.inCatalog || catalogIds.has(id)) fallbackById.set(id, entry.asset);
      }
    }
    return restrictFoldedToScope(foldedPreviewAssets, previewScopeIds, fallbackById);
  }, [assets, foldedPreviewAssets, previewScopeIds, previewScopeSnapshot]);
  // The source image an edit was derived from (asset.lineage.sourceAssetId), resolved
  // from the live asset set so the Image Viewer can offer an Original↔Edited side-by-side
  // compare (the edit stays its own separate tile — this is a view link, not a fold).
  // Null when the previewed asset isn't a derived edit or its source is gone (purged). On the
  // Library routes the catalog is the Library slice, so a Character Studio source is fetched on
  // its own rather than silently dropping the compare.
  const previewSourceAsset = useCatalogAssetById({
    assets,
    assetId: previewedAsset?.lineage?.sourceAssetId ?? null,
    projectId: previewedAsset?.projectId ?? activeProject?.id ?? null,
    token,
  });
  const previewNavigation = useMemo(() => {
    if (!previewedAsset || previewScopeAssets.length < 2) {
      return { previous: null, next: null };
    }
    const currentIndex = previewScopeAssets.findIndex((asset) => asset.id === previewedAsset.id);
    if (currentIndex < 0) {
      return { previous: null, next: null };
    }
    return {
      previous: currentIndex > 0 ? previewScopeAssets[currentIndex - 1] : null,
      next: currentIndex < previewScopeAssets.length - 1 ? previewScopeAssets[currentIndex + 1] : null,
    };
  }, [previewScopeAssets, previewedAsset]);
  const latestAssets = useMemo(
    () => assets.filter((asset) => asset.generationSetId === latestGenerationSetId),
    [assets, latestGenerationSetId],
  );
  const latestImageAssets = useMemo(() => latestAssets.filter((asset) => asset.type === "image"), [latestAssets]);
  const latestVideoAssets = useMemo(() => latestAssets.filter((asset) => asset.type === "video"), [latestAssets]);
  // Recent Assets (sc-2088 / sc-2089) — the 20 most recent image/video assets
  // generated in the active project. Replaces `latestImageAssets`/
  // `latestVideoAssets` (which only ever showed the latest single generation
  // set) as the studio "what just came out" list. Sorted newest-first.
  const recentImageAssets = useMemo(
    () =>
      dropUpscaledVariants(
        assets.filter((asset) => !asset.status?.trashed && asset.type === "image" && (!activeProject?.id || asset.projectId === activeProject.id)),
      )
        .sort(sortNewest)
        .slice(0, 20),
    [assets, activeProject?.id],
  );
  const recentVideoAssets = useMemo(
    () =>
      assets
        .filter((asset) => !asset.status?.trashed && asset.type === "video" && (!activeProject?.id || asset.projectId === activeProject.id))
        .slice()
        .sort(sortNewest)
        .slice(0, 20),
    [assets, activeProject?.id],
  );
  // The audio twin of recentImage/recentVideoAssets (epic 14361): the Audio Studio's results
  // zone groups this session's runs AND the project's recent clips, so "Latest audio" is
  // populated on a fresh launch instead of empty until you generate something.
  const recentAudioAssets = useMemo(
    () =>
      assets
        .filter((asset) => !asset.status?.trashed && asset.type === "audio" && (!activeProject?.id || asset.projectId === activeProject.id))
        .slice()
        .sort(sortNewest)
        .slice(0, 20),
    [assets, activeProject?.id],
  );
  const imageLocalJobs = useMemo(
    () => buildLocalJobStack(localGenerationJobIds.image, jobs, activeProject?.id, isImageGenerationJob),
    [activeProject?.id, jobs, localGenerationJobIds.image],
  );
  const videoLocalJobs = useMemo(
    () => buildLocalJobStack(localGenerationJobIds.video, jobs, activeProject?.id, isVideoGenerationJob),
    [activeProject?.id, jobs, localGenerationJobIds.video],
  );
  const audioLocalJobs = useMemo(
    () => buildLocalJobStack(localGenerationJobIds.audio, jobs, activeProject?.id, isAudioGenerationJob),
    [activeProject?.id, jobs, localGenerationJobIds.audio],
  );
  const documentLocalJobs = useMemo(
    () => buildLocalJobStack(localGenerationJobIds.document, jobs, activeProject?.id, isInterleaveJob),
    [activeProject?.id, jobs, localGenerationJobIds.document],
  );
  const queueCounts = useMemo(() => {
    if (queueSummary?.counts) {
      return {
        ...queueSummary.counts,
        active: queueSummary.activeJobs?.length ?? queueSummary.counts.active ?? jobs.filter((job) => !terminalStatuses.has(job.status)).length,
      };
    }
    return jobs.reduce(
      (counts, job) => {
        counts[job.status] = (counts[job.status] ?? 0) + 1;
        if (!terminalStatuses.has(job.status)) {
          counts.active += 1;
        }
        return counts;
      },
      { active: 0 },
    );
  }, [jobs, queueSummary]);
  // Jobs actually executing on a worker. The restart disclosure (sc-19709) withholds "Restart now"
  // while any of these are in flight: the teardown is graceful, but interrupting a render still
  // throws away the work, so the user defers rather than discovers. Prefers the server's own count
  // when the queue summary is loaded, since `jobs` is a recent window rather than the whole queue.
  const runningJobCount = useMemo(
    () =>
      queueSummary?.counts?.running ??
      jobs.filter((job) => job.status === "running").length,
    [jobs, queueSummary],
  );
  const filteredJobs = useMemo(() => {
    if (projectFilter === "all") {
      return jobs;
    }
    return jobs.filter((job) => job.projectId === projectFilter);
  }, [jobs, projectFilter]);
  const visibleWorkers = useMemo(
    () => workers.filter((worker) => isActiveWorker(worker) && !isPlaceholderOnlyGpuWorker(worker)),
    [workers],
  );
  // O(1) lookup by worker.id so every WorkerProgressCard consumer reads live
  // worker state without rebuilding the map per screen (sc-2082).
  const workersById = useMemo(() => buildWorkersById(workers), [workers]);
  // Person-workflow readiness, derived from the live (non-offline) workers so it
  // tracks SSE worker registration/offline transitions instantly. Mirrors the
  // server's GET /api/v1/capabilities/person (person_readiness_from_workers); the
  // worker SSE handlers keep `workers` current, so this never goes stale.
  const personReadiness = useMemo(() => {
    // sc-16260: `canWorkerTakeWork`, not a bare non-offline check — an unhealthy worker is alive
    // but cannot run anything, and counting it here would ungate Replace Person on a host whose
    // GPU failed its startup probe. Keeps this in step with the server's
    // `person_readiness_from_workers`, which the comment above promises it mirrors.
    const live = workers.filter(canWorkerTakeWork);
    const ready = (capability) => live.some((worker) => (worker.capabilities ?? []).includes(capability));
    return {
      detect: { capability: "person_detect", ready: ready("person_detect") },
      track: { capability: "person_track", ready: ready("person_track") },
      segment: { capability: "person_segment", ready: ready("person_segment") },
      replace: { capability: "person_replace", ready: ready("person_replace") },
      detectPreview: { capability: "person_detect_preview", ready: ready("person_detect_preview") },
      trackPreview: { capability: "person_track_preview", ready: ready("person_track_preview") },
    };
  }, [workers]);
  const gpuOptions = useMemo(() => {
    const ids = visibleWorkers.filter(isSelectableGpuWorker).map((worker) => worker.gpuId);
    return ["auto", ...Array.from(new Set(ids))];
  }, [visibleWorkers]);
  const mediaAssets = useMemo(() => selectEditorMediaAssets(assets), [assets]);

  useEffect(() => {
    activeViewRef.current = activeView;
  }, [activeView]);

  useEffect(() => {
    if (activeView !== "Help") pageBeforeHelpRef.current.advancedView = activeView;
    if (simpleActiveScreen !== "help") pageBeforeHelpRef.current.simpleScreen = simpleActiveScreen;
  }, [activeView, simpleActiveScreen]);

  useEffect(() => {
    // Help is never the page a launch returns to (SW-7491): it would open with no way back and
    // ahead of a first-run screen. The page Help was opened from stays the persisted one.
    if (!navigationHydrated || activeView === "Help") return;
    persistNavigationPreferences({ activeView });
  }, [activeView, navigationHydrated]);

  // Passive effects run after React commits the state batch from refreshData.
  // Keep this before the active-project effect so the marks reflect the commit
  // order that unlocks the project-scoped catalog request below.
  useEffect(() => {
    if (projectsLoaded) {
      recordStartupMark("projects-committed");
    }
  }, [projectsLoaded, projects]);

  useEffect(() => {
    activeProjectRef.current = activeProject;
    if (activeProject) {
      recordStartupMark("active-project-selected");
    }
  }, [activeProject]);

  useEffect(() => {
    localGenerationJobIdsRef.current = localGenerationJobIds;
  }, [localGenerationJobIds]);

  // Seed the theme from the server on launch (the durable copy; localStorage is
  // only an instant-paint cache). Each toggle persists itself via changeTheme,
  // so there's no save effect to race with this read.
  //
  // This READ is the one credential-less ui-preferences call, deliberately: it runs before
  // the access gate has a token, and the server keeps the GET public precisely so the theme
  // can paint pre-auth without a flash. Only the disk-writing PUT is gated (sc-8869,
  // F-067), which is why the writes go through `putUiPreferences` instead (sc-15136).
  // Both reads have to settle before the last view is restored and the studio writers start: the
  // view can mount a studio, which must find the private read's seed already in its cache.
  const settlePreferenceRead = useCallback((read) => {
    const reads = preferenceReadsRef.current;
    reads[read] = true;
    if (!reads.public || !reads.private) return;
    const view = reads.view;
    reads.view = null;
    // A help address in the bar (SW-7492) wins over the remembered page, and Help is never restored.
    if (
      view !== "Help" &&
      !readHelpAddress(window.location.hash) &&
      navSections.some((section) => section.items.some((item) => item.id === view && !item.opens))
    ) {
      setActiveView(view);
    }
    setNavigationHydrated(true);
  }, []);

  useEffect(() => {
    let cancelled = false;
    systemApi.uiPreferences("")
      .then((prefs) => {
        if (cancelled) {
          return;
        }
        if (prefs?.theme === "dark" || prefs?.theme === "light") {
          setTheme(prefs.theme);
        }
        if (isAccentId(prefs?.accent)) {
          setAccent(prefs.accent);
        }
        // A late launch read must not undo a sidebar toggle made in this session.
        if (typeof prefs?.sidebarCollapsed === "boolean" && !sidebarChanged.current) {
          setSidebarCollapsed(prefs.sidebarCollapsed);
        }
        // "Use Simple UI by default" is seeded from the durable copy; a session
        // override from the mode switch still wins over it.
        if (typeof prefs?.simpleUi === "boolean") {
          setSimpleUiDefault(prefs.simpleUi);
          writeStoredSimpleDefault(prefs.simpleUi);
        }
        // Re-prime the default-generation-quality cache from the durable server copy (sc-10728).
        // It isn't React state here — the studio reads it fresh from localStorage via
        // readDefaultGenerationQuality() — so seeding the cache is all that's needed for it to
        // survive a desktop relaunch (the GET always resolves a concrete tier). writeDefault…
        // normalizes, so an absent/legacy value lands on q8. No PUT: this is a read-only seed.
        if (prefs?.defaultGenerationQuality) {
          writeDefaultGenerationQuality(prefs.defaultGenerationQuality);
        }
        // SW-7208: the MiniMax-H3-Image expander's saved model, for the same reason.
        seedH3ExpanderModelFromServer(prefs?.h3ImageExpanderModel);
        // The embedded-workflow preference and its disclosure flag (sc-15953). Both ABSENT
        // states are meaningful and both are the permissive one: absent embedding means ON (the
        // worker's own reader agrees), and an absent notice flag means the user has never been
        // told — which is exactly the state an install upgrading into this build is in, so the
        // disclosure fires once for them rather than only for fresh installs.
        // A choice may finish while this launch GET is still in flight. Once `seen` has moved
        // true locally, an older response must not roll either half of that atomic choice back.
        if (
          !workflowEmbedRef.current.seen &&
          typeof prefs?.embedWorkflowInImages === "boolean"
        ) {
          setEmbedWorkflow(prefs.embedWorkflowInImages);
          writeEmbedWorkflowInImages(prefs.embedWorkflowInImages);
        }
        if (
          !workflowEmbedRef.current.seen &&
          typeof prefs?.workflowEmbedNoticeSeen === "boolean"
        ) {
          setWorkflowEmbedNoticeSeen(prefs.workflowEmbedNoticeSeen);
          writeWorkflowEmbedNoticeSeen(prefs.workflowEmbedNoticeSeen);
          if (prefs.workflowEmbedNoticeSeen) {
            workflowEmbedRef.current.seen = true;
            setWorkflowEmbedNoticeOpen(false);
            settlePendingWorkflowGeneration(true);
          }
        }
        // Restored once the private read has seeded the studios too (see `settlePreferenceRead`).
        preferenceReadsRef.current.view = prefs?.activeView;
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) {
          // Only now may the disclosure fire: before this, `seen` is whatever localStorage said,
          // which on the desktop shell is a fresh empty store every launch.
          workflowEmbedRef.current.hydrated = true;
          for (const resolve of workflowEmbedHydrationWaitersRef.current.splice(0)) {
            resolve();
          }
          settlePreferenceRead("public");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [setAccent, setTheme, settlePendingWorkflowGeneration, settlePreferenceRead]);

  // The preferences that carry user content (studio prompts, tier picks by model, Prompt Builder
  // drafts), read with the token once the gate lets this client in, never from the public read
  // above. A no-token install and the loopback-trusted desktop pass without one. Each seed re-primes
  // a localStorage cache the desktop shell's per-launch origin wipes on every relaunch.
  useEffect(() => {
    if (!authenticated) return undefined;
    let cancelled = false;
    systemApi.privateUiPreferences(token)
      .then((prefs) => {
        if (cancelled) return;
        // Epic 10721 R1: a tier picked for a model in a previous session.
        seedLastTiersFromServer(prefs?.perModelTier);
        // The Simple studios' settings; SimpleShell reads them once `navigationHydrated` is set.
        seedSimpleStudiosFromServer(prefs?.simpleStudio);
        // The advanced studios' equivalent (sc-15425), seeded before the last view is restored
        // (`settlePreferenceRead`), because a studio reads `loadStudioSettings` synchronously at
        // mount. A studio the user opened BEFORE this landed is remounted to re-read the cache, but
        // only when something was restored, so the common case (nothing stored yet) keeps what
        // they typed meanwhile.
        if (seedStudioSettingsFromServer(prefs?.advancedStudio) > 0) {
          setStudioRestoreEpoch((epoch) => epoch + 1);
        }
        // SW-7477: the Prompt Builder's last build per target studio.
        import("./promptBuilderSessionStore.js").then((store) => cancelled || store.seedPromptBuilderSessionsFromServer(prefs?.promptBuilderSessions), () => {});
      })
      .catch((error) => {
        if (cancelled) return;
        if (isSettingsRefusal(error)) setStudioSettingsRefusal(error);
        else if (error instanceof UpgradeError) setError(`Saved studio settings could not be restored: ${error.message}`);
        // A refused read means this client's credential lapsed: the gate re-locks and this effect
        // runs again after sign-in. Until then the studio copies stay unknown, so no writer runs.
        if (error?.status === 401) throw error;
      })
      .then(() => {
        if (!cancelled) settlePreferenceRead("private");
      }, () => {});
    return () => {
      cancelled = true;
    };
  }, [authenticated, token, setError, settlePreferenceRead]);

  const refreshHealth = useCallback(() => {
    healthRequestRef.current?.abort();
    const controller = new AbortController();
    healthRequestRef.current = controller;
    return systemApi.health("", { signal: controller.signal })
      .then((nextHealth) => {
        if (healthRequestRef.current === controller) {
          setServerValidatorVersion(nextHealth.optionsValidatorSchemaVersion);
          setHealth(nextHealth);
        }
      })
      .catch((err) => {
        if (!isAbortError(err) && healthRequestRef.current === controller) {
          setHealth(null);
          setError(err.message);
        }
      });
  }, [setError]);

  useEffect(() => {
    refreshHealth();
    // The /api/v1/access probe (+ accessResolved release) lives in useAccessGate now (sc-9750).
    return () => healthRequestRef.current?.abort();
  }, [refreshHealth]);

  useEffect(() => {
    if (!isDesktopShell) {
      return;
    }
    tauriInvoke("get_storage_setup")
      .then((setup) => {
        setSetupCompleted(Boolean(setup?.setupCompleted));
        if (setup?.gpuSetupError) pushNotice("gpu-setup", setup.gpuSetupError);
      })
      // Never block the app on a storage-state read failure; fall through to the studio.
      .catch(() => setSetupCompleted(true));
  }, [pushNotice]);

  useWebView2RepaintPump();

  const { refreshAssets, hydrateLaunchDomains, assetCatalogComplete, context: shellHydrationContext } = useShellHydration({
    residentDomains, jobsRef, loadedAssets, ready, token, activeProject, setAssets, setLoadedAssetsProjectId, setAssetLoadState, setCharacters, setSavedVoices, setPersonTracks, setTimelines, setTimelinesProjectId, setPresets, setPromptBatches, setLoras, setTrainingDatasets, setTrainingDatasetsProjectId, setTrainingDatasetsError, setSelectedTimelineId, setActiveTimeline, setMacCapabilitiesAuthoritative, setMacCapabilitiesLoading, setMacCapabilities, setMacCapabilitiesError, setDomainError, setProjects, setActiveProject, setProjectsLoaded, setJobs, setQueueSummary, setWorkers, refreshModels, domainErrors, setTrainingTargets, setTrainingTargetsError, setTrainingPresets, setTrainingPresetsError, activeProjectRef, loadedAssetsProjectId, setSelectedAssetId, refreshLoras, setupCompleted, authenticated, uiMode, simpleActiveScreen, activeView, refreshCharacters, refreshSavedVoices, refreshPresets, refreshPromptBatches, refreshTrainingDatasets, refreshPersonTracks, refreshTimelines, projectsLoaded, activeAssetLoadState, hasLibraryConsumerAsset
  });
  // sc-11231 (F-037): useJobEvents captures whichever callback existed at subscribe time
  // (its SSE effect deps are only [access.authRequired, ready, token]), so this MUST have a
  // stable identity — else the live stream keeps calling a stale closure. It reads no props
  // directly, only the two live refs (kept in sync by the effects above), so an empty-dep
  // useCallback is both stable and always current — the `stableRefreshData` ref-delegation
  // pattern used elsewhere in this file, expressed inline here since the whole body is refs.
  const hasVisibleLocalFailure = useCallback((job) => {
    return hasVisibleLocalFailureForView(
      activeViewRef.current,
      localGenerationJobIdsRef.current,
      job,
    );
  }, []);

  // Live job/worker/queue SSE stream, extracted to a hook (sc-9750). The handlers reach
  // back into App state through the identity-stable setters/refs/callbacks passed here;
  // the hook re-subscribes only on [access.authRequired, ready, token] (see useJobEvents).
  useJobEvents({
    access,
    ready,
    token,
    jobsRef,
    setJobs,
    setWorkers,
    setQueueSummary,
    setLatestGenerationSetId,
    setError,
    pushNotice,
    dismissNoticeKind,
    generatedAssetRefreshesRef,
    refreshAssets,
    refreshModels,
    refreshModelAndLoras,
    refreshPersonTracks,
    activeProjectRef,
    enqueueTimelineGenerationApply,
    hasVisibleLocalFailure,
    refreshHealth,
  });

  // Survivor sweep for orphaned Image-Editor scratch ops (sc-8850). Runs on every `jobs`
  // change (SSE ticks, initial load, etc.): purges the scratch + result assets of any
  // tracked editor AI-op whose job has terminated and whose editor is no longer claiming
  // it (unmounted mid-job). The editor's own in-component watcher handles the mounted
  // case and releases its claim; this catches everything the unmounted editor left behind.
  useEffect(() => {
    jobsRef.current = jobs;
    editorScratchRegistry.sweep(jobs);
    const retainedIds = new Set(jobs.map((job) => job.id));
    for (const id of generatedAssetRefreshesRef.current.keys()) {
      if (!retainedIds.has(id)) generatedAssetRefreshesRef.current.delete(id);
    }
  }, [jobs, editorScratchRegistry]);

  // saveToken / lockRemote (the remote-browser login + lock affordances, epic 4484
  // story 7) live in useAccessGate now (sc-9750) and are destructured above.

  async function completeSetupWizard() {
    try {
      await tauriInvoke("complete_setup");
    } catch {
      // Persisting the marker failed; still dismiss the wizard so the user isn't
      // trapped. Worst case it re-appears next launch.
    }
    setSetupCompleted(true);
  }

  async function createProject(name) {
    const trimmed = String(name ?? "").trim();
    if (!trimmed) {
      return null;
    }
    try {
      const created = await projectsApi.projects(token, {
        method: "POST",
        body: JSON.stringify({ name: trimmed }),
      });
      setProjects((items) => [created, ...items.filter((item) => item.id !== created.id)]);
      // Switching to the new workspace resets project-owned screens — including a Data Sets draft.
      // Route through the guard so a dirty draft prompts (consistent with picking an EXISTING
      // project) instead of silently wiping it (sc-11970). On cancel: stay on the current
      // project + view, draft intact; the created workspace remains in the list to open later.
      const switched = await requestProjectSwitch(created);
      if (switched) {
        setActiveView("Image");
      }
      setError("");
      return created;
    } catch (err) {
      setError(err.message);
      return null;
    }
  }

  const { context: promptRunnersContext } = usePromptRunners({
    token
  });

  const rememberLocalGenerationJob = useCallback((kind, job) => {
    if (!job?.id) {
      return;
    }
    setLocalGenerationJobIds((current) => ({
      ...current,
      // Remember every submitted run (newest first, capped) so running and queued
      // runs stack in the studio instead of the latest run evicting the previous one.
      [kind]: [job.id, ...current[kind].filter((id) => id !== job.id)].slice(0, localJobStackLimit),
    }));
  }, []);

  const { sendAssetToImageEdit, sendAssetToImageEditor, launchImageRecipe, sendAssetRecipeToStudio, sendAssetRecipeToQueue, context: sendToStudioContext } = useSendToStudio({
    requestPageExit,
    setSelectedAssetId, setStudioLaunch, setActiveView, imageModels, setEditorLaunch, uiMode, uiModeLocked, setUiModeOverride, activeProjectRef, stableHydrateLaunchDomains: hydrateLaunchDomains, closePreview, token, requestedGpu, models, assets, confirmWorkflowEmbeddingBeforeGeneration, setJobs
  });

  const { updateAssetStatus, deletePreviewAsset, previewAssetInDirection, purgePreviewAsset, importAsset, context: assetActionsContext } = useAssetActions({
    token, setAssets, setError, refreshCharacters, setSelectedAssetId, previewNavigation, previewDirectionRef, setPreviewAsset, closePreview, purgeAssetRef, activeProject, activeProjectRef
  });

  // Drop a shared image anywhere → "Workflow found" → prefill Image Studio (sc-15951).
  //
  // The guard below is the unchanged issue-#1308 fallback: it swallows any drag no in-app
  // dropzone claimed so the webview cannot navigate to the file. The only addition is that an
  // unclaimed drop of exactly one file is now also offered to the inspector, on that SAME
  // "nothing else claimed it" branch — the five real dropzones (AssetPicker, the Image Editor
  // canvas, DatasetAddDialog, DocumentStudio, PoseLibraryScreen) each preventDefault() as the
  // event bubbles through them, so their drops never reach either behaviour.
  //
  // The envelope kind selects Image or Video; both use the studio's ordinary recipe injection.
  // `importAsset` is the ordinary upload path, which is what records `extra.importedWorkflow`
  // on the asset (sc-15949).
  // The images the panel's input pickers may offer (sc-15952). The same filter Image Studio's own
  // source/reference pickers use (`editImageAssets`), because a pick made here has to be selectable
  // there — offering a trashed asset would seed a control whose list does not contain it.
  const workflowInputAssets = useMemo(
    () =>
      assets.filter(
        (asset) =>
          (asset.type === "image" || asset.type === "frame" || asset.type === "tensor") &&
          asset.projectId === activeProject?.id &&
          !asset.status?.trashed &&
          !asset.status?.rejected,
      ),
    [assets, activeProject?.id],
  );
  // What this install has ON DISK, as one string (sc-15952).
  //
  // The signal behind "install a missing model, and the open panel re-resolves without a reload".
  // A completed `model_download` / `lora_download` makes `useJobEvents` refetch both catalogs, and
  // this changes only when an install STATE does — so a routine catalog refetch that changed
  // nothing does not send the panel back to the API, while a finished download always does.
  const catalogRevision = useMemo(
    () =>
      [
        ...models.map((model) => `m:${model.id}:${model.installState}`),
        ...models.flatMap((model) => Object.entries(model.conditionalPurposes ?? {}).map(([purpose, state]) => `c:${model.id}:${purpose}:${state.installState}:${Boolean(state.blocked)}`)),
        ...loras.map((lora) => `l:${lora.id}:${lora.scope ?? ""}:${lora.installState}`),
      ].join("|"),
    [models, loras],
  );
  // The downloads that FAILED (sc-15952). `catalogRevision` above deliberately cannot carry these:
  // a failed download changes no install state, so the string it produces is identical to the one
  // before the user pressed the button — which is exactly why the panel's "Queued" flag had no way
  // back and its retry button stayed disabled forever. This is the other half of the same job
  // stream, one hop away through the list `useJobEvents` already maintains.
  const failedInstallJobIds = useMemo(
    () =>
      jobs
        .filter(
          (job) =>
            (job.type === "model_download" || job.type === "lora_download") &&
            // "canceled" and "interrupted" are failures for this purpose too: no catalog change,
            // and the user's next move is the same. Only "completed" leaves the flag latched, and
            // that one re-resolves through `catalogRevision` instead.
            terminalStatuses.has(job.status) &&
            job.status !== "completed",
        )
        .map((job) => job.id),
    [jobs],
  );
  // The offer's controller (`useWorkflowDrop`) and its panel load on the first drop or asset
  // request (see useWorkflowDropRequests.js); these are that hook's options, unchanged.
  const workflowDropOptions = {
    // Inspecting needs a live, authenticated API. Before the gate opens every request 401s, and
    // a drop on the login screen has nothing to prefill anyway.
    enabled: gateStatus === "open",
    projectId: activeProject?.id ?? null,
    token,
    importAsset,
    launchRecipe: launchImageRecipe,
    // The list the studio's own picker is built from, so a substitute chosen in the panel cannot be
    // a row the picker would drop on the next render (sc-15952).
    models: imageModels,
    assets,
    // The whole catalog, so an install requirement resolves to its real entry — including a VIDEO
    // model, which `imageModels` filters out — before the download starts (sc-17227).
    catalogModels: models,
    // The LoRA catalog, for the same reason: `createLoraDownloadJob` gates on the row's
    // server-stamped `licenseAcknowledgmentModelId`, which a `{ id }` stub does not carry
    // (sc-17227).
    catalogLoras: loras,
    macCapabilities,
    catalogRevision,
    failedInstallJobIds,
    installModel: createModelDownloadJob,
    installLora: createLoraDownloadJob,
  };
  const workflowDrop = useWorkflowDropRequests({
    enabled: workflowDropOptions.enabled,
    projectId: workflowDropOptions.projectId,
  });
  // The viewer's "Use this recipe" for an IMPORTED asset. The preview closes first, the way the
  // recorded-recipe path does — the offer is a modal of its own, and stacking it over the viewer
  // would trap focus between two dialogs.
  const offerAssetWorkflow = workflowDrop.offerAssetWorkflow;
  const useImportedAssetRecipe = useCallback(
    (asset) => {
      closePreview();
      offerAssetWorkflow(asset);
    },
    // Depends on the CALLBACK, not the hook's return object, which is a fresh literal every render
    // — an unstable prop here would defeat `FullscreenPreview`'s `React.memo` on every App render.
    [closePreview, offerAssetWorkflow],
  );
  useDropNavigationGuard({ onUnclaimedFileDrop: workflowDrop.handleDroppedFile });
  // The drop guard runs in both shells, so the offer it opens must render in both; `Modal` portals
  // to <body>, so the panel does not have to sit inside whichever shell is on screen. Every return
  // below — the access gate's and the settings refusal's included — renders this host first, through
  // `withWorkflowDropHost`, so the controller keeps its offer and any launch in flight when the shell
  // flips or the gate closes, as it did when the hook ran in App. The panel shows only with a shell,
  // and so does the notice that the host failed to load, whose Try again loads it for the same request.
  const WorkflowDropHost = workflowDrop.Host;
  const workflowDropVisible = gateStatus === "open" && !studioSettingsRefusal;
  const workflowDropHost = WorkflowDropHost ? (
    <WorkflowDropHost
      canImport={Boolean(activeProject)}
      options={workflowDropOptions}
      panelAssets={workflowInputAssets}
      request={workflowDrop.request}
      visible={workflowDropVisible}
    />
  ) : workflowDrop.loadFailed && workflowDropVisible ? (
    <InteractionLoadError label="Workflow details" onRetry={workflowDrop.retryLoad} />
  ) : null;
  const withWorkflowDropHost = (content) => (
    <>
      {workflowDropHost}
      {content}
    </>
  );

  // The pending generation's workflow-embedding question, rendered in both shells.
  const workflowEmbedNotice = workflowEmbedNoticeOpen ? (
    <WorkflowEmbedDecisionModal
      error={workflowEmbedDecisionError}
      onChoose={chooseWorkflowEmbedding}
      onOpenSettings={openWorkflowSharingSettings}
      saving={workflowEmbedDecisionSaving}
    />
  ) : null;

  const appUpdate = useAppUpdate(token, authenticated);


  const titleInfo = viewTitles[activeView] ?? { title: activeView, blurb: "" };
  // Activity dots only — counts live in the topbar so nav button textContent stays clean.
  // The Editor dot means editor work is IN FLIGHT (export / frame extract / timeline-
  // initiated generation). It used to be `timelines.length > 0`, which lit permanently
  // once a project had a single saved timeline and so never signalled activity at all.
  const activeIndicators = {
    Editor: jobs.some((job) => !terminalStatuses.has(job.status) && isEditorJob(job)),
    Queue: queueCounts.active > 0,
  };
  // First-run gate: until at least one workspace exists, replace the studio area
  // with a create prompt so navigation never lands on dead, project-scoped controls.
  const needsFirstProject =
    authenticated &&
    projectsLoaded &&
    projects.length === 0 &&
    activeView !== "DatasetCatalogs";
  // Desktop first-run wizard (sc-1473): supersedes the project gate while the
  // completion marker is unset. `null` means we're still reading the marker on
  // desktop — hold the studio/gate back briefly to avoid a flash.
  const catalogBypassesProjectSetup = activeView === "DatasetCatalogs";
  const setupGateLoading =
    isDesktopShell && setupCompleted === null && !catalogBypassesProjectSetup;
  const showSetupWizard =
    isDesktopShell &&
    setupCompleted === false &&
    authenticated &&
    !catalogBypassesProjectSetup;
  // The Simple shell replaces the workspace only once the app is actually usable. The
  // first-run flows — the desktop setup wizard and the "create your first workspace"
  // gate — stay on the existing shell that owns them, so Simple never renders studios
  // whose Generate could only fail. Once past them the switch is live, and the Settings
  // toggle + the sidebar switch both reach it. (The remote-access gate used to be a
  // clause here too; it now short-circuits BOTH shells from the early return below.)
  const shellGated = showSetupWizard || setupGateLoading || needsFirstProject;
  const showSimpleShell = uiMode === SIMPLE_MODE && !shellGated;
  // Help is the page on screen in the shell being rendered.
  const helpShown = showSimpleShell ? simpleActiveScreen === "help" : activeView === "Help";
  // A Sharing request is answered by the Settings page it opens, so it ends when that page goes:
  // a later visit, Back from Help included, opens Settings as usual (SW-7510).
  const settingsShown = showSimpleShell ? simpleActiveScreen === "settings" : activeView === "Settings";
  useEffect(() => { if (!settingsShown) setSettingsSharingFocusRequest(0); }, [settingsShown]);
  // The sub-view reports of both shells, and the sub-views of the page Help opened over (enterHelp).
  // They stay while Help and then that page show, since parts of a page may mount after it does;
  // each is used once (useRestoredSubView), and all are dropped when another page shows.
  const helpSubViews = useMemo(() => ({ reports: new Set(), returning: { current: null } }), []);
  const shownScreen = `${showSimpleShell ? SIMPLE_MODE : ADVANCED_MODE}:${showSimpleShell ? simpleActiveScreen : activeView}`;
  useEffect(() => {
    if (!helpShown && helpSubViews.returning.current?.screen !== shownScreen) helpSubViews.returning.current = null;
  }, [helpShown, shownScreen, helpSubViews]);
  // Help stays open when the window crosses the phone width and the other shell takes over (E15),
  // however Help was opened. Each shell keeps its own page, so the shell taking over shows Help
  // instead of its last page, at the same topic and section (the help state is App's). This is
  // adjusted while rendering, so no commit shows that page in between and the address and its
  // history stay as they were. An explicit switch (the sidebar's Simple / Advanced, a Simple
  // control opening an Advanced page) shows that shell's own page, as before.
  const renderedShell = showSimpleShell ? SIMPLE_MODE : ADVANCED_MODE;
  const [lastShell, setLastShell] = useState({ shell: renderedShell, locked: uiModeLocked, help: helpShown });
  if (lastShell.shell !== renderedShell || lastShell.locked !== uiModeLocked || lastShell.help !== helpShown) {
    const carry = lastShell.help && !helpShown && lastShell.shell !== renderedShell && lastShell.locked !== uiModeLocked;
    if (carry && showSimpleShell) setSimpleActiveScreen("help");
    else if (carry) setActiveView("Help");
    setLastShell({ shell: renderedShell, locked: uiModeLocked, help: helpShown || carry });
  }

  // The unavailable-model-library prompt and its post-relocation restart disclosure (sc-19709).
  // Built once and rendered in BOTH shells for the same reason the workflow offer is: the handler
  // that opens them is registered at App level and therefore fires in both, so a Simple-UI user
  // whose library is disconnected would otherwise have their submission swallowed by a dialog that
  // was never mounted — a silently dead Generate button. Both portal to <body>, so neither
  // disturbs the shell it renders in.
  // The restart note is the one App-level dialog Help does not close: its "Restart now" is the
  // choice the user opened Help to read about, so it is hidden while Help is shown and comes
  // back with the page ("Back to ..."). Every other App-level dialog closes in `enterHelp`.
  const modelLibraryOverlays = (
    <>
      {["blocked", "retrying", "relocating", "confirmingReplacement"].includes(
        modelLibraryState?.status,
      ) ? (
        <ModelLibraryDialog
          autoProbePaused={modelLibraryPickerOpen}
          canRelocate={isDesktopShell}
          onCancel={modelLibraryGate.cancel}
          onCancelReplacement={modelLibraryGate.cancelReplacement}
          onConfirmReplacement={confirmModelLibraryReplacement}
          onRelocate={chooseModelLibraryLocation}
          onUseCurrentLibrary={useCurrentModelLibrary}
          onRetry={modelLibraryGate.retry}
          state={modelLibraryState}
        />
      ) : null}
      {modelLibraryRelocation && !helpShown ? (
        <ModelLibraryRestartDialog
          canRestart={isDesktopShell}
          onLater={() => setModelLibraryRelocation(null)}
          // The rejection is RE-THROWN after the notice: the dialog needs it to leave its restarting
          // state, or a restart that never launched would leave the disclosure permanently stuck on
          // "Restarting SceneWorks…" with both buttons disabled, for this and every later relocation.
          onRestart={() =>
            tauriInvoke("restart_app").catch((error) => {
              pushNotice("general", `SceneWorks could not restart: ${String(error)}`);
              throw error;
            })
          }
          relocation={modelLibraryRelocation}
          runningJobCount={runningJobCount}
        />
      ) : null}
    </>
  );

  // SW-7472 / SW-7473: the shell that can host the builder right now — "advanced", "simple", or
  // null while neither is on screen (access gate, settings refusal). A launch renders only in the
  // shell it was opened from, and whenever that shell stops being the rendered one (gate lock,
  // settings refusal, a switch to the other shell) the launch is dropped, owned or not, so a builder
  // never reappears later with a return aimed at something that has since remounted. The
  // main-navigation picker follows the same rule.
  const promptBuilderHostShell = gateStatus === "open" && !studioSettingsRefusal
    ? (showSimpleShell ? "simple" : "advanced")
    : null;
  promptBuilderHostShellRef.current = promptBuilderHostShell;
  useEffect(() => {
    setPromptBuilderLaunch((current) => (current && current.shell !== promptBuilderHostShell ? null : current));
    if (promptBuilderHostShell !== "advanced") setPromptBuilderPickerOpen(false);
  }, [promptBuilderHostShell]);
  const promptBuilderShown = promptBuilderLaunch && promptBuilderLaunch.shell === promptBuilderHostShell
    ? promptBuilderLaunch
    : null;

  // In-app help (SW-7491). The help icon names what fills the page area: a first-run screen
  // when one replaces the page, otherwise the active page. Help renders in place of the
  // first-run screens, and Back returns to `activeView`, which shows them again.
  const onHelp = activeView === "Help";
  const helpPage = onHelp ? "Help"
    : showSetupWizard ? HELP_GATE_PAGES.setup
      : needsFirstProject ? HELP_GATE_PAGES.firstWorkspace : activeView;
  const helpPageLabel = helpPage === HELP_GATE_PAGES.setup ? "Setup wizard"
    : helpPage === HELP_GATE_PAGES.firstWorkspace ? "Create your first workspace"
      : titleInfo.title;
  // Every way into Help (SW-7493): the help icon, HelpLink / InfoTip "Learn more", the sidebar's
  // Help item, back/forward onto a help address, and the Simple shell's own help actions. After
  // the page leave guard, App-level overlays close first, since Help replaces the page: the asset
  // preview, the workflow-embed question (its generation is declined, as its Settings link does),
  // a dropped workflow's offer, the model library prompt, and the Prompt Builder's studio picker
  // (the builder itself, with its save and load dialogs, closes with the page exit). The model
  // library restart note stays and is hidden while Help is shown (`helpShown`).
  // A library relocation in flight cannot be abandoned halfway, so Help does not open during one
  // (the dialog says so) and this returns false. `open` sets which topic Help shows.
  // Opened over a page (not over Help), the page's reported sub-views are kept for the way back
  // (E4): the page remounts after Help and reads its tab or mode from them (useRestoredSubView).
  const enterHelp = (open) => requestPageExit(() => {
    if (modelLibraryState?.status === "relocating") return false;
    if (!helpShown) helpSubViews.returning.current = { screen: shownScreen, reports: [...helpSubViews.reports], used: new Set() };
    closePreview();
    setWorkflowEmbedNoticeOpen(false);
    settlePendingWorkflowGeneration(false);
    workflowDrop.dismiss();
    modelLibraryGate.cancel();
    setPromptBuilderPickerOpen(false);
    open?.();
    if (showSimpleShell) setSimpleActiveScreen("help");
    else setActiveView("Help");
  });
  // The help icon (no target) and HelpLink / InfoTip "Learn more" (`{ topic, anchor }`) in the
  // Advanced shell. Help opened from Help keeps the existing way back. The sub-views the page
  // reported (useHelpSubView) go along for the Help screen to resolve.
  const helpActions = useHelpActions((target) => enterHelp(() => help.openFor(
    { mode: ADVANCED_MODE, page: helpPage, reports: [...helpActions.reports], ...target },
    onHelp ? help.origin : { mode: ADVANCED_MODE, page: activeView, label: helpPageLabel },
  )), helpSubViews);
  const openHelpHome = () => enterHelp(help.openHome);
  // Where "Back to ..." returns. Help opened in the Simple shell and carried here by a width change
  // returns to the Advanced page for the Simple screen it was opened from, or to the Library when
  // there is none.
  const advancedHelpOrigin = useMemo(() => {
    const origin = help.origin;
    if (!origin || origin.mode === ADVANCED_MODE) return origin;
    const mapped = PAGE_FOR_SIMPLE_SCREEN[origin.page];
    const page = mapped && mapped !== "Help" ? mapped : "Library";
    return { mode: ADVANCED_MODE, page, label: viewTitles[page]?.title ?? page };
  }, [help.origin]);
  const returnFromHelp = useCallback(() => {
    if (advancedHelpOrigin) navTo(advancedHelpOrigin.page);
  }, [advancedHelpOrigin, navTo]);
  // Back/forward onto a help address opens Help in whichever shell shows it (SW-7492); off one,
  // returns to the page shown before Help. The Help screen writes the address; a refused open
  // clears it.
  useHelpHistory(help.showTopic, {
    open: showSimpleShell ? simpleActiveScreen === "help" : onHelp,
    onOpen: enterHelp,
    onLeave: () => (showSimpleShell
      ? setSimpleActiveScreen(pageBeforeHelpRef.current.simpleScreen)
      : navTo(pageBeforeHelpRef.current.advancedView)),
  });

  // sc-1651 Phase B: shared primitives screens read via useAppContext() instead of
  // drilled props. Screens build any screen-specific wrappers from these (e.g. a
  // send-to-studio action with a mode). Grown one screen at a time as screens convert.
  // sc-4194: memoized so the provider value only changes identity when one of its
  // entries actually changes, instead of being a fresh ~120-key literal on every App
  // render (SSE job/worker/queue ticks re-render App continuously). The actions above
  // and the data-hook actions are useCallback-stable, so this holds across renders
  // that don't change data.
  //
  // sc-8855 (F-053): split into TWO memoized values behind two providers.
  //   - appLiveValue: the high-churn fields derived from the SSE-updated jobs/workers
  //     state (jobs/filteredJobs/*LocalJobs/visibleWorkers/workersById/personReadiness/
  //     gpuOptions). These change identity on nearly every tick.
  //   - appStaticValue: everything else (actions/catalogs/project/presets/characters/
  //     training/timelines/models). Its domains exclude jobs, workersById and
  //     other live values — that separation is the whole point:
  //     cold-only consumers reading via useAppStatic() no longer re-render on job ticks.
  // Owner-memoized domain values are composed without mirrored dependency lists.
  const appLiveValue = useAppDomainValue({
    backgroundImageBatch,
    backgroundVideoBatch,
    backgroundCharacterBatch,
    backgroundSimpleImageBatch,
    // Jobs / queue (high-churn — new identity per SSE tick)
    jobs,
    filteredJobs,
    imageLocalJobs,
    videoLocalJobs,
    audioLocalJobs,
    documentLocalJobs,
    // Workers / GPU (high-churn — new identity per worker SSE tick)
    visibleWorkers,
    workersById,
    personReadiness,
    gpuOptions,
  });

  const shellContext = useAppDomainValue({
    activeProject,
    heldCatalogDomains,
    holdCatalogDomains,
    mediaAssets,
    setPreviewAsset: openPreview,
    assets,
    assetsReady: Boolean(
      activeProject &&
      loadedAssetsProjectId === activeProject.id &&
      activeAssetLoadState.status === "ready"
    ),
    assetsLoading: activeAssetLoadState.status === "loading",
    // False while a Library-sliced catalog is being widened for this route (see useShellHydration).
    assetCatalogComplete,
    assetsError: activeAssetLoadState.error,
    selectedAsset,
    selectedAssetId,
    setSelectedAssetId,
    latestImageAssets,
    projectFilter,
    setProjectFilter,
    projects,
    confirmWorkflowEmbeddingBeforeGeneration,
    latestVideoAssets,
    recentImageAssets,
    recentVideoAssets,
    recentAudioAssets,
    studioLaunch,
    editorLaunch,
    rememberLocalGenerationJob,
    imageModels,
    videoModels,
    audioModels,
    macCapabilities,
    macCapabilitiesAuthoritative,
    macCapabilitiesError,
    macCapabilitiesLoading,
    requestedGpu,
    setRequestedGpu,
    token,
    authenticated,
    trainingPresets,
    trainingPresetsError,
    trainingTargets,
    trainingTargetsError,
    setActiveView: navTo,
    openPromptBuilder,
    openPromptBuilderForStudio,
    releasePromptBuilder,
    registerLeaveGuard,
    registerProjectSwitchGuard,
    trackEditorScratchOp,
    releaseEditorScratchOp,
    registerEditorScratchClaim,
    preferencesHydrated: navigationHydrated
  });
  const appStaticValue = useAppDomainValue({
    ...shellContext,
    ...charactersContext,
    ...presetsContext,
    ...savedVoicesContext,
    ...promptBatchesContext,
    ...trainingContext,
    ...modelsAndLorasContext,
    ...personTracksContext,
    ...timelinesContext,
    ...promptRunnersContext,
    ...assetActionsContext,
    ...sendToStudioContext,
    ...jobActionsContext,
    ...jobCreatorsContext,
    ...shellHydrationContext,
    ...themeAccentContext
  });

  // Remote-access blocker (sc-15102). Returned INSTEAD of either shell — no sidebar, no
  // topbar, no screens — so a remote browser that hasn't unlocked the host cannot walk
  // the nav tree through screens that are empty by design (every protected load is held
  // until `authenticated`). It replaces the `.auth-band` banner that used to render above
  // a fully live, fully empty shell. Placed after the providers' useMemos so the hook
  // order is identical whether or not the gate is up.
  if (gateStatus !== "open") {
    return withWorkflowDropHost(
      <AccessGate
        authError={authError}
        notices={notices}
        onForget={lockRemote}
        onSubmit={saveToken}
        passwordDraft={passwordDraft}
        setPasswordDraft={setPasswordDraft}
        status={gateStatus}
      />,
    );
  }

  // Simple UI (design handoff): an ALTERNATIVE shell rendered in place of the workspace
  // below. It mounts INSIDE the same two providers, so its screens read the identical
  // catalogs, job feed and actions — there is no second data layer, and switching back
  // to Advanced lands on the same live state.
  const workspaceSwitcher = (
    <ProjectSwitcher
      activeProject={activeProject}
      collapsed={sidebarCollapsed && !uiModeLocked}
      disabled={!authenticated}
      onCreate={createProject}
      onOpen={() => { if (sidebarCollapsed && !uiModeLocked) changeSidebarCollapsed(false); }}
      onSelect={selectProject}
      projects={projects}
    />
  );

  if (studioSettingsRefusal) return withWorkflowDropHost(<SettingsRefusal error={studioSettingsRefusal} />);

  if (showSimpleShell) {
    return withWorkflowDropHost(
      <AppStaticContext.Provider value={appStaticValue}>
        <AppLiveContext.Provider value={appLiveValue}>
          <SimpleShell
            // Flush the old workspace's draft and reset transient selections/overlays.
            key={activeProject?.id}
            appVersion={<AppVersion update={appUpdate} />}
            accent={accent}
            embedWorkflow={embedWorkflow}
            lockedToSimple={uiModeLocked}
            onAccentChange={changeAccent}
            onEmbedWorkflowChange={changeEmbedWorkflow}
            onModeChange={changeUiMode}
            onScreenChange={setSimpleActiveScreen}
            onSimpleDefaultChange={changeSimpleUiDefault}
            requestedScreen={simpleActiveScreen}
            help={help}
            settingsSharingFocusRequest={settingsSharingFocusRequest}
            /* The same flag that gates the durable `activeView` write: until the
               ui-preferences GET has landed, the Simple studios must neither restore from
               a possibly-empty cache nor write their catalog defaults over the stored copy. */
            preferencesHydrated={navigationHydrated}
            sidebarCollapsed={sidebarCollapsed}
            onSidebarCollapsedChange={changeSidebarCollapsed}
            simpleDefault={simpleUiDefault}
            workspaceSwitcher={workspaceSwitcher}
            /* App-level overlays render inside the Simple shell, so a help link in them opens
               Simple Help; opening Help closes them (SW-7493). SW-7473: so does a builder opened
               from this shell (a Simple studio or its navigation entry); the page exit that opens
               Help closes it, and the Simple shell's own confirm host answers its discard question. */
            onOpenHelp={enterHelp}
            helpSubViews={helpSubViews}
            overlays={(
              <>
                {workflowEmbedNotice}
                {modelLibraryOverlays}
                {promptBuilderShown ? (
                  <PromptBuilderScreen launch={promptBuilderShown} onClose={closePromptBuilder} />
                ) : null}
              </>
            )}
          />
        </AppLiveContext.Provider>
      </AppStaticContext.Provider>,
    );
  }

  return withWorkflowDropHost(
    <AppStaticContext.Provider value={appStaticValue}>
    <AppLiveContext.Provider value={appLiveValue}>
    <HelpActionsContext.Provider value={helpActions}>
    <main className={sidebarCollapsed ? "app sidebar-collapsed" : "app"}>
      <aside className="sidebar" aria-label="Primary">
        <button
          aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          aria-expanded={!sidebarCollapsed}
          className="icon-btn sidebar-toggle"
          onClick={() => changeSidebarCollapsed(!sidebarCollapsed)}
          title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          type="button"
        >
          <Icon.Sidebar collapsed={sidebarCollapsed} />
        </button>
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <Logo size={32} />
          </span>
          <div>
            <h1>Scene<span className="light">Works</span></h1>
            <p>Local creative studio</p>
          </div>
        </div>

        <div className="sidebar-scroll">
          {workspaceSwitcher}

          {navSections.map((section) => (
            <div className="sidebar-section" key={section.label}>
              <div className="sidebar-section-title">{section.label}</div>
              <nav className="nav-list">
                {section.items.map((item) => {
                  const IconComponent = item.icon;
                  const active = activeIndicators[item.id];
                  const label = item.label ?? item.id;
                  // SW-7473: an entry that opens a tool over the current page instead of a page.
                  const opensPromptBuilder = item.opens === "promptBuilder";
                  return (
                    <button
                      aria-label={label}
                      aria-current={!opensPromptBuilder && activeView === item.id ? "page" : undefined}
                      aria-haspopup={opensPromptBuilder ? "dialog" : undefined}
                      className={!opensPromptBuilder && activeView === item.id ? "nav-item active" : "nav-item"}
                      key={item.id}
                      onClick={
                        item.id === "Help"
                          ? openHelpHome
                          : () => (opensPromptBuilder ? setPromptBuilderPickerOpen(true) : navTo(item.id))
                      }
                      title={label}
                      type="button"
                    >
                      <IconComponent />
                      <span className="nav-label">{label}</span>
                      {active ? <span aria-hidden="true" className="nav-pulse" /> : null}
                    </button>
                  );
                })}
              </nav>
            </div>
          ))}

        </div>

        {/* Simple ⇄ Advanced switch (design handoff). The ONE addition this shell makes for
            the Simple UI; the same component renders in the Simple sidebar footer, so the
            control can never present differently between the two. */}
        <div className="sidebar-footer">
          <div className="sidebar-footer-details"><AppVersion update={appUpdate} /></div>
          {sidebarCollapsed ? (
            <button
              aria-label="Switch to Simple UI"
              className="icon-btn"
              onClick={() => changeUiMode(SIMPLE_MODE)}
              title="Switch to Simple UI"
              type="button"
            >
              <Icon.Sparkle />
            </button>
          ) : (
            <SimpleModeSwitch
              locked={uiModeLocked}
              mode={ADVANCED_MODE}
              onChange={changeUiMode}
            />
          )}
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div className="topbar-title">
            <h1>{titleInfo.title}</h1>
            <p>{titleInfo.blurb}</p>
          </div>
          <span className="topbar-spacer" />
          <div className="topbar-status">
            {/* Status collapses to one summary pill (UI-refinement 1d): API health · workers · GPU.
                Clicking through opens the Queue, where the per-worker/job detail lives. */}
            <button
              className={health?.status === "ok" ? "status-pill status-summary" : "status-pill status-summary warning"}
              onClick={() => navTo("Queue")}
              title="Workers and GPU activity — open the Queue for detail"
              type="button"
            >
              <StatusDot ok={health?.status === "ok"} />
              {health?.status === "ok" ? "Ready" : "API offline"}
              <span className="status-summary-sep">·</span>
              {visibleWorkers.length} worker{visibleWorkers.length === 1 ? "" : "s"}
              <span className="status-summary-sep">·</span>
              {gpuOptions.length > 1 ? `${gpuOptions.length - 1} GPU` : "GPU auto"}
              <Icon.ChevDown className="status-summary-caret" size={13} />
            </button>
            <button className="queue-chip" onClick={() => navTo("Queue")} type="button">
              Queue {queueCounts.active}
            </button>
          </div>
          <span className="topbar-divider" aria-hidden="true" />
          <AccentPicker accent={accent} onChange={changeAccent} />
          <button
            className="icon-btn"
            onClick={() => changeTheme(theme === "light" ? "dark" : "light")}
            title={theme === "light" ? "Switch to dark mode" : "Switch to light mode"}
            type="button"
          >
            {theme === "light" ? <Icon.Moon /> : <Icon.Sun />}
          </button>
          <button
            aria-label={`Help for ${helpPageLabel}`}
            className="icon-btn topbar-help"
            onClick={() => helpActions.open()}
            title={`Help for ${helpPageLabel}`}
            type="button"
          >
            <Icon.Help />
          </button>
          {/* Lock/forget the saved password (epic 4484 story 7) — only meaningful in a
              remote browser where a password was entered to unlock the host. */}
          {access.authRequired && !isDesktopShell && token ? (
            <button
              className="icon-btn"
              onClick={lockRemote}
              title="Lock — forget the saved password"
              type="button"
            >
              Lock
            </button>
          ) : null}
        </header>

        {/* Every notice is dismissible. Most kinds clear themselves (a retry succeeds, the
            next run completes), but a terminal one — a failed job's panic message — is
            pushed once and never re-pushed, so without an X it sat above every screen for
            the rest of the session. Dismissing removes only this kind; the same kind
            failing again re-raises it. */}
        {notices.map((notice) => {
          const isWarning = notice.kind === "memory-warning";
          return (
            <div
              className={isWarning ? "notice warning" : "notice error"}
              key={notice.kind}
              role={isWarning ? "status" : "alert"}
            >
              <span className="notice-message">{notice.message}</span>
              <button
                aria-label="Dismiss this message"
                className="notice-dismiss"
                onClick={() => dismissNoticeKind(notice.kind)}
                title="Dismiss"
                type="button"
              >
                <Icon.Close size={15} />
              </button>
            </div>
          );
        })}

        {workflowEmbedNotice}

        {onHelp ? <HelpScreen help={help} mode={ADVANCED_MODE} onBack={returnFromHelp} onOpenPage={navTo} origin={advancedHelpOrigin} /> : null}
        {/* A first-run screen stays mounted (hidden) while Help is open, so its step, typed
            name and started downloads survive Help -> Back (SW-7491). */}
        {showSetupWizard ? (
          <div className="first-run-host" hidden={onHelp}>
            <SetupWizard
              token={token}
              jobs={jobs}
              macCapabilities={macCapabilities}
              models={models}
              onComplete={completeSetupWizard}
              onCreateProject={createProject}
              onDownloadModel={createModelDownloadJob}
              onOpenQueue={() => navTo("Queue")}
            />
          </div>
        ) : setupGateLoading ? null : needsFirstProject ? (
          <div className="first-run-host" hidden={onHelp}>
            <FirstRunProjectGate disabled={!authenticated} onCreate={createProject} />
          </div>
        ) : (
          <>
        {/* Only the foreground top-level page is mounted. */}
        {activeView === "Library" ? <LibraryScreen /> : null}
        {activeView === "Queue" ? <QueueScreen /> : null}
        {activeView === "Models" ? <ModelManagerScreen /> : null}
        {authenticated && activeView === "DatasetCatalogs" ? <DatasetCatalogsScreen /> : null}
        {/* Accent + the Simple-mode default live in App state alongside the sidebar's mode
            switch (they are not on the app context), so Settings receives them as props —
            the same pair SimpleShell gets, writing through to the same ui-preferences store. */}
        {activeView === "Settings" ? (
          <SettingsScreen
            accent={accent}
            appUpdate={appUpdate}
            embedWorkflow={embedWorkflow}
            lockedToSimple={uiModeLocked}
            onAccentChange={changeAccent}
            onChangeModelLibrary={changeModelLibrary}
            onEmbedWorkflowChange={changeEmbedWorkflow}
            onSimpleDefaultChange={changeSimpleUiDefault}
            sharingFocusRequest={settingsSharingFocusRequest}
            simpleDefault={simpleUiDefault}
          />
        ) : null}
        {activeView === "Stats" ? <StatsScreen /> : null}
        {activeView === "Logs" ? <LogsScreen /> : null}
        {activeView === "Licenses" ? <LicensesScreen /> : null}

        {/* Creative pages unmount on navigation. Persisted controls restore on return;
            DOM, media, and page-owned requests are released. */}
        {activeView === "Image" ? (
            <ImageStudio key={`${activeProject?.id ?? "default"}:${studioRestoreEpoch}`} />
        ) : null}

        {activeView === "Video" ? (
            <VideoStudio key={`${activeProject?.id ?? "default"}:${studioRestoreEpoch}`} />
        ) : null}

        {activeView === "Audio" ? (
            <AudioStudio key={`${activeProject?.id ?? "default"}:${studioRestoreEpoch}`} />
        ) : null}

        {activeView === "Characters" ? (
            <CharacterStudio key={`${activeProject?.id ?? "default"}:${studioRestoreEpoch}`} />
        ) : null}

        {activeView === "Document" ? (
            <DocumentStudio key={activeProject?.id ?? "default"} />
        ) : null}

        {activeView === "Train" ? (
            <TrainingStudio />
        ) : null}

        {activeView === "LibraryDataSets" ? (
            <TrainingDataSetsLibrary />
        ) : null}

        {activeView === "Presets" ? (
            <PresetManagerScreen />
        ) : null}

        {activeView === "Poses" ? (
            <PoseLibraryScreen key={activeProject?.id ?? "default"} />
        ) : null}

        {activeView === "Keypoints" ? (
            <KeyPointLibraryScreen />
        ) : null}

        {activeView === "Editor" ? (
            <EditorScreen />
        ) : null}

        {activeView === "ImageEditor" ? (
            <ImageEditor key={activeProject?.id ?? "default"} />
        ) : null}
        {activeView === "VectorStudio" ? (
            <VectorStudio key={activeProject?.id ?? "default"} />
        ) : null}
          </>
        )}
      </section>

      {previewedAsset ? (
        <FullscreenPreview
          asset={previewedAsset}
          dataset={previewDataset}
          deleteAsset={deletePreviewAsset}
          nextAsset={previewNavigation.next}
          onClose={closePreview}
          onEditImage={sendAssetToImageEditor}
          onEditInStudio={sendAssetToImageEdit}
          onPreviewAsset={previewAssetInDirection}
          onRegenerate={sendAssetRecipeToQueue}
          onUseImportedRecipe={useImportedAssetRecipe}
          onUseRecipe={sendAssetRecipeToStudio}
          previousAsset={previewNavigation.previous}
          sourceAsset={previewSourceAsset}
          purgeAsset={purgePreviewAsset}
          updateAssetStatus={updateAssetStatus}
        />
      ) : null}

      {/* Desktop-safe confirm dialog host (sc-11968). Mounted once at the app root so
          appConfirm()/useConfirm() anywhere — including a leave-guard callback handed to
          navTo — resolve through a real React dialog instead of window.confirm (which
          silently no-ops in the Tauri WebView). Renders nothing until a confirm is asked. */}
      {/* SW-7472: the full-window Prompt Builder, above the whole shell (sidebar and header
          included). Its Modal portals to the document body before the confirm host's dialog
          does, so a discard confirmation still stacks on top of it. */}
      {promptBuilderShown ? (
        <PromptBuilderScreen launch={promptBuilderShown} onClose={closePromptBuilder} />
      ) : null}
      {promptBuilderPickerOpen ? (
        <PromptBuilderTargetPicker
          onChoose={(target) => {
            setPromptBuilderPickerOpen(false);
            openPromptBuilderForStudio(target);
          }}
          onClose={() => setPromptBuilderPickerOpen(false)}
          shell="advanced"
        />
      ) : null}

      <ConfirmHost />

      {/* The unavailable-model-library prompt and its post-relocation restart disclosure
          (sc-19709), built above and rendered in BOTH shells. Renders nothing while the gate is
          idle, which is every normal run. */}
      {modelLibraryOverlays}
    </main>
    </HelpActionsContext.Provider>
    </AppLiveContext.Provider>
    </AppStaticContext.Provider>,
  );
}
