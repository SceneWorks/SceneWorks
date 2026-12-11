import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { subscribeJobSubmitWarnings } from "../api/jobs.js";
import { Icon } from "../components/Icons.jsx";
import { Logo } from "../components/Logo.jsx";
import { ConfirmHost } from "../appConfirm.jsx";
import { findFoldedAssetById, foldUpscaledAssetVariants } from "../assetVariants.js";
import { useAppContext } from "../context/AppContext.js";
import { assetCanRenderAsAudio } from "../components/assetMedia.jsx";
import { lazyInteraction, lazyScreen } from "../components/LazyScreen.jsx";
import { terminalStatuses } from "../constants.js";
import { breakpointFor, contentMaxWidth } from "./breakpoint.js";
import { ADVANCED_MODE, SIMPLE_MODE } from "./uiMode.js";
import { useHelpNavigation } from "../help/useHelpNavigation.js";
import { HelpActionsContext, useHelpActions } from "../help/helpActions.js";
import { useContainerWidth } from "./useContainerWidth.js";
import { SimpleUiContext } from "./SimpleUiContext.js";
import {
  createStudioStateStore,
  loadSnapshotIntoStore,
  snapshotFromStore,
} from "./useStudioState.js";
import {
  readSimpleStudioSnapshot,
  writeSimpleStudioSnapshot,
} from "../simpleStudioStore.js";
import { UpgradeError } from "../requestUpgrade.js";
import { SimpleSheet, SimpleSheetOptions } from "./SimpleSheet.jsx";
import { PromptGuideSheet } from "./PromptGuideSheet.jsx";
import { SimplePreview } from "./SimplePreview.jsx";
import { SimpleModeSwitch } from "./SimpleModeSwitch.jsx";
import { SimpleImageStudio } from "./SimpleImageStudio.jsx";
import { SIMPLE_SCREEN_FOR_PAGE } from "../shellPages.js";
import { SimpleVideoStudio } from "./SimpleVideoStudio.jsx";
import { SimpleAudioStudio } from "./SimpleAudioStudio.jsx";
import { SimpleAssets } from "./SimpleAssets.jsx";
import { SimpleModelManager } from "./SimpleModelManager.jsx";
import { SimpleQueue } from "./SimpleQueue.jsx";
import { SimpleSettings } from "./SimpleSettings.jsx";
import "./simple.css";

// The Simple UI shell (design handoff "Simple UI for creative studios").
//
// One responsive layout with three container-measured bands: a phone gets a top bar with
// a hamburger and an overlay drawer, tablet/desktop get a persistent 244px sidebar and a
// centered content column (680px / 900px). The shell owns the four overlays every screen
// shares — the picker sheet, the prompt guide, the asset preview and the toast — and
// publishes them on SimpleUiContext so a screen never re-implements one.
//
// It renders INSIDE App's providers, so every screen reads the same live catalogs, job
// feed and actions the full workspace does. There is no parallel data layer.

// The bundled licence corpus (apps/desktop/licenses/manifest.json via data/bundledLicenses.js)
// is ~740 kB raw — the single largest module in the app. Simple reaches it from one Settings
// sub-screen, so it loads on demand instead of riding in every Simple session's static graph.
const SimpleLicenses = lazyScreen(
  () => import("./SimpleLicenses.jsx"),
  "SimpleLicenses",
  "Licenses",
);
// SW-7473: the navigation entry's target-studio picker (Image or Video here).
const PromptBuilderTargetPicker = lazyInteraction(
  () => import("../screens/promptBuilder/PromptBuilderTargetPicker.jsx"),
  "PromptBuilderTargetPicker",
  "Prompt Builder",
  { modal: true },
);

// In-app help (SW-7491): the same lazy Help screen the Advanced shell opens.
const HelpScreen = lazyScreen(
  () => import("../help/HelpScreen.jsx"),
  "HelpScreen",
  "Help",
);

export const SIMPLE_SCREENS = [
  {
    group: "Studios",
    items: [
      { id: "image", label: "Image", icon: Icon.Image, title: "Image Studio", sub: "Text & Edit" },
      { id: "video", label: "Video", icon: Icon.Video, title: "Video Studio", sub: "Text & Image to Video" },
      // SW-7473 (E5): opens the Prompt Builder over the current screen; `opens` marks an entry
      // that is not a screen.
      { id: "promptBuilder", label: "Prompt Builder", icon: Icon.Columns, opens: "promptBuilder" },
      { id: "audio", label: "Audio", icon: Icon.Audio, title: "Audio Studio", sub: "Music · Speech · SFX" },
      { id: "assets", label: "Assets", icon: Icon.Library, title: "Assets", sub: "Images, clips & audio" },
    ],
  },
  {
    group: "Manage",
    items: [
      { id: "models", label: "Model Manager", icon: Icon.Model, title: "Model Manager", sub: "Download & manage checkpoints" },
      { id: "queue", label: "Queue", icon: Icon.Queue, title: "Queue", sub: "Running & recent jobs" },
      { id: "settings", label: "Settings", icon: Icon.Sliders, title: "Settings", sub: "Appearance, generation & device" },
      { id: "help", label: "Help", icon: Icon.Help, title: "Help", sub: "How each screen works" },
      { id: "licenses", label: "Licenses", icon: Icon.Book, title: "Licenses", sub: "Software & model terms" },
    ],
  },
];

const SCREEN_BY_ID = new Map(
  SIMPLE_SCREENS.flatMap((group) => group.items).filter((item) => !item.opens).map((item) => [item.id, item]),
);

const TOAST_MS = 1900;
// How long the studios go quiet before their settings are written through to the durable
// store. Long enough that typing a prompt is one write, short enough that a hard quit a
// moment after the last keystroke still keeps it.
const PERSIST_DEBOUNCE_MS = 400;

export function SimpleShell({
  appVersion,
  accent,
  onAccentChange,
  embedWorkflow = true,
  onEmbedWorkflowChange,
  simpleDefault,
  onSimpleDefaultChange,
  onModeChange,
  onScreenChange,
  requestedScreen,
  settingsSharingFocusRequest,
  lockedToSimple,
  preferencesHydrated = true,
  sidebarCollapsed = false,
  onSidebarCollapsedChange,
  workspaceSwitcher,
  help: helpProp,
  onOpenHelp,
  helpSubViews = null,
  overlays = null,
}) {
  const {
    jobs = [],
    assets = [],
    deleteAsset,
    updateAssetStatus,
    setSelectedAssetId,
    setActiveView,
    sendAssetToVideo,
    activeProject,
    openPromptBuilderForStudio,
  } = useAppContext();
  const [promptBuilderPickerOpen, setPromptBuilderPickerOpen] = useState(false);

  // App passes its Help navigation state; a shell rendered on its own keeps a local one.
  const localHelp = useHelpNavigation();
  const help = helpProp ?? localHelp;

  const [rootRef, width] = useContainerWidth();
  const breakpoint = breakpointFor(width);
  const phone = breakpoint === "phone";
  const compactSidebar = sidebarCollapsed && !phone && !lockedToSimple;

  const [screen, setScreen] = useState(() => SCREEN_BY_ID.has(requestedScreen) ? requestedScreen : "image");
  const [drawer, setDrawer] = useState(false);
  const [sheet, setSheet] = useState(null);
  const [guideOpen, setGuideOpen] = useState(false);
  const [preview, setPreview] = useState(null);
  // Ids of the collection the preview was opened from (the grid the user tapped), so the viewer
  // can step through it. Ids, not assets: neighbours re-resolve from the live catalog.
  const [previewScopeIds, setPreviewScopeIds] = useState(null);
  // Which audio asset the Assets viewer holds (epic 14361 / sc-14366). It lives HERE, beside
  // `preview`, so the grid and the viewer agree on which clip is loaded — the grid rings the
  // loaded tile while the viewer IS that clip's play deck. Only the ID is shell state: the
  // transport itself lives in the viewer, so a `timeupdate` can't re-render every screen.
  const [loadedTakeId, setLoadedTakeId] = useState(null);
  const [audioAutoPlay, setAudioAutoPlay] = useState(false);
  const [toastText, setToastText] = useState(null);
  // The reference an asset preview hands to the Image Studio. Held here (not in the
  // studio) so "Use as reference" works from Assets, which is a different screen.
  const [referenceRequest, setReferenceRequest] = useState(null);
  // Failed runs the user has dismissed from a studio. Held HERE rather than in the studio
  // because the studios unmount on navigation — studio-local state would resurrect a
  // dismissed failure the moment the user came back to the tab. Session-scoped by design:
  // the Queue keeps the row permanently, so nothing is actually lost.
  const [dismissedJobIds, setDismissedJobIds] = useState(() => new Set());
  const dismissJob = useCallback((id) => {
    setDismissedJobIds((current) => new Set(current).add(id));
  }, []);
  const toastTimer = useRef(null);
  // The studios' own knobs (model, prompt, resolution, LoRA picks, …), kept alive across the
  // same unmount. A ref, not state: this is written on every keystroke and must never
  // re-render the shell. See useStudioState.js.
  const studioStateRef = useRef(null);
  if (studioStateRef.current === null) {
    studioStateRef.current = createStudioStateStore();
  }
  const workspaceId = activeProject?.id ?? null;
  // Bumped whenever a restored snapshot is loaded into the store; used as the studios' React
  // key so they REMOUNT and re-read it. `useStudioState` reads the store once at mount (any
  // other rule would fight the studio's own live state), so a remount is how a restore lands.
  const [studioEpoch, setStudioEpoch] = useState(0);
  const [studioSettingsError, setStudioSettingsError] = useState(null);
  const persistTimer = useRef(null);

  // Load this workspace's persisted studio settings, then let the studios write through.
  //
  // Gated on `preferencesHydrated` for the sc-11962 reason: until the ui-preferences GET has
  // landed, the localStorage cache may be empty (a relaunched desktop app has a NEW origin and
  // so an empty cache), the studios would seed themselves from catalog defaults, and writing
  // those through would overwrite the durable copy before it was ever read. So no restore and
  // no persistence happen until the durable copy has had its chance to arrive.
  useEffect(() => {
    if (!preferencesHydrated) {
      return undefined;
    }
    const store = studioStateRef.current;
    let refused = false;
    const refuse = (error, visible = true) => {
      if (!(error instanceof UpgradeError)) throw error;
      refused = true;
      store.persist = () => {};
      if (visible) setStudioSettingsError(`Saved Simple studio settings could not be read: ${error.message}. Changes in this project will not be saved until the snapshot is repaired.`);
    };
    let restored;
    try {
      restored = readSimpleStudioSnapshot(workspaceId);
      setStudioSettingsError(null);
    } catch (error) {
      refuse(error);
      return () => { clearTimeout(persistTimer.current); store.persist = () => {}; };
    }
    // Only replace the store — and only remount the studios — when there is something to
    // restore. The remount is what discards whatever the mounted studio currently holds, so
    // doing it unconditionally would throw away anything the user typed while the GET was in
    // flight. That window is a loopback round trip on the desktop but a real network hop on a
    // LAN deployment. With something stored, the stored value SHOULD win: it is the user's
    // earlier deliberate choice, and the alternative is a studio half on defaults.
    if (Object.keys(restored).length) {
      loadSnapshotIntoStore(store, restored);
      setStudioEpoch((epoch) => epoch + 1);
    }

    // Debounced: a prompt is typed, and one durable write per keystroke would hammer both
    // localStorage and the disk-writing PUT. The store's coalescing queue keeps the requests
    // ordered; this keeps them rare.
    const persist = (visible = true) => {
      if (refused) return;
      try {
        writeSimpleStudioSnapshot(workspaceId, snapshotFromStore(store));
      } catch (error) { refuse(error, visible); }
    };
    store.persist = () => {
      clearTimeout(persistTimer.current);
      persistTimer.current = setTimeout(() => persist(), PERSIST_DEBOUNCE_MS);
    };
    return () => {
      clearTimeout(persistTimer.current);
      store.persist = () => {};
      // Flush on the way out (workspace switch, or the shell unmounting on a switch to
      // Advanced) so the last few keystrokes aren't the ones that get dropped.
      persist(false);
    };
  }, [preferencesHydrated, workspaceId]);

  useEffect(() => () => clearTimeout(toastTimer.current), []);
  useEffect(() => {
    onScreenChange?.(screen);
  }, [onScreenChange, screen]);

  // Navigating closes the drawer and every open overlay (design: "Screen switch clears
  // any open sheet/preview").
  const goTo = useCallback((next) => {
    setScreen(next);
    setDrawer(false);
    setSheet(null);
    setPreview(null);
    setGuideOpen(false);
    // The Prompt Builder's studio picker too, so it never stays over the next screen (Help).
    setPromptBuilderPickerOpen(false);
  }, []);

  // A screen App asks for (browser Back/Forward onto or off a help address, a Settings link, a
  // builder's return) moves the same way, so nothing this shell opened stays over it.
  useEffect(() => {
    if (requestedScreen && SCREEN_BY_ID.has(requestedScreen)) goTo(requestedScreen);
  }, [goTo, requestedScreen]);

  // Opening an asset. An audio asset also becomes the loaded take, so the grid rings it and
  // the viewer opens on its deck; `play` (the tile's play button) starts it immediately.
  // `scope` is the list the caller rendered; omit it (prev/next navigation) to keep the current one.
  const openPreview = useCallback((asset, options = {}) => {
    if (!asset) {
      setPreview(null);
      return;
    }
    if (options.scope) {
      setPreviewScopeIds(options.scope.map((item) => item.id));
    }
    if (assetCanRenderAsAudio(asset)) {
      setLoadedTakeId(asset.id);
      setAudioAutoPlay(Boolean(options.play));
    } else {
      setAudioAutoPlay(false);
    }
    setPreview(asset);
  }, []);

  const toast = useCallback((message) => {
    setToastText(message);
    clearTimeout(toastTimer.current);
    toastTimer.current = setTimeout(() => setToastText(null), TOAST_MS);
  }, []);

  useEffect(
    () => subscribeJobSubmitWarnings((_warning, _job, text) => toast(text)),
    [toast],
  );
  // Hand off to a full-workspace screen: point the workspace at `view` AND flip the shell,
  // because setting the view alone would do nothing visible from in here. Refuses (with a
  // reason) when the viewport has Simple locked on, so a control can never look inert.
  const openInAdvanced = useCallback(
    (view) => {
      if (lockedToSimple) {
        toast("That opens in the Advanced workspace — switch on a larger screen.");
        return false;
      }
      setActiveView?.(view);
      onModeChange(ADVANCED_MODE);
      return true;
    },
    [lockedToSimple, onModeChange, setActiveView, toast],
  );

  const ui = useMemo(
    () => ({
      breakpoint,
      goTo,
      openSheet: setSheet,
      closeSheet: () => setSheet(null),
      // `report` (optional): the opening screen's help sub-view report, mounted while the guide is
      // open (SW-7500). A click handler passes an event here, which has no report.
      openGuide: (options) => setGuideOpen({ report: React.isValidElement(options?.report) ? options.report : null }),
      openPreview,
      loadedTakeId,
      openInAdvanced,
      uiLocked: lockedToSimple,
      toast,
      referenceRequest,
      clearReferenceRequest: () => setReferenceRequest(null),
      dismissedJobIds,
      dismissJob,
      studioState: studioStateRef.current,
    }),
    [
      breakpoint,
      goTo,
      toast,
      referenceRequest,
      openInAdvanced,
      lockedToSimple,
      dismissedJobIds,
      dismissJob,
      openPreview,
      loadedTakeId,
    ],
  );

  const active = SCREEN_BY_ID.get(screen) ?? SCREEN_BY_ID.get("image");

  // In-app help (SW-7491). The help icon opens the current screen's topic at its "Simple UI"
  // section; Back returns to that screen.
  // Every way into Help goes through App's `onOpenHelp(open)` (its `enterHelp`): the page leave
  // guards decide first (a studio's builder may ask whether to discard, and that answer can come
  // later), then App closes its overlays and runs `open`, which picks the topic and moves this
  // shell to Help. A refusal, or a library relocation in flight, leaves the screen as it is.
  const enterHelp = (open) => {
    const show = () => {
      open();
      goTo("help");
    };
    if (onOpenHelp) onOpenHelp(show);
    else show();
  };
  const openHelpHome = () => enterHelp(() => help.openHome());
  // The help icon (no target) and HelpLink / InfoTip "Learn more" (`{ topic, anchor }`, SW-7493),
  // from this shell or from the App-level overlays it renders (`overlays`). The sub-views the
  // screen reported go along for Help to resolve.
  const helpActions = useHelpActions((target) => {
    const reports = [...helpActions.reports];
    const origin = active.id === "help" ? help.origin : { mode: SIMPLE_MODE, page: active.id, label: active.title };
    enterHelp(() => help.openFor({ mode: SIMPLE_MODE, page: active.id, reports, ...target }, origin));
  }, helpSubViews);
  // Where "Back to ..." returns. Help opened in the Advanced shell and carried here by a width
  // change (App) returns to the Simple screen for the page it was opened from, or to Image Studio
  // when Simple has no such screen.
  const helpOrigin = useMemo(() => {
    const origin = help.origin;
    if (!origin || origin.mode === SIMPLE_MODE) return origin;
    const mapped = SIMPLE_SCREEN_FOR_PAGE[origin.page];
    const screen = SCREEN_BY_ID.get(mapped && mapped !== "help" ? mapped : "image");
    return { mode: SIMPLE_MODE, page: screen.id, label: screen.title };
  }, [help.origin]);
  const returnFromHelp = () => {
    if (helpOrigin && SCREEN_BY_ID.has(helpOrigin.page)) goTo(helpOrigin.page);
  };
  // An `app:<page>` link in a topic (SW-7492) names an Advanced page: open the Simple screen
  // for it, or hand the page to the Advanced workspace like any other Simple control does.
  const openPageFromHelp = (page) => {
    if (Object.hasOwn(SIMPLE_SCREEN_FOR_PAGE, page)) goTo(SIMPLE_SCREEN_FOR_PAGE[page]);
    else openInAdvanced(page);
  };
  const queueCount = useMemo(
    () => jobs.filter((job) => !terminalStatuses.has(job.status)).length,
    [jobs],
  );
  // The preview may be showing an asset that has since been deleted/refreshed away;
  // re-resolve it from the live catalog each render so its favorite state stays honest.
  const previewAsset = useMemo(
    () => {
      if (!preview) return null;
      const asset = assets.find((item) => item.id === preview.id) ?? preview;
      const folded = foldUpscaledAssetVariants(assets.filter((item) => !item.status?.trashed));
      const variants = findFoldedAssetById(folded, asset.id)?.variants;
      // Keep navigation anchored to the grid tile while the preview switches variants.
      return variants ? { ...asset, variants } : asset;
    },
    [preview, assets],
  );
  // Neighbours within the opened-from collection, skipping ids that have left the catalog
  // (deleted/trashed since). Null at either end, so the viewer disables that direction.
  const previewNavigation = useMemo(() => {
    if (!previewAsset || !previewScopeIds) {
      return { previous: null, next: null, position: null };
    }
    const byId = new Map(assets.map((asset) => [asset.id, asset]));
    const members = previewScopeIds
      .map((id) => byId.get(id))
      .filter((asset) => asset && !asset.status?.trashed);
    const index = members.findIndex((asset) => asset.id === previewAsset.id);
    if (index < 0 || members.length < 2) {
      return { previous: null, next: null, position: null };
    }
    return {
      previous: members[index - 1] ?? null,
      next: members[index + 1] ?? null,
      position: { index: index + 1, total: members.length },
    };
  }, [previewAsset, previewScopeIds, assets]);

  return (
    <SimpleUiContext.Provider value={ui}>
      <HelpActionsContext.Provider value={helpActions}>
      <div
        className={compactSidebar ? "su-root su-sidebar-collapsed" : "su-root"}
        data-bp={breakpoint}
        ref={rootRef}
        style={{ "--su-content-max": contentMaxWidth(breakpoint) }}
      >
        {!phone || drawer ? (
          <nav aria-label="Primary" className="su-nav">
            {!phone && !lockedToSimple && onSidebarCollapsedChange ? (
              <button
                aria-expanded={!sidebarCollapsed}
                aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
                className="icon-btn sidebar-toggle"
                onClick={() => onSidebarCollapsedChange(!sidebarCollapsed)}
                title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
                type="button"
              >
                <Icon.Sidebar collapsed={sidebarCollapsed} />
              </button>
            ) : null}
            <div className="su-brand">
              <Logo size={30} />
              <div>
                <div className="su-brand-name">SceneWorks</div>
                <div className="su-brand-sub">Simple</div>
              </div>
            </div>
            <div className="su-nav-scroll su-scroll">
              {workspaceSwitcher}
              {SIMPLE_SCREENS.map((group) => (
                <React.Fragment key={group.group}>
                  <div className="su-nav-group-title">{group.group}</div>
                  <div
                    className={
                      group.group === "Studios" ? "su-nav-group su-nav-group--studios" : "su-nav-group"
                    }
                  >
                    {group.items.map((item) => {
                      const IconComponent = item.icon;
                      const opensPromptBuilder = item.opens === "promptBuilder";
                      if (opensPromptBuilder && !openPromptBuilderForStudio) return null;
                      return (
                        <button
                          aria-label={compactSidebar ? item.label : undefined}
                          title={compactSidebar ? item.label : undefined}
                          aria-current={screen === item.id ? "page" : undefined}
                          aria-haspopup={opensPromptBuilder ? "dialog" : undefined}
                          className={screen === item.id ? "su-nav-item active" : "su-nav-item"}
                          key={item.id}
                          onClick={() => {
                            if (item.id === "help") {
                              openHelpHome();
                              return;
                            }
                            if (!opensPromptBuilder) {
                              goTo(item.id);
                              return;
                            }
                            setDrawer(false);
                            setPromptBuilderPickerOpen(true);
                          }}
                          type="button"
                        >
                          <IconComponent size={group.group === "Studios" ? 19 : 18} />
                          <span className="su-nav-label">{item.label}</span>
                          {item.id === "queue" && queueCount ? (
                            <span className="su-nav-badge">{queueCount}</span>
                          ) : null}
                        </button>
                      );
                    })}
                  </div>
                </React.Fragment>
              ))}
            </div>
            <div className="su-nav-footer">
              {compactSidebar ? (
                <button
                  aria-label="Switch to Advanced UI"
                  className="icon-btn"
                  onClick={() => onModeChange(ADVANCED_MODE)}
                  title="Switch to Advanced UI"
                  type="button"
                >
                  <Icon.Sliders />
                </button>
              ) : (
                <>
                  {appVersion}
                  <SimpleModeSwitch locked={lockedToSimple} mode="simple" onChange={onModeChange} />
                </>
              )}
            </div>
          </nav>
        ) : null}

        {phone && drawer ? (
          <button aria-label="Close menu" className="su-scrim" onClick={() => setDrawer(false)} type="button" />
        ) : null}

        <div className="su-main">
          <header className="su-topbar">
            {phone ? (
              <button
                aria-label="Open menu"
                className="su-hamburger"
                onClick={() => setDrawer(true)}
                type="button"
              >
                <Icon.Menu size={21} />
              </button>
            ) : null}
            <div className="su-topbar-title">
              <strong>{active.title}</strong>
              <span>{active.sub}</span>
            </div>
            <button
              aria-label={`Help for ${active.title}`}
              className="icon-btn su-topbar-help"
              onClick={() => helpActions.open()}
              title={`Help for ${active.title}`}
              type="button"
            >
              <Icon.Help size={20} />
            </button>
          </header>

          <div className="su-body su-scroll">
            <div className="su-content">
              {studioSettingsError ? <p className="su-error" role="alert">{studioSettingsError}</p> : null}
              {/* Keyed on `studioEpoch` so a restored snapshot — which lands asynchronously,
                  after the ui-preferences GET — remounts the studio and is read by its state
                  initialisers, rather than having to be pushed into already-mounted state.
                  The advanced studios key on the workspace id for the same reason. */}
              {screen === "image" ? <SimpleImageStudio key={studioEpoch} /> : null}
              {screen === "video" ? <SimpleVideoStudio key={studioEpoch} /> : null}
              {screen === "audio" ? <SimpleAudioStudio key={studioEpoch} /> : null}
              {screen === "assets" ? <SimpleAssets /> : null}
              {screen === "models" ? <SimpleModelManager /> : null}
              {screen === "queue" ? <SimpleQueue /> : null}
              {screen === "settings" ? (
                <SimpleSettings
                  accent={accent}
                  embedWorkflow={embedWorkflow}
                  lockedToSimple={lockedToSimple}
                  onAccentChange={onAccentChange}
                  onEmbedWorkflowChange={onEmbedWorkflowChange}
                  onSimpleDefaultChange={onSimpleDefaultChange}
                  sharingFocusRequest={settingsSharingFocusRequest}
                  simpleDefault={simpleDefault}
                />
              ) : null}
              {screen === "licenses" ? <SimpleLicenses /> : null}
              {screen === "help" ? (
                <div className="su-screen">
                  <HelpScreen help={help} mode={SIMPLE_MODE} onBack={returnFromHelp} onOpenPage={openPageFromHelp} origin={helpOrigin} />
                </div>
              ) : null}
            </div>
          </div>
        </div>

        {sheet ? (
          <SimpleSheet onClose={() => setSheet(null)} phone={phone} title={sheet.title}>
            {/* The opening screen's help sub-view report for this sheet, if it gave one (SW-7500). */}
            {sheet.report ?? null}
            {/* A screen may supply its own body (the Add LoRA picker + import, epic 15404)
                instead of the three option shapes. The chrome — bottom sheet vs centered card,
                Escape, backdrop, focus — is the same either way, which is the point: Simple
                has ONE sheet. */}
            {sheet.body ?? (
              <SimpleSheetOptions
                kind={sheet.kind}
                onSelect={(value) => {
                  sheet.onSelect(value);
                  setSheet(null);
                }}
                options={sheet.options}
              />
            )}
          </SimpleSheet>
        ) : null}

        {guideOpen ? <PromptGuideSheet onClose={() => setGuideOpen(false)} phone={phone}>{guideOpen.report}</PromptGuideSheet> : null}

        {promptBuilderPickerOpen ? (
          <PromptBuilderTargetPicker
            onChoose={(target) => {
              setPromptBuilderPickerOpen(false);
              openPromptBuilderForStudio(target);
            }}
            onClose={() => setPromptBuilderPickerOpen(false)}
            shell="simple"
            studioState={studioStateRef.current}
          />
        ) : null}

        {previewAsset ? (
          <SimplePreview
            asset={previewAsset}
            audioAutoPlay={audioAutoPlay}
            breakpoint={breakpoint}
            nextAsset={previewNavigation.next}
            onClose={() => setPreview(null)}
            onNavigate={(asset) => openPreview(asset)}
            position={previewNavigation.position}
            previousAsset={previewNavigation.previous}
            onSendToVideo={
              sendAssetToVideo
                ? (asset) => {
                    if (openInAdvanced("Video")) {
                      sendAssetToVideo(asset);
                    }
                  }
                : null
            }
            onDelete={async (asset) => {
              setPreview(null);
              await deleteAsset(asset);
              toast("Moved to trash");
            }}
            onToggleFavorite={(asset) => {
              updateAssetStatus(asset, { favorite: !asset.status?.favorite });
              toast(asset.status?.favorite ? "Removed from favorites" : "Added to favorites");
            }}
            onUseAsReference={(asset) => {
              setSelectedAssetId?.(asset.id);
              setReferenceRequest({ id: asset.id, token: asset.id + Date.now() });
              setPreview(null);
              setScreen("image");
              toast("Added as reference in Image Studio");
            }}
          />
        ) : null}

        {toastText ? (
          <div aria-live="polite" className="su-toast" role="status">
            <span>{toastText}</span>
          </div>
        ) : null}

        {/* Desktop-safe confirm host (sc-11968): appConfirm() resolves through a real React
            dialog rather than window.confirm, which no-ops in the Tauri WebView. Mounted here
            so a Simple-side action that awaits a confirm still works. */}
        <ConfirmHost />
      </div>
      {overlays}
      </HelpActionsContext.Provider>
    </SimpleUiContext.Provider>
  );
}
