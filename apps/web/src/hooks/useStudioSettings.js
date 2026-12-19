import { upgradeCarrier, UpgradeError } from "../requestUpgrade.js";
import upgradeMetadata from "../optionUpgradeMetadata.json";
import { useEffect, useMemo, useRef } from "react";
import { persistNavigationPreferences } from "../uiPreferences.js";

// Per-workspace "last used" settings for the Image / Video studios, so leaving a
// studio and coming back restores the prompt, model, resolution, length, advanced
// options, LoRAs and preset exactly as they were — scoped to the active workspace.
const PREFIX = "sceneworks-studio";

// Studios that participate. Needed because the durable copy is ONE map keyed by workspace
// (`{ [workspaceId]: { [studio]: {…} } }`) while the cache is one localStorage key per
// (studio, workspace) — seeding has to know which keys to write, and there is no way to
// enumerate them from the map alone without trusting its contents.
// `yue2lab` is the Audio Studio's experimental YuE2 Song Lab (sc-23000): its own snapshot, so the
// lab's controls never share a key with (or displace) the standard audio modes' settings. Named so
// that no studio id is a prefix of another (`audio-…` would be parsed back as `audio`).
const STUDIOS = ["image", "video", "audio", "yue2lab", "character", "editor-video"];

// Kept OUT of the durable copy (sc-15425). Both are unbounded free text — a batch sheet can
// hold hundreds of prompts — and `ImageStudio` alone persists ~47 fields, so including them
// would push a workspace past the server's per-entry budget, at which point the entry is
// dropped WHOLE and the user's whole studio silently fails to restore. They stay in the
// localStorage cache, which is what actually serves within-session navigation; the contract is
// "your setup comes back after a relaunch, an in-progress batch sheet doesn't".
// `batchNegativePrompts` (SW-7483) follows the batch sheet it belongs to.
const NON_DURABLE_FIELDS = ["batchPromptsText", "batchNegativePrompts", "batchVariableValues"];

// Free-text fields that are durable only while they are small (sc-23000). The YuE2 lab's ABC
// scores can reach 256 KiB and its lyrics 16 000 characters; one of them at full size would push
// the whole workspace entry past the server's 128 KiB budget, where it is dropped WHOLE and every
// studio in that workspace fails to restore. Under the cap they survive a relaunch; over it they
// stay in the session cache only (a score is durable on the server as a score version).
//
// Both limits are UTF-8 BYTES (what the server budgets), never UTF-16 string length: 16 000 CJK
// characters are ~48 KiB on the wire.
const DURABLE_TEXT_CAPS = {
  yue2lab: {
    suppliedScore: 16 * 1024,
    coverScore: 16 * 1024,
    lyrics: 16 * 1024,
    style: 4 * 1024,
    coverTranslatedFrom: 16 * 1024,
    compareNotes: 4 * 1024,
  },
};

// A whole-snapshot budget for studios whose free text is unbounded (sc-23000). The server drops a
// workspace entry WHOLE past 128 KiB — taking every other studio's settings in that workspace with
// it — so the lab's snapshot is held to a fixed share of it: over budget, the largest field goes
// first (a preset list loses its oldest presets first) until the snapshot fits.
const DURABLE_SNAPSHOT_BUDGET_BYTES = {
  yue2lab: 32 * 1024,
};

const utf8 = new TextEncoder();

export function utf8ByteLength(value) {
  return utf8.encode(typeof value === "string" ? value : JSON.stringify(value) ?? "").length;
}

// Whether `value` of `field` is kept in the durable (relaunch-surviving) copy of `studio`'s
// snapshot on its own terms — false for a text over its per-field cap.
export function durableTextFits(studio, field, value) {
  const cap = DURABLE_TEXT_CAPS[studio]?.[field];
  return !(cap && typeof value === "string" && utf8ByteLength(value) > cap);
}

// Apply the per-field caps and the whole-snapshot budget to a durable snapshot (mutates it).
export function boundDurableSnapshot(studio, durable) {
  for (const field of Object.keys(DURABLE_TEXT_CAPS[studio] ?? {})) {
    if (!durableTextFits(studio, field, durable[field])) {
      delete durable[field];
    }
  }
  const budget = DURABLE_SNAPSHOT_BUDGET_BYTES[studio];
  if (!budget) {
    return durable;
  }
  while (utf8ByteLength(durable) > budget) {
    let largest = null;
    let largestBytes = 0;
    for (const [key, value] of Object.entries(durable)) {
      const bytes = utf8ByteLength(value);
      if (bytes > largestBytes) {
        largest = key;
        largestBytes = bytes;
      }
    }
    if (!largest) {
      break;
    }
    if (Array.isArray(durable[largest]) && durable[largest].length > 0) {
      durable[largest] = durable[largest].slice(0, -1);
    } else {
      delete durable[largest];
    }
  }
  return durable;
}

// The fields of `settings` the durable copy of `studio` leaves out or trims — a text over its cap,
// or a field the snapshot budget dropped — so a surface can say which of its texts and drafts are
// kept for this session only. The same derivation the writer persists.
export function sessionOnlyFields(studio, settings) {
  const durable = { ...(settings ?? {}) };
  for (const field of NON_DURABLE_FIELDS) {
    delete durable[field];
  }
  boundDurableSnapshot(studio, durable);
  return new Set(
    Object.keys(settings ?? {}).filter(
      (key) => !NON_DURABLE_FIELDS.includes(key) && JSON.stringify(durable[key]) !== JSON.stringify(settings[key]),
    ),
  );
}

const DEFAULT_WORKSPACE = "default";
// Keep in sync with MAX_STUDIO_WORKSPACES in apps/rust-api/src/preferences.rs.
const MAX_WORKSPACES = 24;
// A newer server snapshot must survive this older client's full-map PUTs. A refused
// hydration blocks advanced-studio writes until a later compatible snapshot arrives.
let serverSnapshotRefusal = null;

function workspaceKey(workspaceId) {
  return workspaceId ?? DEFAULT_WORKSPACE;
}

function storageKey(studio, workspaceId) {
  return `${PREFIX}-${studio}-${workspaceKey(workspaceId)}`;
}

// Read the saved snapshot once at mount. Returns {} when nothing is stored or
// localStorage is unavailable (private mode, quota), so callers can `?? default`.
export function loadStudioSettings(studio, workspaceId) {
  try {
    const raw = window.localStorage.getItem(storageKey(studio, workspaceId));
    const parsed = raw ? JSON.parse(raw) : null;
    return parsed && typeof parsed === "object" ? upgradeCarrier(parsed, "studioSettings") : {};
  } catch (error) {
    if (error instanceof UpgradeError) throw error;
    return {};
  }
}

// `loadStudioSettings()` intentionally treats an absent entry like an empty snapshot
// for callers that just need defaults. The writer additionally needs to know whether
// an empty snapshot is actually cached: an absent cache must still establish the
// durable copy on its first ready mount.
function hasCachedStudioSettings(studio, workspaceId) {
  try {
    return window.localStorage.getItem(storageKey(studio, workspaceId)) !== null;
  } catch {
    return false;
  }
}

/**
 * Seed the localStorage cache from the durable server copy on launch (App.jsx, after
 * the token-gated GET /api/v1/ui-preferences/private).
 *
 * Without this the advanced studios lose everything on a desktop relaunch: the shell's
 * `127.0.0.1:<port>` origin changes each launch and takes origin-keyed storage with it, so the
 * cache `loadStudioSettings` reads is empty even though the user never cleared anything.
 * The server map is authoritative across launches; the cache only ever mirrors it.
 *
 * Merges per (studio, workspace) rather than replacing: the non-durable batch fields live ONLY
 * in the cache, so a blind overwrite would drop an in-progress batch sheet on every launch of a
 * session that hadn't yet re-saved it.
 *
 * @returns {number} how many (studio, workspace) snapshots were written. The caller remounts the
 *   kept-alive studios only when this is non-zero: a studio the user opened BEFORE the GET landed
 *   read an empty cache and, being keep-alive, would never re-read on its own. Remounting
 *   unconditionally would instead discard whatever they had typed in that window for nothing.
 */
export function seedStudioSettingsFromServer(map) {
  if (!map || typeof map !== "object") {
    return 0;
  }
  const candidates = [];
  for (const [workspace, perStudio] of Object.entries(map)) {
    if (!perStudio || typeof perStudio !== "object") {
      continue;
    }
    for (const studio of STUDIOS) {
      const restored = perStudio[studio];
      if (!restored || typeof restored !== "object") {
        continue;
      }
      // Normalize each source before merging: the authoritative server alias must replace a
      // cached canonical value, not manufacture a conflict between two valid snapshots.
      let upgraded;
      let cached;
      try {
        upgraded = upgradeCarrier(restored, "studioSettings");
        cached = loadStudioSettings(studio, workspace);
      } catch (error) {
        if (error instanceof UpgradeError) serverSnapshotRefusal = error;
        throw error;
      }
      // A server canonical value also supersedes cached legacy spellings. Validate each
      // source first, then remove only aliases whose option the server actually authored.
      for (const rule of upgradeMetadata.aliases) {
        if (rule.location === "advanced" && Object.hasOwn(upgraded, rule.key)) {
          for (const alias of rule.aliases) delete cached[alias];
        }
      }
      candidates.push({ studio, workspace, settings: { ...cached, ...upgraded } });
    }
  }
  serverSnapshotRefusal = null;
  let written = 0;
  for (const { studio, workspace, settings } of candidates) {
    if (writeCache(studio, workspace, settings)) written += 1;
  }
  return written;
}

function writeCache(studio, workspaceId, settings) {
  if (serverSnapshotRefusal) return false;
  // Never overwrite a stored future/conflicting document with the form's fallback defaults.
  loadStudioSettings(studio, workspaceId);
  settings = upgradeCarrier(settings, "studioSettings");
  try {
    window.localStorage.setItem(storageKey(studio, workspaceId), JSON.stringify(settings));
    return true;
  } catch {
    // The durable PUT rebuilds the whole map from this cache. A failed write must
    // not send an empty or stale replacement map to the server.
    return false;
  }
}

// Rebuild the whole `{ [workspaceId]: { [studio]: {…} } }` map from the cache, minus the
// non-durable fields, and send it. The server replaces the field wholesale (it does not
// deep-merge), so the payload has to be the full map — same contract as `perModelTier`.
function persistToServer(touchedWorkspace) {
  if (serverSnapshotRefusal) return;
  const map = {};
  let keys;
  try {
    keys = Object.keys(window.localStorage);
  } catch {
    return;
  }
  for (const key of keys) {
    if (!key.startsWith(`${PREFIX}-`)) {
      continue;
    }
    const studio = STUDIOS.find((entry) => key.startsWith(`${PREFIX}-${entry}-`));
    if (!studio) {
      continue;
    }
    const workspace = key.slice(`${PREFIX}-${studio}-`.length);
    const settings = loadStudioSettings(studio, workspace);
    const durable = { ...settings };
    for (const field of NON_DURABLE_FIELDS) {
      delete durable[field];
    }
    boundDurableSnapshot(studio, durable);
    map[workspace] = { ...(map[workspace] ?? {}), [studio]: durable };
  }
  // Bound the map the same way the server does, keeping the workspace being written.
  const others = Object.keys(map).filter((key) => key !== touchedWorkspace);
  const dropped = others.slice(0, Math.max(0, others.length - (MAX_WORKSPACES - 1)));
  for (const key of dropped) {
    delete map[key];
  }
  // Fire-and-forget: the cache write already succeeded, so a failed PUT costs only durability
  // across the next relaunch. Routed through the coalescing, token-attaching seam (sc-15136).
  persistNavigationPreferences({ advancedStudio: map }).catch(() => {});
}

// Persist `settings` for the workspace whenever they change. Serializing on every
// render is cheap for a couple dozen fields and lets the effect skip writes when
// nothing actually changed.
//
// `ready` gates the live writer during the initial restart-restore/settle window
// (sc-11962): a studio restores its snapshot at mount, then the async model / LoRA /
// preset catalogs resolve. Until they do, a stray defaults-reset could momentarily
// overwrite a restored value — and this writer would persist that transient, making
// the clobber permanent. While `ready` is false we leave the stored snapshot untouched
// (it already holds the restored values); the studio flips `ready` true once its
// catalog has loaded, at which point the current (settled) state is persisted normally.
//
// `ready` now ALSO has to cover ui-preferences hydration (sc-15425), for the same reason one
// step further out: on a relaunch the cache is empty until the GET lands, so a studio the user
// opened before then would persist its catalog defaults over the durable copy before anything
// had read it. Callers pass `preferencesHydrated && <their catalog gate>`.
export function useStudioSettingsWriter(studio, workspaceId, settings, ready = true) {
  const serialized = useMemo(() => ready ? JSON.stringify(settings) : "", [settings, ready]);
  // A studio normally mounts from the same cache it is about to write. Track that
  // first settled pass so it does not issue a redundant durable PUT, while retaining
  // the important ready=false -> true transition as a deliberate first persistence.
  const scopeRef = useRef("");
  const initializedRef = useRef(false);
  const pendingRef = useRef(null);
  useEffect(() => () => {
    if (pendingRef.current) {
      clearTimeout(pendingRef.current.timer);
      persistToServer(pendingRef.current.workspace);
      pendingRef.current = null;
    }
  }, []);
  useEffect(() => {
    const scope = `${studio}:${workspaceKey(workspaceId)}`;
    if (scopeRef.current !== scope) {
      if (pendingRef.current) {
        clearTimeout(pendingRef.current.timer);
        persistToServer(pendingRef.current.workspace);
        pendingRef.current = null;
      }
      scopeRef.current = scope;
      initializedRef.current = false;
    }
    if (!ready) {
      initializedRef.current = true;
      return undefined;
    }
    const unchangedInitialSnapshot = !initializedRef.current
      && hasCachedStudioSettings(studio, workspaceId)
      && JSON.stringify(loadStudioSettings(studio, workspaceId)) === serialized;
    initializedRef.current = true;
    if (unchangedInitialSnapshot) {
      return undefined;
    }
    if (!writeCache(studio, workspaceId, JSON.parse(serialized))) return undefined;
    // Debounced: the advanced studios re-serialize on every keystroke, and one durable write
    // per character would hammer a disk-writing PUT. The queue keeps requests ordered; this
    // keeps them rare.
    if (pendingRef.current) clearTimeout(pendingRef.current.timer);
    const workspace = workspaceKey(workspaceId);
    const timer = setTimeout(() => { pendingRef.current = null; persistToServer(workspace); }, 400);
    pendingRef.current = { timer, workspace };
    return undefined;
  }, [studio, workspaceId, serialized, ready]);
}
