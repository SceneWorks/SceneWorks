// Telling whether an asset or a file carries an embedded workflow, without reading the workflow.
//
// Every studio's gallery and the Image Editor need these few answers, so they load with the shared
// UI. Validating, resolving and replaying a workflow is `workflowShare.js`, which only the lazily
// loaded drop panel needs: keep it out of this module's imports, or it returns to first paint.

// `status` values of `POST /api/v1/workflows/inspect`. Both keys are always present in the body,
// so a reader branches on `status` rather than on the absence of `workflow`.
export const WORKFLOW_STATUS_WORKFLOW = "workflow";
export const WORKFLOW_STATUS_NO_WORKFLOW = "no_workflow";

export function isLowResStartActive(lowResStart) {
  return lowResStart !== undefined && lowResStart !== null && lowResStart !== false;
}

export function isChainedDenoisePassesActive(chained) {
  return chained !== undefined && chained !== null && chained !== false;
}

// The first eight bytes of every PNG (the signature the endpoint's own `NotPng` check reads).
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

// `MAX_WORKFLOW_INSPECT_BYTES` in `apps/rust-api/src/lib.rs`. Mirrored rather than fetched: it
// exists here to stop an upload that is already known to 413, and a client that is one release
// behind the server simply declines a file the server would have accepted, which is the safe way
// for the two to disagree.
export const MAX_WORKFLOW_INSPECT_BYTES = 512 * 1024 * 1024;

// A `Blob`'s bytes, through whichever reader this runtime has.
//
// `Blob.arrayBuffer` is the direct route and is what every shipping shell uses. jsdom's `Blob`
// does not implement it, and neither did some older WebViews — so `FileReader`, which every one
// of them has, is the fallback rather than the feature being unavailable off the browser.
function readBlobBytes(blob) {
  if (typeof blob.arrayBuffer === "function") {
    return blob.arrayBuffer().then((buffer) => new Uint8Array(buffer));
  }
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error ?? new Error("Could not read the dropped file."));
    reader.onload = () => resolve(new Uint8Array(reader.result));
    reader.readAsArrayBuffer(blob);
  });
}

// Whether a blob's first eight bytes are the PNG signature.
//
// A range read (`Blob.slice`), not a load of the file — so it costs the same on an 8 KB icon and
// on a 700 MB scan. Deliberately says nothing about SIZE: "is this a PNG" and "would the server
// accept it" are different questions with different consumers, and the Image Editor
// (`editorSourceWorkflow.js`) needs the first one on files the second one refuses.
//
// Anything that throws (a permission-revoked drag, a runtime with neither `Blob.arrayBuffer` nor
// `FileReader`) answers `false`: a blob nobody can read the head of is not a PNG we can vouch for.
export async function blobIsPng(file) {
  if (!file || typeof file.slice !== "function") {
    return false;
  }
  const size = Number(file.size);
  if (!Number.isFinite(size) || size < PNG_SIGNATURE.length) {
    return false;
  }
  try {
    const bytes = await readBlobBytes(file.slice(0, PNG_SIGNATURE.length));
    return PNG_SIGNATURE.every((byte, index) => bytes[index] === byte);
  } catch {
    return false;
  }
}

// Whether a dropped file is worth sending to `POST /api/v1/workflows/inspect`.
//
// This is the whole reason the drop path does not just POST whatever it was given. The endpoint
// stages the entire body to disk BEFORE it looks at the first byte, and a scan miss is O(file) —
// so dragging a 400 MB TIFF onto the app would upload 400 MB to be told "not a PNG". Two cheap
// local checks close that:
//
// * **The PNG signature** ([`blobIsPng`]). Only a PNG can carry the chunk at all, so anything else
//   is rejected here and the drop stays exactly today's silent swallow.
// * **The server's own cap**, so a file guaranteed to come back 413 is never sent.
//
// A `false` here is NOT "this file has no workflow" — it is "nobody looked". The drop path can
// treat the two the same because its alternative is today's silent swallow; the Image Editor
// cannot, and keeps them apart (`editorSourceWorkflow.js`).
export async function looksLikeWorkflowCandidate(file) {
  const size = Number(file?.size);
  if (!Number.isFinite(size) || size > MAX_WORKFLOW_INSPECT_BYTES) {
    return false;
  }
  if (file?.name?.endsWith(".sceneworks-workflow.json")) return size > 0 && size <= 160 * 1024;
  return blobIsPng(file);
}

// ---- The envelope an already-imported asset is carrying -------------------------------------

// `IMPORTED_WORKFLOW_KEY` in `crates/sceneworks-core/src/project_store/uploads.rs`, mirrored.
//
// Import clears this key unconditionally before writing its own, so what is under it is either the
// envelope THIS install's reader parsed and sanitized, or nothing — a caller-supplied
// `provenance.importedWorkflow` cannot masquerade as one (`docs/workflow-share-envelope.md`, "The
// trust boundary on import").
export const IMPORTED_WORKFLOW_KEY = "importedWorkflow";

// The envelope an imported asset carries, or null.
//
// The one predicate behind "Use this recipe appears on imported assets carrying a workflow, and
// nowhere else". Deliberately not a truthiness check on `extra`: an asset imported from any of the
// billions of PNGs with no SceneWorks chunk in them has an `extra` and no key under it, and that is
// the common case rather than the edge one.
export function assetImportedWorkflow(asset) {
  const stored = asset?.extra?.[IMPORTED_WORKFLOW_KEY];
  return stored && typeof stored === "object" ? stored : null;
}
