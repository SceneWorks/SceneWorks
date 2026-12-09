import React, { act, useRef } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { mountRoot, unmountRoot } from "../testUtils/dom.js";
import { deferred } from "../testUtils/async.js";
import { useResidentState } from "./useResidentState.js";
import { useProjectScopedList } from "./useProjectScopedList.js";

let root, container, current;
beforeEach(() => { globalThis.IS_REACT_ACT_ENVIRONMENT = true; ({ root, container } = mountRoot()); });
afterEach(() => unmountRoot(root, container));

function Catalog({ resident, load, coalesce = false }) {
  const activeProjectRef = useRef({ id: "project" });
  const [items, setItems] = useResidentState([], resident);
  const refresh = useProjectScopedList({
    token: "", activeProject: activeProjectRef.current, activeProjectRef,
    resident, load, setItems, coalesce,
  });
  current = { items, refresh, setItems };
  return null;
}

it("evicts loaded records and refuses background refreshes and late mutation setters", async () => {
  const load = vi.fn(async () => [{ id: "asset", recipe: "x".repeat(100_000) }]);
  await act(async () => root.render(<Catalog resident load={load} />));
  await act(async () => current.refresh());
  expect(current.items).toHaveLength(1);
  const oldSetter = current.setItems;
  await act(async () => root.render(<Catalog resident={false} load={load} />));
  expect(current.items).toEqual([]);
  await act(async () => oldSetter([{ id: "late" }]));
  expect(current.items).toEqual([]);
  expect(await current.refresh()).toMatchObject({ ok: false, reason: "inactive" });
  expect(load).toHaveBeenCalledTimes(1);
});

it("aborts page-owned loads and ignores their responses even after a quick return", async () => {
  const old = deferred();
  const load = vi.fn().mockImplementationOnce(() => old.promise).mockResolvedValue([{ id: "fresh" }]);
  await act(async () => root.render(<Catalog resident load={load} />));
  let pending;
  await act(async () => { pending = current.refresh(); });
  const signal = load.mock.calls[0][2].signal;
  await act(async () => root.render(<Catalog resident={false} load={load} />));
  expect(signal.aborted).toBe(true);
  await act(async () => root.render(<Catalog resident load={load} />));
  await act(async () => current.refresh());
  await act(async () => { old.resolve([{ id: "obsolete" }]); await pending; });
  expect(current.items).toEqual([{ id: "fresh" }]);
});

it("bounds overlapping batch-triggered refreshes to the newest live request", async () => {
  const old = deferred();
  const load = vi.fn().mockImplementationOnce(() => old.promise).mockResolvedValue([{ id: "newest" }]);
  await act(async () => root.render(<Catalog resident load={load} />));
  let pending;
  await act(async () => { pending = current.refresh(); });
  const firstSignal = load.mock.calls[0][2].signal;
  await act(async () => current.refresh());
  expect(firstSignal.aborted).toBe(true);
  await act(async () => { old.resolve([{ id: "superseded" }]); await pending; });
  expect(current.items).toEqual([{ id: "newest" }]);
});

// The asset catalog's next load continues from the cursor the previous one committed. A large
// project's first read outlasts the job-image refresh cadence, so aborting it for every newer
// refresh meant it never committed and each refresh re-read the whole catalog.
it("lets a coalescing list's in-flight load commit, then follows up once for every refresh asked meanwhile", async () => {
  const first = deferred();
  const load = vi.fn().mockImplementationOnce(() => first.promise).mockResolvedValue([{ id: "follow-up" }]);
  await act(async () => root.render(<Catalog resident coalesce load={load} />));
  let initial;
  await act(async () => { initial = current.refresh(); });
  const firstSignal = load.mock.calls[0][2].signal;
  let queued;
  await act(async () => { queued = [current.refresh(), current.refresh(), current.refresh()]; });
  expect(firstSignal.aborted).toBe(false);
  expect(load).toHaveBeenCalledTimes(1);

  let committed;
  const setItems = current.setItems;
  await act(async () => {
    first.resolve([{ id: "full-read" }]);
    // Record what the first load committed before the follow-up replaces it.
    committed = (await initial).value;
  });
  expect(committed).toEqual([{ id: "full-read" }]);
  const results = await act(async () => Promise.all(queued));
  expect(load).toHaveBeenCalledTimes(2);
  expect(results.every((result) => result.ok)).toBe(true);
  expect(current.items).toEqual([{ id: "follow-up" }]);
  expect(current.setItems).toBe(setItems);

  // Nothing in flight: the next refresh starts at once.
  await act(async () => current.refresh());
  expect(load).toHaveBeenCalledTimes(3);
});

it("drops a coalesced follow-up when the list's owner changes before it starts", async () => {
  const first = deferred();
  const load = vi.fn().mockImplementationOnce(() => first.promise).mockResolvedValue([{ id: "late" }]);
  await act(async () => root.render(<Catalog resident coalesce load={load} />));
  let initial;
  let queued;
  await act(async () => { initial = current.refresh(); queued = current.refresh(); });
  const signal = load.mock.calls[0][2].signal;
  await act(async () => root.render(<Catalog resident={false} coalesce load={load} />));
  expect(signal.aborted).toBe(true);
  await act(async () => { first.resolve([{ id: "obsolete" }]); await initial; });
  expect(await queued).toMatchObject({ ok: false, reason: "stale" });
  expect(load).toHaveBeenCalledTimes(1);
  expect(current.items).toEqual([]);
});

it("settles a coalesced caller whose own signal aborts without cancelling the shared follow-up", async () => {
  const first = deferred();
  const load = vi.fn().mockImplementationOnce(() => first.promise).mockResolvedValue([{ id: "follow-up" }]);
  await act(async () => root.render(<Catalog resident coalesce load={load} />));
  const controller = new AbortController();
  let initial;
  let abandoned;
  let kept;
  await act(async () => {
    initial = current.refresh();
    abandoned = current.refresh(undefined, { signal: controller.signal });
    kept = current.refresh();
  });
  controller.abort();
  expect(await abandoned).toMatchObject({ ok: false, reason: "aborted" });
  await act(async () => { first.resolve([{ id: "full-read" }]); await initial; });
  expect(await act(async () => kept)).toMatchObject({ ok: true });
  expect(load).toHaveBeenCalledTimes(2);
  expect(current.items).toEqual([{ id: "follow-up" }]);
});
