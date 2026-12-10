import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Modal } from "./Modal.jsx";

describe("Modal keyboard focus", () => {
  let container;
  let root;
  let opener;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    opener = document.createElement("button");
    opener.textContent = "Open";
    document.body.appendChild(opener);
    opener.focus();
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });

  afterEach(async () => {
    await act(async () => root.unmount());
    container.remove();
    opener.remove();
    vi.restoreAllMocks();
  });

  it("traps Tab within the dialog and restores the opener on unmount", async () => {
    await act(async () => {
      root.render(
        <Modal label="Test dialog" onClose={() => {}} className="test-modal">
          <button>First</button>
          <a href="/inside">Middle</a>
          <button>Last</button>
        </Modal>,
      );
    });

    const dialog = document.body.querySelector(".test-modal");
    const [first, , last] = dialog.querySelectorAll("button, a");
    expect(document.activeElement).toBe(dialog);

    await act(async () => {
      dialog.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true }));
    });
    expect(document.activeElement).toBe(first);

    last.focus();
    await act(async () => {
      last.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true }));
    });
    expect(document.activeElement).toBe(first);

    await act(async () => {
      first.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Tab", shiftKey: true, bubbles: true }),
      );
    });
    expect(document.activeElement).toBe(last);

    await act(async () => root.render(<div />));
    expect(document.activeElement).toBe(opener);
  });

  it("keeps focus on the dialog when it has no focusable children", async () => {
    await act(async () => {
      root.render(
        <Modal label="Empty dialog" onClose={() => {}} className="empty-modal">
          <p>Nothing interactive</p>
        </Modal>,
      );
    });
    const dialog = document.body.querySelector(".empty-modal");
    await act(async () => {
      dialog.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true }));
    });
    expect(document.activeElement).toBe(dialog);
  });

  it("still hears Escape and Tab after the focused control removed itself and focus fell to body", async () => {
    const onClose = vi.fn();
    function SelfClearing() {
      const [cleared, setCleared] = React.useState(false);
      return (
        <Modal label="Builder" onClose={onClose} className="builder-modal">
          <button>First</button>
          {cleared ? null : <button onClick={() => setCleared(true)}>Remove entry</button>}
        </Modal>
      );
    }
    await act(async () => root.render(<SelfClearing />));
    const dialog = document.body.querySelector(".builder-modal");
    const [first, clearAll] = dialog.querySelectorAll("button");
    clearAll.focus();
    await act(async () => clearAll.click());
    // The focused button removed itself, so focus fell back to <body>.
    expect(clearAll.isConnected).toBe(false);
    expect(document.activeElement).toBe(document.body);

    await act(async () => {
      document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Tab", bubbles: true, cancelable: true }));
    });
    expect(document.activeElement).toBe(first);

    first.blur();
    await act(async () => {
      document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("gives a key pressed with focus on body only to the topmost open dialog", async () => {
    const closeOuter = vi.fn();
    const closeInner = vi.fn();
    const render = (inner) =>
      root.render(
        <Modal label="Outer" onClose={closeOuter} className="outer-modal">
          <button>Outer</button>
          {inner ? (
            <Modal label="Inner" onClose={closeInner} className="inner-modal">
              <button>Inner</button>
            </Modal>
          ) : null}
        </Modal>,
      );
    // A confirmation opens over the dialog after it, as the builder's discard question does.
    await act(async () => render(false));
    await act(async () => render(true));
    document.activeElement.blur();
    expect(document.activeElement).toBe(document.body);
    await act(async () => {
      document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    });
    expect(closeInner).toHaveBeenCalledTimes(1);
    expect(closeOuter).not.toHaveBeenCalled();
  });

  it("leaves keys alone when focus is on a page control outside every dialog", async () => {
    const onClose = vi.fn();
    await act(async () => {
      root.render(
        <Modal label="Dialog" onClose={onClose} className="plain-modal">
          <button>Inside</button>
        </Modal>,
      );
    });
    opener.focus();
    await act(async () => {
      opener.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    });
    expect(onClose).not.toHaveBeenCalled();
  });
});
