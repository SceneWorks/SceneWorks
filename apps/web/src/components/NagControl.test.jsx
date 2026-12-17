import React, { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { nagDefaults } from "../nagControls.js";
import { click, mountRoot, unmountRoot } from "../testUtils/dom.js";
import { NagControl } from "./NagControl.jsx";

const capability = { defaultGuidance: 4, cfgOffGuidance: 1 };

describe("NagControl (SW-7523)", () => {
  let container;
  let root;

  beforeEach(() => {
    global.IS_REACT_ACT_ENVIRONMENT = true;
    ({ container, root } = mountRoot());
  });

  afterEach(async () => {
    await unmountRoot(root, container);
  });

  async function render(props) {
    const onChange = vi.fn();
    await act(async () => root.render(
      <NagControl label="Normalized Attention Guidance" onChange={onChange} value={nagDefaults()} {...props} />,
    ));
    return onChange;
  }
  const toggle = () => container.querySelector('input[type="checkbox"]');
  const note = () => container.querySelector(".studio-note")?.textContent ?? null;

  it("offers the toggle without a note when the model declares NAG", async () => {
    const onChange = await render({ capability });
    expect(note()).toBeNull();
    expect(toggle().disabled).toBe(false);
    await click(toggle());
    // The studios own the draft; their round trips are covered in ImageStudio/VideoStudio.nag tests.
    expect(onChange).toHaveBeenCalledTimes(1);
  });

  it("names why NAG cannot run and only allows turning a restored draft off", async () => {
    await render({ capability: null });
    expect(note()).toBe("This model does not offer NAG. Turn NAG off to generate.");
    expect(toggle().disabled).toBe(true);

    await render({ capability, supported: false });
    expect(note()).toBe("NAG is not available with pose/control conditioning.");
    expect(toggle().disabled).toBe(true);

    await render({ capability, supported: false, value: { ...nagDefaults(), enabled: true } });
    expect(toggle().disabled).toBe(false);
    expect(container.querySelector("textarea")).toBeTruthy();
  });

  it("shows the caller's reason for a missing capability (a checkpoint variant without NAG)", async () => {
    const reason = "NAG is not available with the selected checkpoint variant (dev).";
    await render({ capability: null, reason });
    expect(note()).toBe(reason);
    expect(toggle().disabled).toBe(true);
    // With a capability the reason is moot.
    await render({ capability, reason });
    expect(note()).toBeNull();
    expect(toggle().disabled).toBe(false);
  });
});
