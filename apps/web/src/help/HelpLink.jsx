import React, { useContext } from "react";
import { HelpActionsContext } from "./helpActions.js";

// A link from anywhere in the app to a help topic section (SW-7493).
//
//   <HelpLink topic="settings" anchor="device">Device settings</HelpLink>
//
// It opens Help through the current shell's navigation (the Advanced page leave guard, or
// Simple's screen switch) and records the current page for "Back to <page>". Write `topic`
// and `anchor` as string literals: the help integrity test checks every literal target
// against docs/help. A modified click (new tab or window) follows the `#help/...` address.
// Outside a shell (no HelpActionsContext) it is a plain link to that address.
//
// The address repeats helpContext.js `helpHref` (helpLinks.test.jsx keeps them equal) rather
// than importing it: this file is its own small `help-link` chunk (vite.config.js), and the build
// would pull helpContext.js in with it, growing every page that links to help.
export function HelpLink({ topic, anchor = null, children, label = "Learn more", className, onClick, ...rest }) {
  const actions = useContext(HelpActionsContext);
  return (
    <a
      {...rest}
      className={className ? `help-link ${className}` : "help-link"}
      href={`#help${topic ? `/${topic}${anchor ? `/${anchor}` : ""}` : ""}`}
      onClick={(event) => {
        onClick?.(event);
        if (event.defaultPrevented || !actions) return;
        if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        actions.open({ topic, anchor });
      }}
    >
      {children ?? label}
    </a>
  );
}
