import React from "react";
import { Icon } from "../../components/Icons.jsx";

// SW-7473: the Prompt Builder button every positive-prompt box shows (E1). One component so the
// label, hint and test hook stay the same in every studio and both shells; each studio passes the
// class that matches its own prompt-box tools.
export function PromptBuilderButton({ onClick, className = "studio-prompt-tool", iconSize = 15 }) {
  return (
    <button
      className={className}
      data-tool="promptBuilder"
      onClick={onClick}
      title="Build a prompt by picking pictures, step by step"
      type="button"
    >
      <Icon.Columns size={iconSize} />
      Prompt Builder
    </button>
  );
}
