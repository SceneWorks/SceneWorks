import React from "react";
import { createCustomRendererRegistry } from "../../optionPanels/customRenderers.js";
import { Yue2SongLab } from "../audioYue2Lab.jsx";

function Yue2LabRenderer({ binding }) {
  return <Yue2SongLab header={binding.header} />;
}

export const AUDIO_CUSTOM_RENDERERS = createCustomRendererRegistry({
  yue2Lab: Yue2LabRenderer,
});
