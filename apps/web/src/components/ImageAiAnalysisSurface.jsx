import React from "react";
import { lazyInteraction } from "./LazyScreen.jsx";

const ImageAiAnalysisDialog = lazyInteraction(
  () => import("./ImageAiAnalysisDialog.jsx"),
  "ImageAiAnalysisDialog",
  "Image analysis",
);

export function ImageAiAnalysisSurface({ dialog }) {
  return dialog ? <ImageAiAnalysisDialog {...dialog} /> : null;
}
