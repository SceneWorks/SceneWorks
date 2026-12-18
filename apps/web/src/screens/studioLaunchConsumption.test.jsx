import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { useImageLaunch } from "./imageStudio/useImageLaunch.js";
import { useVideoReferences } from "./videoStudio/useVideoReferences.js";
import { useLaunchOutsidePromptBuilder, usePromptBuilderStudioLaunch } from "./promptBuilder/usePromptBuilderLaunch.js";

const asset = { id: "source", type: "image" };
const other = { id: "other", type: "image" };
const flux = { id: "flux3", family: "flux3", type: "image" };
const ordinary = { id: "default", family: "sdxl", type: "image" };

let container;
let root;
beforeEach(() => {
  global.IS_REACT_ACT_ENVIRONMENT = true;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
});
afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
});

function ImageProbe({ studioLaunch, ...props }) {
  const launchRequest = useLaunchOutsidePromptBuilder(studioLaunch);
  useImageLaunch({ ...props, launchRequest });
  usePromptBuilderStudioLaunch(studioLaunch, "Image", () => {});
  return null;
}

function VideoProbe(props) {
  useVideoReferences(props);
  return null;
}

function setters(names) {
  return Object.fromEntries(names.map((name) => [name, vi.fn()]));
}

function imageProps() {
  return {
    ...setters(["changeSourceAssetId", "requestEditAspectSnap", "setSelectedPoseIds", "setWorkflowPoses",
      "setPoseLibraryReplayOpen", "setFaceRestore", "setFlux3Layout", "setFlux3ReferenceSlots",
      "setOrderedCharacterReferences", "setReferenceDimensionIntent", "setNag", "setMode", "setCharacterId",
      "setCharacterLookId", "setReferenceAssetId", "setModel", "setReferenceAssetIds"]),
    model: ordinary.id, mode: "text_to_image", models: [ordinary, flux], sourceAssetId: "",
  };
}

function videoProps() {
  return {
    ...setters(["setSourceAssetOrigin", "setSourceAssetId", "setSourceClipAssetId", "setMode", "setModel",
      "setSelectedPresetId", "setCharacterId", "setCharacterLookId", "setLastFrameAssetId", "setBridgeRightClipAssetId",
      "setReferenceAssetIds", "setSourceClipAssetIds", "setRefModSelections", "setSettingsTab", "setPersonTrackId",
      "setDuration", "setResolution", "setFps"]),
    selectedAssetId: asset.id, selectedAsset: null, assets: [], assetCatalogComplete: false, personTracks: [],
    selectedModel: null, sourceAssetId: "", lastFrameAssetId: "", mode: "text_to_video", hasRestoredSource: false,
  };
}

describe("explicit studio launches are consumed once", () => {
  it("waits for the editable image source, never reapplies a stale launch, and accepts a fresh one", async () => {
    const props = imageProps();
    const launch = { id: "image-source-once", view: "Image", assetId: asset.id, mode: "edit_image", model: flux.id };
    const render = (studioLaunch, selectedAsset, selectedAssetEditableSourceId) => act(async () => root.render(
      <ImageProbe {...props} studioLaunch={studioLaunch} selectedAsset={selectedAsset} selectedAssetEditableSourceId={selectedAssetEditableSourceId} />,
    ));
    await render(launch, other, other.id);
    expect(props.setMode).not.toHaveBeenCalled();
    await render(launch, asset, "");
    expect(props.setMode).not.toHaveBeenCalled();
    await render(launch, asset, asset.id);
    expect(props.setMode).toHaveBeenCalledExactlyOnceWith("edit_image");
    expect(props.setModel).toHaveBeenCalledExactlyOnceWith(flux.id);
    expect(props.changeSourceAssetId).toHaveBeenCalledExactlyOnceWith(asset.id, false);
    expect(props.setReferenceAssetIds).toHaveBeenCalledExactlyOnceWith([asset.id]);
    expect(props.setSelectedPoseIds).toHaveBeenCalledTimes(1);

    await render({ id: "prompt-return", view: "Image", promptBuilder: { result: {} } }, other, other.id);
    await render({ id: "prompt-return", view: "Image", promptBuilder: { result: {} } }, asset, asset.id);
    expect(props.setMode).toHaveBeenCalledTimes(1);
    expect(props.setModel).toHaveBeenCalledTimes(1);
    expect(props.setSelectedPoseIds).toHaveBeenCalledTimes(1);

    await act(async () => root.unmount());
    root = createRoot(container);
    await render(launch, asset, asset.id);
    expect(props.setMode).toHaveBeenCalledTimes(1);
    await render({ ...launch, id: "image-source-new" }, asset, asset.id);
    expect(props.setMode).toHaveBeenCalledTimes(2);
  });

  it("applies Image and Video launches after an asynchronous preference restore remount", async () => {
    const image = imageProps();
    const video = videoProps();
    const imageLaunch = { id: "image-preference-restore", view: "Image", assetId: asset.id, mode: "edit_image", model: flux.id };
    const videoLaunch = { id: "video-preference-restore", view: "Video", assetId: asset.id, mode: "image_to_video" };
    const render = (preferencesHydrated) => act(async () => root.render(<>
      <ImageProbe {...image} studioLaunch={imageLaunch} preferencesHydrated={preferencesHydrated}
        selectedAsset={asset} selectedAssetEditableSourceId={asset.id} />
      <VideoProbe {...video} launchRequest={videoLaunch} preferencesHydrated={preferencesHydrated} selectedAsset={asset} />
    </>));
    await render(false);
    expect(image.setMode).not.toHaveBeenCalled();
    expect(image.setSelectedPoseIds).not.toHaveBeenCalled();
    expect(video.setMode).not.toHaveBeenCalled();
    await act(async () => root.unmount());
    root = createRoot(container);
    await render(true);
    expect(image.setMode).toHaveBeenCalledExactlyOnceWith("edit_image");
    expect(image.setModel).toHaveBeenCalledExactlyOnceWith(flux.id);
    expect(image.changeSourceAssetId).toHaveBeenCalledExactlyOnceWith(asset.id, false);
    expect(video.setMode).toHaveBeenCalledExactlyOnceWith("image_to_video");
    await act(async () => root.unmount());
    root = createRoot(container);
    await render(true);
    expect(image.setMode).toHaveBeenCalledTimes(1);
    expect(video.setMode).toHaveBeenCalledTimes(1);
  });

  it("preserves deferred FLUX.3 catalog binding without replaying the source launch", async () => {
    const props = imageProps();
    const launch = { id: "image-catalog-once", view: "Image", assetId: asset.id, mode: "edit_image", model: flux.id };
    const render = (models, model, mode, sourceAssetId) => act(async () => root.render(
      <ImageProbe {...props} studioLaunch={launch} models={models} model={model} mode={mode}
        sourceAssetId={sourceAssetId} selectedAsset={asset} selectedAssetEditableSourceId={asset.id} />,
    ));
    await render([ordinary], ordinary.id, "text_to_image", "");
    expect(props.changeSourceAssetId).toHaveBeenCalledTimes(1);
    await render([ordinary], flux.id, "edit_image", asset.id);
    await render([ordinary, flux], flux.id, "edit_image", asset.id);
    expect(props.setReferenceAssetIds).toHaveBeenCalledExactlyOnceWith([asset.id]);
    expect(props.changeSourceAssetId).toHaveBeenCalledTimes(1);
  });

  it("waits for video asset selection and does not restore the old explicit mode on reselection", async () => {
    const props = videoProps();
    const launch = { id: "video-source-once", view: "Video", assetId: asset.id, mode: "image_to_video" };
    const render = (launchRequest, selectedAsset) => act(async () => root.render(
      <VideoProbe {...props} launchRequest={launchRequest} selectedAssetId={selectedAsset?.id ?? asset.id} selectedAsset={selectedAsset} />,
    ));
    await render(launch, null);
    expect(props.setMode).not.toHaveBeenCalled();
    await render(launch, asset);
    expect(props.setMode).toHaveBeenCalledExactlyOnceWith("image_to_video");
    expect(props.setSourceAssetOrigin).toHaveBeenLastCalledWith("explicit");
    await render(launch, other);
    await render(launch, asset);
    expect(props.setMode).toHaveBeenCalledTimes(1);
    expect(props.setSourceAssetOrigin).toHaveBeenLastCalledWith("ambient");
    await render({ ...launch, id: "video-source-new" }, asset);
    expect(props.setMode).toHaveBeenCalledTimes(2);
    expect(props.setSourceAssetOrigin).toHaveBeenLastCalledWith("explicit");
  });
});
