import React from "react";
import { Stage, Layer, Group, Image as KonvaImage, Line, Rect, Transformer } from "react-konva";
import { activeLayerOf, identityTransform } from "../../imageLayers.js";
import { cropOverlayRects } from "./geometry.js";
import { MIN_CROP_PX } from "./metadata.jsx";
import { boxFillStyle, MIN_BOX_PX } from "./boxGeometry.js";
import { konvaColorFilter } from "./colorGradeMath.js";

export function EditorCanvasStage({
  working, tool, stageSize, view,
  setView, handleStagePointerDown, handleStagePointerMove, handleStagePointerUp,
  handleWheel, maskCutoutPreview, suppressedDuringPreview, hiddenDuringPreview,
  colorGradeTool, imageNodeRef, commitActiveLayerTransform, deAiTool,
  deAiNodeRef, layerTransformerRef, cropRect, handleCropDragEnd,
  handleCropTransformEnd, cropRectRef, ratioKey, transformerRef,
  maskTool, boxesTool,
}) {
  const { colorAdjust, colorMode, levels, curves } = colorGradeTool;
  const { maskMode, maskLines, maskOverlay, maskCoordinateSpace, maskSubTool, selectDraft } = maskTool;
  const { boxes, selectedBoxId, setSelectedBoxId, registerBoxNode, handleBoxDragEnd, handleBoxTransformEnd, boxDraft, boxColor, boxTransformerRef } = boxesTool;
  return (
    <Stage
      draggable={tool !== "crop" && tool !== "boxes" && tool !== "transform" && tool !== "cutout" && !maskMode}
      height={stageSize.height}
      onDragEnd={(event) => {
        if (event.target !== event.target.getStage()) return;
        const stage = event.target.getStage();
        setView((prev) => ({ ...prev, x: stage.x(), y: stage.y() }));
      }}
      onMouseDown={handleStagePointerDown}
      onMouseMove={handleStagePointerMove}
      onMouseUp={handleStagePointerUp}
      onTouchStart={handleStagePointerDown}
      onTouchMove={handleStagePointerMove}
      onTouchEnd={handleStagePointerUp}
      onWheel={handleWheel}
      scaleX={view.scale}
      scaleY={view.scale}
      width={stageSize.width}
      x={view.x}
      y={view.y}
    >
      <Layer>
        {/* Editor layers (sc-6117): one <KonvaImage> per raster layer, bottom→top,
            honoring per-layer visibility / opacity / blend / transform. The ACTIVE
            layer carries the color-grade filter + the cached node ref (the live
            preview) — multi-layer creation + selection arrive with sc-6118/6119. */}
        {working.layers.map((layer) => {
          const isActive = layer.id === working.activeLayerId;
          const t = layer.transform;
          return (
            <KonvaImage
              key={layer.id}
              globalCompositeOperation={layer.blendMode}
              height={layer.image.naturalHeight}
              image={isActive && maskCutoutPreview?.layerId === layer.id
                ? maskCutoutPreview.image
                : layer.image}
              name="editor-image"
              opacity={layer.opacity}
              rotation={t.rotation}
              scaleX={t.scaleX}
              scaleY={t.scaleY}
              visible={layer.visible && !suppressedDuringPreview.has(layer.id) && !hiddenDuringPreview.includes(layer)}
              width={layer.image.naturalWidth}
              x={t.x}
              y={t.y}
              {...(isActive
                ? {
                    colorAdjust,
                    gradeMode: colorMode,
                    gradeLevels: levels,
                    gradeCurves: curves,
                    filters: [konvaColorFilter],
                    ref: imageNodeRef,
                  }
                : {})}
              {...(isActive && tool === "transform"
                ? { draggable: true, onDragEnd: commitActiveLayerTransform, onTransformEnd: commitActiveLayerTransform }
                : {})}
            />
          );
        })}
        {deAiTool.deAiPreview ? (
          <KonvaImage
            globalCompositeOperation={deAiTool.deAiPreview.blendMode}
            image={deAiTool.deAiPreview.canvas}
            listening={false}
            ref={deAiNodeRef}
          />
        ) : null}
        {tool === "transform" ? (
          // Per-layer transform (sc-6120): move / scale / rotate the active layer.
          <Transformer anchorSize={8} borderStroke="#ffffff" ref={layerTransformerRef} rotateEnabled />
        ) : null}
        {tool === "crop" && cropRect ? (
          <>
            {cropOverlayRects(working.width, working.height, cropRect).map((rect, index) => (
              <Rect
                key={index}
                fill="rgba(0,0,0,0.55)"
                height={rect.height}
                listening={false}
                width={rect.width}
                x={rect.x}
                y={rect.y}
              />
            ))}
            <Rect
              draggable
              fill="rgba(255,255,255,0.01)"
              height={cropRect.height}
              onDragEnd={handleCropDragEnd}
              onTransformEnd={handleCropTransformEnd}
              ref={cropRectRef}
              stroke="#ffffff"
              strokeScaleEnabled={false}
              strokeWidth={2}
              width={cropRect.width}
              x={cropRect.x}
              y={cropRect.y}
            />
            <Transformer
              anchorSize={8}
              borderStroke="#ffffff"
              boundBoxFunc={(oldBox, newBox) =>
                newBox.width < MIN_CROP_PX || newBox.height < MIN_CROP_PX ? oldBox : newBox
              }
              enabledAnchors={
                ratioKey === "free"
                  ? ["top-left", "top-center", "top-right", "middle-left", "middle-right", "bottom-left", "bottom-center", "bottom-right"]
                  : ["top-left", "top-right", "bottom-left", "bottom-right"]
              }
              keepRatio={ratioKey !== "free"}
              ref={transformerRef}
              rotateEnabled={false}
            />
          </>
        ) : null}
      </Layer>
      {maskMode && (maskLines.length || maskOverlay) ? (
        // Isolated layer so the eraser's destination-out clears only the mask
        // overlay, never the image beneath it. The smart-select base (sc-3751)
        // renders first, with the brush strokes (and their erases) composited on top.
        // Cutout masks are active-bitmap coordinates and mirror its transform;
        // AI Edit masks remain document coordinates to align with composite
        // staging and outpaint, including transformed/multi-layer documents.
        <Layer listening={false}>
          {(() => {
            const active = activeLayerOf(working);
            const t = maskCoordinateSpace === "layer"
              ? active?.transform ?? identityTransform()
              : identityTransform();
            return (
              <Group rotation={t.rotation} scaleX={t.scaleX} scaleY={t.scaleY} x={t.x} y={t.y}>
                {maskOverlay ? (
                  <KonvaImage height={maskOverlay.height} image={maskOverlay} width={maskOverlay.width} x={0} y={0} />
                ) : null}
                {maskLines.map((line, index) => (
                  <Line
                    globalCompositeOperation={line.erase ? "destination-out" : "source-over"}
                    key={index}
                    lineCap="round"
                    lineJoin="round"
                    points={line.points}
                    stroke="rgba(255,40,120,0.5)"
                    strokeWidth={line.size}
                  />
                ))}
              </Group>
            );
          })()}
        </Layer>
      ) : null}
      {(tool === "edit" || tool === "cutout") && maskMode && maskSubTool === "select" && selectDraft ? (
        // Live smart-select box preview (sc-3751), image-pixel coords like the crop rect.
        <Layer listening={false}>
          {(() => {
            const t = maskCoordinateSpace === "layer"
              ? activeLayerOf(working)?.transform ?? identityTransform()
              : identityTransform();
            return (
              <Group rotation={t.rotation} scaleX={t.scaleX} scaleY={t.scaleY} x={t.x} y={t.y}>
                <Rect
                  dash={[8, 6]}
                  fill="rgba(255,40,120,0.12)"
                  height={selectDraft.height}
                  stroke="rgba(255,40,120,0.9)"
                  strokeWidth={2 / view.scale}
                  width={selectDraft.width}
                  x={selectDraft.x}
                  y={selectDraft.y}
                />
              </Group>
            );
          })()}
        </Layer>
      ) : null}
      {tool === "boxes" ? (
        // Box layout overlay (sc-6090): colored rects + a transformer on the
        // selected box + the dashed live-draw preview. Image-pixel coords, so
        // it pans/zooms with the canvas like the crop rect and mask.
        <Layer>
          {boxes.map((box) => (
            <Rect
              draggable
              fill={boxFillStyle(box.color, 0.18)}
              height={box.rect.height}
              key={box.id}
              name="layout-box"
              onClick={() => setSelectedBoxId(box.id)}
              onDragEnd={(event) => handleBoxDragEnd(box.id, event)}
              onMouseDown={() => setSelectedBoxId(box.id)}
              onTap={() => setSelectedBoxId(box.id)}
              onTransformEnd={(event) => handleBoxTransformEnd(box.id, event)}
              ref={(node) => registerBoxNode(box.id, node)}
              stroke={box.color}
              strokeScaleEnabled={false}
              strokeWidth={selectedBoxId === box.id ? 3 : 2}
              width={box.rect.width}
              x={box.rect.x}
              y={box.rect.y}
            />
          ))}
          {boxDraft ? (
            <Rect
              dash={[6, 4]}
              fill={boxFillStyle(boxColor, 0.18)}
              height={boxDraft.height}
              listening={false}
              stroke={boxColor}
              strokeScaleEnabled={false}
              strokeWidth={2}
              width={boxDraft.width}
              x={boxDraft.x}
              y={boxDraft.y}
            />
          ) : null}
          <Transformer
            anchorSize={8}
            borderStroke="#ffffff"
            boundBoxFunc={(oldBox, newBox) =>
              newBox.width < MIN_BOX_PX || newBox.height < MIN_BOX_PX ? oldBox : newBox
            }
            ref={boxTransformerRef}
            rotateEnabled={false}
          />
        </Layer>
      ) : null}
    </Stage>
  );
}
