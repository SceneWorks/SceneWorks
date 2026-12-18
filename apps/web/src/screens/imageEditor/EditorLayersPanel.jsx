import React from "react";
import { BLEND_MODES } from "../../imageLayers.js";
import { IeChevron, IeEyeOpen, IeEyeOff } from "./metadata.jsx";
import { InlineLayerName } from "./InlineLayerName.jsx";

export function EditorLayersPanel({
  working, layersOpen, setLayersOpen, layerCount, aiOp, addBlankLayer, selectLayer, toggleLayerVisible,
  suppressedLayers, renameLayer, layerOpacityGestureRef, changeLayerOpacity, setLayerBlend, reorderLayer, duplicateLayerById, deleteLayer,
}) {
  const handleLayerOpacityInput = (id, raw) => {
    const start = !layerOpacityGestureRef.current;
    layerOpacityGestureRef.current = true;
    changeLayerOpacity(id, Math.max(0, Math.min(100, Number(raw) || 0)) / 100, start);
  };
  const endLayerOpacityGesture = () => {
    layerOpacityGestureRef.current = false;
  };

  return (
    <aside className="ie-layers" aria-label="Layers">
      <div className="ie-layers-head">
        <button className="ie-layers-title" onClick={() => setLayersOpen((v) => !v)} title="Collapse layers" type="button">
          <span className="ie-acc-chev" data-open={layersOpen}>
            <IeChevron />
          </span>
          <svg fill="none" height="15" stroke="currentColor" strokeLinejoin="round" strokeWidth={2} viewBox="0 0 24 24" width="15">
            <polygon points="12 2 2 7 12 12 22 7 12 2" />
            <polyline points="2 17 12 22 22 17" />
            <polyline points="2 12 12 17 22 12" />
          </svg>
          Layers
          <span className="ie-layers-count">{layerCount}</span>
        </button>
        <button className="ie-btn icon sm ghost" disabled={Boolean(aiOp)} onClick={addBlankLayer} title="Add layer" type="button">
          +
        </button>
      </div>
      {layersOpen ? (
        <div className="ie-layers-list">
          {working.layers
            .map((layer, index) => ({ layer, index }))
            .reverse()
            .map(({ layer, index }) => {
              const isActive = layer.id === working.activeLayerId;
              const pct = Math.round(layer.opacity * 100);
              return (
                <div className="ie-layer" data-active={isActive} key={layer.id} onClick={() => selectLayer(layer.id)}>
                  <div className="ie-layer-row">
                    <button
                      className="ie-layer-vis"
                      onClick={(event) => {
                        event.stopPropagation();
                        toggleLayerVisible(layer.id);
                      }}
                      title={suppressedLayers.has(layer.id)
                        ? "Hide the De-AI result to see this source layer"
                        : "Toggle visibility"}
                      type="button"
                    >
                      {layer.visible ? <IeEyeOpen /> : <IeEyeOff />}
                    </button>
                    {layer.objectUrl ? (
                      <img
                        alt=""
                        className="ie-layer-thumb"
                        src={layer.objectUrl}
                        style={layer.visible && !suppressedLayers.has(layer.id)
                          ? undefined : { opacity: 0.35, filter: "grayscale(1)" }}
                      />
                    ) : (
                      <span className="ie-layer-thumb" />
                    )}
                    <InlineLayerName layer={layer} onRename={renameLayer} />
                    {layer.blendMode && layer.blendMode !== "source-over" ? (
                      <span className="ie-layer-blend">
                        {(BLEND_MODES.find((mode) => mode.value === layer.blendMode)?.label ?? layer.blendMode).slice(0, 4)}
                      </span>
                    ) : null}
                  </div>
                  {isActive ? (
                    <>
                      <div className="ie-layer-op" onClick={(event) => event.stopPropagation()}>
                        <input
                          className="ie-range"
                          max={100}
                          min={0}
                          onBlur={endLayerOpacityGesture}
                          onChange={(event) => handleLayerOpacityInput(layer.id, event.target.value)}
                          onMouseUp={endLayerOpacityGesture}
                          onTouchEnd={endLayerOpacityGesture}
                          type="range"
                          value={pct}
                        />
                        <div className="ie-layer-opnum">
                          <input
                            aria-label={`${layer.name} opacity`}
                            className="ie-input"
                            max={100}
                            min={0}
                            onBlur={endLayerOpacityGesture}
                            onChange={(event) => handleLayerOpacityInput(layer.id, event.target.value)}
                            type="number"
                            value={pct}
                          />
                        </div>
                      </div>
                      <div className="ie-layer-blendsel" onClick={(event) => event.stopPropagation()}>
                        <select
                          aria-label={`${layer.name} blend mode`}
                          className="ie-select"
                          onChange={(event) => setLayerBlend(layer.id, event.target.value)}
                          value={layer.blendMode || "source-over"}
                        >
                          {BLEND_MODES.map((mode) => (
                            <option key={mode.value} value={mode.value}>
                              {mode.label}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div className="ie-chip-row" onClick={(event) => event.stopPropagation()} style={{ marginTop: "8px" }}>
                        <button className="ie-btn sm ghost" disabled={index >= working.layers.length - 1} onClick={() => reorderLayer(layer.id, index + 1)} title="Move up" type="button">
                          ↑
                        </button>
                        <button className="ie-btn sm ghost" disabled={index <= 0} onClick={() => reorderLayer(layer.id, index - 1)} title="Move down" type="button">
                          ↓
                        </button>
                        <button className="ie-btn sm ghost" onClick={() => duplicateLayerById(layer.id)} title="Duplicate" type="button">
                          ⧉
                        </button>
                        <button className="ie-btn sm ghost danger" disabled={working.layers.length <= 1} onClick={() => deleteLayer(layer.id)} title="Delete" type="button">
                          ✕
                        </button>
                      </div>
                    </>
                  ) : null}
                </div>
              );
            })}
        </div>
      ) : null}
    </aside>
  );
}
