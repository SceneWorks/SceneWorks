import React from "react";
import { CharacterLookFields } from "../../components/StudioFields.jsx";
import { AssetMedia } from "../../components/assetMedia.jsx";
import { GeneratedOptionDisclosure } from "../../optionPanels/GeneratedOptionControl.jsx";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { IMAGE_CUSTOM_RENDERERS } from "./imageOptionRenderers.jsx";
import { IMAGE_OPTION_REGISTRY } from "../../optionPanels/imageSchema.js";
import { WORKFLOW_POSE_CATEGORY } from "../../poseLibrary.js";

export function ImageCharacterReferences({
  characters, characterId, characterLookId,
  changeCharacterId, setCharacterLookId, flux3LayoutAvailable,
  orderedCharacterReferences, changeReferenceAssetIds, referenceAssetId,
  characterReferenceError, characterReferences, changeReferenceAssetId,
  hideReferenceStrength, referenceStrengthCfg, identityStructure,
  setIpAdapterScale, ipAdapterScale, setControlnetScale,
  controlnetScale, variationStrength, setTrueCfgScale,
  trueCfgScale, viewAngles, setViewAngle,
  viewAngle, poseLibrary, macPoseBlock,
  poseLibraryReplayOpen, setPoseLibraryReplayOpen, selectedPoseIds,
  workflowPoses, loadUserPoses, setSelectedPoseIds,
  faceRestore, setFaceRestore,
}) {
  return (
    <>
      <CharacterLookFields characters={characters} characterId={characterId} lookId={characterLookId}
        onCharacterChange={changeCharacterId} onLookChange={setCharacterLookId} characterPlaceholder="Select character" />
      {flux3LayoutAvailable && !orderedCharacterReferences ? <button className="studio-input-action" type="button"
        onClick={() => changeReferenceAssetIds(referenceAssetId ? [referenceAssetId] : [])}>Edit reference images</button> : null}
      {characterReferenceError ? <p className="inline-warning" role="alert">{characterReferenceError}</p> : null}
      {characterId ? (
        characterReferences.length ? (
          <div className="character-reference-picker span-full">
            <span className="reference-picker-label">Reference identity</span>
            <div className="reference-thumb-row">
              {characterReferences.map((reference) => (
                <button
                  aria-label={`Use ${reference.asset?.displayName ?? reference.assetId} as reference`}
                  aria-pressed={reference.assetId === referenceAssetId}
                  className={reference.assetId === referenceAssetId ? "reference-thumb active" : "reference-thumb"}
                  key={reference.assetId}
                  onClick={() => changeReferenceAssetId(reference.assetId)}
                  title={reference.asset?.displayName ?? reference.assetId}
                  type="button"
                >
                  {reference.asset ? <AssetMedia asset={reference.asset} controls={false} /> : <span>Missing asset</span>}
                </button>
              ))}
            </div>
            {hideReferenceStrength ? null : (
              <label className="reference-strength">
                {referenceStrengthCfg?.label ??
                  (identityStructure ? "Identity strength" : "Reference strength")}
                <input
                  max={referenceStrengthCfg?.max ?? 1}
                  min={referenceStrengthCfg?.min ?? 0}
                  onChange={(event) => setIpAdapterScale(Number(event.target.value))}
                  step={referenceStrengthCfg?.step ?? 0.05}
                  type="range"
                  value={ipAdapterScale}
                />
                <span>{ipAdapterScale.toFixed(2)}</span>
              </label>
            )}
            {identityStructure ? (
              <label className="reference-strength">
                {identityStructure.label ?? "Identity structure"}
                <input
                  max={identityStructure.max ?? 1}
                  min={identityStructure.min ?? 0}
                  onChange={(event) => setControlnetScale(Number(event.target.value))}
                  step={identityStructure.step ?? 0.05}
                  type="range"
                  value={controlnetScale}
                />
                <span>{controlnetScale.toFixed(2)}</span>
              </label>
            ) : null}
            {variationStrength ? (
              <label className="reference-strength">
                {variationStrength.label ?? "Variation"}
                <input
                  max={variationStrength.max ?? 10}
                  min={variationStrength.min ?? 1}
                  onChange={(event) => setTrueCfgScale(Number(event.target.value))}
                  step={variationStrength.step ?? 0.5}
                  type="range"
                  value={trueCfgScale}
                />
                <span>{trueCfgScale.toFixed(2)}</span>
              </label>
            ) : null}
            {viewAngles ? (
              <label className="reference-strength">
                View angle
                <select onChange={(event) => setViewAngle(event.target.value)} value={viewAngle}>
                  <option value="">Match reference</option>
                  {viewAngles.map((angle) => (
                    <option key={angle.id} value={angle.id}>
                      {angle.label}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
            {poseLibrary && macPoseBlock ? (
              <p className="mac-gating-note">{macPoseBlock.text}</p>
            ) : poseLibrary ? (
              <GeneratedOptionDisclosure
                className="pose-library-details"
                onToggle={(event) => setPoseLibraryReplayOpen(event.currentTarget.open)}
                open={poseLibraryReplayOpen || undefined}
                summary={`Pose library${selectedPoseIds.length ? ` · ${selectedPoseIds.length} selected` : ""}`}
              >
                <GeneratedOptionPanel
                  as={React.Fragment}
                  customRenderers={IMAGE_CUSTOM_RENDERERS}
                  items={[
                    {
                      id: "advanced.poses",
                      skipPredicate: true,
                      binding: {
                        extraPoses: workflowPoses,
                        loadUserPoses,
                        onClear: () => setSelectedPoseIds([]),
                        onToggle: (id) =>
                          setSelectedPoseIds((ids) =>
                            ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id],
                          ),
                        selectedIds: selectedPoseIds,
                        preferredCategory: workflowPoses.length ? WORKFLOW_POSE_CATEGORY : null,
                      },
                    },
                    {
                      id: "advanced.faceRestore",
                      skipPredicate: true,
                      binding: {
                        label: "Restore face (sharper identity; off keeps the raw render)",
                        value: faceRestore,
                        onChange: setFaceRestore,
                      },
                    },
                  ]}
                  registry={IMAGE_OPTION_REGISTRY}
                />
                <p className="muted">Selecting poses generates one image per pose (overrides Variations).</p>
              </GeneratedOptionDisclosure>
            ) : null}
            <div className="guidance-strip">
              <strong>Identity from reference</strong>
              <span>
                {identityStructure
                  ? "InstantID holds this person's face from the reference while the prompt drives the scene. Identity strength tunes likeness; Identity structure locks face geometry. Set a View angle to rotate the head (profiles, up/down, diagonals) with identity preserved. Raise Variations and leave the seed blank to explore takes."
                  : variationStrength && hideReferenceStrength
                  ? "Qwen's dual-control architecture (semantic + appearance) carries this reference's subject across new scenes and poses. Variation steers prompt-vs-reference balance: higher = more prompt-driven, lower = closer to the reference. Raise Variations and leave the seed blank to explore takes."
                  : variationStrength
                  ? "This reference's identity is carried across every variation. Reference strength tunes how strongly the reference conditions the result; Variation steers prompt adherence (raise for more variety, lower for closer to the reference). Raise Variations and leave the seed blank to explore takes."
                  : "This reference's identity is carried across every variation. Raise Variations and leave the seed blank to explore different takes."}
              </span>
            </div>
          </div>
        ) : (
          <div className="guidance-strip span-full">
            <strong>No approved reference</strong>
            <span>Approve a reference image for this character in Character Studio to generate identity-preserving variations. Generating now uses the prompt only.</span>
          </div>
        )
      ) : (
        <div className="guidance-strip span-full">
          <strong>Select a character</strong>
          <span>Choose a character with an approved reference image to copy its identity across variations.</span>
        </div>
      )}
    </>
  );
}
