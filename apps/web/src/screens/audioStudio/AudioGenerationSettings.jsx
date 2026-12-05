import React from "react";
import { MediaSourcePickerField } from "../../components/AssetPicker.jsx";
import { TierPickerField } from "../../components/generationStudio.jsx";
import { tierLabel } from "../../quantTier.js";
import { YueGenreTags } from "../audioYueControls.jsx";
import { GeneratedOptionControl } from "../../optionPanels/GeneratedOptionControl.jsx";
import { GeneratedOptionPanel } from "../../optionPanels/GeneratedOptionPanel.jsx";
import { AUDIO_OPTION_REGISTRY } from "../../optionPanels/audioSchema.js";
import { buildOptionContext } from "../../optionPanels/predicates.js";

export function AudioGenerationSettings({
  setModel,
  selectedModel,
  pickerModels,
  showVoice,
  setVoice,
  voice,
  voiceGroups,
  showLanguage,
  setLanguage,
  language,
  languages,
  showDuration,
  maxDurationSecs,
  setTargetDurationSecs,
  targetDurationSecs,
  showMusicFields,
  setBpm,
  bpm,
  setMusicalKey,
  musicalKey,
  songModel,
  setSegments,
  segments,
  songTierItems,
  handleTierChange,
  tierSwitching,
  quantTier,
  setGenreTags,
  genreTags,
  setLyrics,
  lyrics,
  showEditModes,
  audioAssets,
  importAsset,
  projectId,
  setSourceAudioAssetId,
  sourceAudioAssetId,
  editModes,
  editMode,
  setEditMode,
  setEditRegionStartSecs,
  editRegionStartSecs,
  setEditRegionEndSecs,
  editRegionEndSecs,
  setEditStrength,
  editStrength,
  validationSummary,
}) {
  const optionContext = buildOptionContext({
    model: selectedModel ?? { type: "audio" },
  });

  const barItems = [
    {
      id: "audio.model",
      skipPredicate: true,
      binding: {
        className: "settings-field settings-field-model",
        value: selectedModel?.id ?? "",
        onChange: setModel,
        /* Models gated on the selected tab: only real generators that serve this mode. */
        options: pickerModels.map((item) => ({
          value: item.id,
          label: item.name ?? item.ui?.label ?? item.id,
        })),
      },
    },
    /* Speech: the voice bank the selected model ships (audio.voices), grouped into
       <optgroup>s by accent + gender (sc-13408). The buckets and their headings are
       capability-driven — straight from voices[].accent / voices[].gender — never a
       hardcoded taxonomy; a flat bank (no accent/gender) renders as bare options. */
    {
      id: "audio.voice",
      visible: Boolean(showVoice),
      skipPredicate: true,
      binding: {
        className: "settings-field settings-field-voice",
        value: voice,
        onChange: setVoice,
        leadingOptions: voiceGroups.map((group) =>
          group.label ? (
            <optgroup key={group.key} label={group.label}>
              {group.voices.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label ?? item.id}
                </option>
              ))}
            </optgroup>
          ) : (
            <React.Fragment key={group.key}>
              {group.voices.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.label ?? item.id}
                </option>
              ))}
            </React.Fragment>
          ),
        ),
      },
    },
    /* Language options the model advertises (audio.languages). */
    {
      id: "audio.language",
      visible: Boolean(showLanguage),
      skipPredicate: true,
      binding: {
        className: "settings-field settings-field-language",
        value: language,
        onChange: setLanguage,
        options: languages,
      },
    },
    /* Length, capped to the model's audio.maxDurationSecs (never a hardcoded ceiling). */
    {
      id: "audio.targetDurationSecs",
      visible: Boolean(showDuration),
      skipPredicate: true,
      binding: {
        className: "settings-field settings-field-duration",
        label: "Length (s)",
        max: maxDurationSecs,
        min: "1",
        step: "1",
        value: targetDurationSecs,
        onChange: setTargetDurationSecs,
      },
    },
    /* Music: optional tempo (BPM) + musical key. Both ride the gen-core AudioParams music
       sub-block ACE-Step reads; cleared ⇒ omitted so the model derives its own. */
    {
      id: "audio.bpm",
      visible: Boolean(showMusicFields),
      skipPredicate: true,
      binding: {
        className: "settings-field settings-field-bpm",
        value: bpm,
        onChange: setBpm,
      },
    },
    {
      id: "audio.musicalKey",
      visible: Boolean(showMusicFields),
      skipPredicate: true,
      binding: {
        className: "settings-field settings-field-key",
        value: musicalKey,
        onChange: setMusicalKey,
      },
    },
    /* YuE (sc-19385): how many lyric sections to render (song length follows this and
       the lyrics, not a duration) and the weight tier. */
    {
      id: "audio.segments",
      visible: Boolean(songModel),
      skipPredicate: true,
      binding: {
        className: "settings-field settings-field-segments",
        value: segments,
        onChange: setSegments,
      },
    },
    {
      key: "song-tier",
      visible: Boolean(songModel && songTierItems.length > 0),
      render: () => (
        <TierPickerField
          className="settings-field settings-field-tier"
          items={songTierItems}
          onChange={handleTierChange}
          tierLabel={tierLabel}
          tierSwitching={tierSwitching}
          title="Which installed weight tier renders the song. Higher precision uses more memory."
          value={quantTier}
        />
      ),
    },
  ];

  return (
    <div className="settings-bar audio-settings-bar">
      <GeneratedOptionPanel
        className="settings-bar-row"
        context={optionContext}
        items={barItems}
        registry={AUDIO_OPTION_REGISTRY}
        validationSummary={validationSummary}
      />

      {songModel ? <YueGenreTags onChange={setGenreTags} tags={genreTags} /> : null}

      {/* Music: optional lyrics (free-form; empty ⇒ instrumental). Rides the AudioParams
          `lyrics` field, distinct from the describe-the-music prompt. */}
      {showMusicFields ? (
        <GeneratedOptionControl
          binding={{
            ariaLabel: "Lyrics",
            className: "settings-field settings-field-lyrics",
            onChange: setLyrics,
            value: lyrics,
          }}
          ctx={optionContext}
          spec={AUDIO_OPTION_REGISTRY.require("audio.lyrics")}
          validationSummary={validationSummary}
        />
      ) : null}

      {/* Music extend/edit SOURCE band (sc-13410) — revealed ONLY when the selected model
          advertises audio.editModes (Conditioning::AudioEdit). Mirrors VideoStudio's
          `studio-source-band`: pick a library audio track + an edit mode the model advertises,
          then (for a bounded inpaint/repaint) a region window. Extend reuses the Length field as
          the new total length. Empty source ⇒ plain text-to-music (the band is optional). */}
      {showEditModes ? (
        <div className="studio-source-band">
          <MediaSourcePickerField
            assets={audioAssets}
            importAsset={importAsset}
            mediaKind="audio"
            projectId={projectId}
            buttonLabel="Select audio"
            changeLabel="Change"
            emptyLabel="No source track selected"
            label="Source track (extend / edit)"
            onChange={setSourceAudioAssetId}
            showCharacters={false}
            value={sourceAudioAssetId}
          />
          <div className="settings-bar-styles">
            <span className="settings-bar-label">Edit</span>
            <div className="preset-chips">
              {editModes.map((value) => (
                <button
                  className={editMode === value ? "preset-chip active" : "preset-chip"}
                  key={value}
                  onClick={() => setEditMode(value)}
                  type="button"
                >
                  {value}
                </button>
              ))}
            </div>
          </div>
          {/* Inpaint / repaint bound a region (seconds) inside the source clip. Extend needs no
              region here — its new total length is the Length field, and the worker begins the
              appended tail at the source clip's own length. */}
          {sourceAudioAssetId && (editMode === "inpaint" || editMode === "repaint") ? (
            <GeneratedOptionPanel
              className="settings-bar-row"
              context={optionContext}
              items={[
                {
                  id: "audio.editRegionStartSecs",
                  skipPredicate: true,
                  binding: {
                    className: "settings-field settings-field-region-start",
                    value: editRegionStartSecs,
                    onChange: setEditRegionStartSecs,
                  },
                },
                {
                  id: "audio.editRegionEndSecs",
                  skipPredicate: true,
                  binding: {
                    className: "settings-field settings-field-region-end",
                    value: editRegionEndSecs,
                    onChange: setEditRegionEndSecs,
                  },
                },
              ]}
              registry={AUDIO_OPTION_REGISTRY}
              validationSummary={validationSummary}
            />
          ) : null}
          {/* Edit strength (0..=1) — an optional weight on the whole AudioEdit, part of the
              Conditioning::AudioEdit contract. Cleared ⇒ the model default; a model that ignores
              it (the ACE-Step turbo) simply falls back to its own behaviour. */}
          {sourceAudioAssetId ? (
            <GeneratedOptionControl
              binding={{
                className: "settings-field settings-field-edit-strength",
                value: editStrength,
                onChange: setEditStrength,
              }}
              ctx={optionContext}
              spec={AUDIO_OPTION_REGISTRY.require("audio.editStrength")}
              validationSummary={validationSummary}
            />
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
