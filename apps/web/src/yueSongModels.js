// The YuE song-model capability predicates, kept free of the tag-suggestion JSON that yueSong.js
// imports so Node scripts (the help reference generator) can load them. yueSong.js re-exports both.

// A model sings segmented lyrics (backend Capabilities.supports_segmented_lyrics — the six YuE
// checkpoints). Capability-driven, never an id match.
export function isSegmentedSongModel(model) {
  return model?.audio?.supportsSegmentedLyrics === true;
}

// An in-context-learning (`_icl`) checkpoint: a segmented-song model that also conditions on
// ReferenceAudio. Mirrors the API's `icl_model` gate in validate_audio_job_for_model.
export function isIclSongModel(model) {
  const conditioning = Array.isArray(model?.audio?.conditioning) ? model.audio.conditioning : [];
  return (
    isSegmentedSongModel(model) &&
    conditioning.some((kind) => String(kind).toLowerCase() === "referenceaudio")
  );
}
