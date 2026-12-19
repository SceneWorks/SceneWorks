import { useEffect, useRef, useState } from "react";
import {
  mergeTrainedLoraOfferDecisions,
  rememberTrainedLoraOfferDecision,
  trainedLoraDecisionsKey,
  trainedLoraOfferCandidate,
} from "./trainedLoraOffer.js";

export function useTrainedLoraOffer({ activeProject, attachCharacterLora, characters, datasetLibraryMode, datasets, jobs, loras, setConfigMessage }) {
  // sc-24815: the "attach this trained LoRA to <character>" offer. An answer is recorded
  // twice — per project in localStorage (survives a reload) and in this Map (survives a
  // blocked or quota-limited store) — and every check unions the two through
  // mergeTrainedLoraOfferDecisions rather than trusting a snapshot. The offer itself is
  // state rather than a derived value so a second run finishing cannot replace a question
  // the user is still reading.
  const trainedLoraDecisionsRef = useRef(new Map());
  const attachingTrainedLoraRef = useRef(false);
  const [trainedLoraOffer, setTrainedLoraOffer] = useState(null);
  const [attachingTrainedLora, setAttachingTrainedLora] = useState(false);
  // Keyed by the job it failed for, so a failure can never caption a different offer —
  // one that replaced it after another window answered, or one in the project the user
  // switched to while the attach was in flight.
  const [trainedLoraOfferError, setTrainedLoraOfferError] = useState(null);
  // Bumped whenever an answer is recorded (here or in another window). Answers live in a
  // ref and in storage, neither of which re-runs the offer effect, so without this a
  // decline would leave the next undecided run hidden until unrelated state changed.
  const [trainedLoraDecisionRevision, setTrainedLoraDecisionRevision] = useState(0);

  // sc-24815 — offer to attach a finished run's adapter back to the character that owns
  // the dataset it trained from. Single-fire is the entire safety story: `attach_lora`
  // mints a fresh character_lora_<hex> id and prepends it per call
  // (crates/sceneworks-core/src/character_store.rs:644), so a second attach is a
  // duplicate rather than an upsert. Four separate things can re-present the same
  // completed job — a re-render, a reload, a project switch, and the fact that BOTH
  // Training panes stay mounted under keep-alive — so every check below reads the
  // per-project answer FRESH (storage ∪ this window's Map) instead of depending on state
  // that a sibling effect could still be stale about. Only the training-mode instance
  // ever asks: the Data Sets pane renders this same component with `datasetLibraryMode`
  // set, and two askers would mean two attaches.
  useEffect(() => {
    // A project switch drops any unanswered offer: the attach acts on the ACTIVE
    // project, so a carried-over question could name a character the new project does
    // not have. Nothing is cached here — the offer effect re-reads decisions per project.
    setTrainedLoraOffer(null);
    setTrainedLoraOfferError(null);
  }, [activeProject?.id]);

  useEffect(() => {
    if (datasetLibraryMode || typeof attachCharacterLora !== "function") {
      return;
    }
    const projectId = activeProject?.id;
    const decided = mergeTrainedLoraOfferDecisions(
      projectId,
      trainedLoraDecisionsRef.current.get(projectId),
    );
    const candidate = trainedLoraOfferCandidate({
      jobs,
      datasets,
      characters,
      loras,
      projectId,
      decidedJobIds: decided,
    });
    // Keep an unanswered question on screen (a second run finishing must not replace
    // it), but replace one that belongs to a project the user has left OR that has since
    // been answered — here, across a project round trip, or in another window.
    setTrainedLoraOffer((current) => {
      if (current && (current.projectId !== projectId || decided.has(current.jobId))) {
        return candidate;
      }
      return current ?? candidate;
    });
  }, [
    activeProject?.id,
    attachCharacterLora,
    characters,
    datasetLibraryMode,
    datasets,
    jobs,
    loras,
    trainedLoraDecisionRevision,
  ]);

  // A second window answering the same run must retire the offer in this one too, or
  // each accept prepends its own link row. Re-running the offer effect does the
  // retiring (it re-reads storage and replaces an answered offer with the next
  // candidate) — nulling the offer here would leave that next run unoffered.
  useEffect(() => {
    const projectId = activeProject?.id;
    if (datasetLibraryMode || !projectId || typeof window === "undefined") {
      return undefined;
    }
    const key = trainedLoraDecisionsKey(projectId);
    function retireIfAnswered(event) {
      if (event?.key && event.key !== key) {
        return;
      }
      setTrainedLoraDecisionRevision((revision) => revision + 1);
    }
    window.addEventListener("storage", retireIfAnswered);
    return () => window.removeEventListener("storage", retireIfAnswered);
  }, [activeProject?.id, datasetLibraryMode]);

  // Records the answer in BOTH places before the offer disappears, so neither a
  // re-render, a project round trip, nor a reload can present the same job id again —
  // including when the storage write itself is what failed.
  function decideTrainedLoraOffer(projectId, jobId) {
    if (!projectId || !jobId) {
      return;
    }
    const session = trainedLoraDecisionsRef.current.get(projectId) ?? new Set();
    session.add(jobId);
    trainedLoraDecisionsRef.current.set(projectId, session);
    rememberTrainedLoraOfferDecision(projectId, jobId);
    setTrainedLoraOffer((current) => (current?.jobId === jobId ? null : current));
    setTrainedLoraOfferError(null);
    setTrainedLoraDecisionRevision((revision) => revision + 1);
  }

  async function acceptTrainedLoraOffer() {
    // A ref, not the state flag: the cost of a second call is a duplicate link row, and a
    // ref cannot be raced by another click that lands before React commits the state.
    if (!trainedLoraOffer || attachingTrainedLoraRef.current) {
      return;
    }
    const offer = trainedLoraOffer;
    attachingTrainedLoraRef.current = true;
    setAttachingTrainedLora(true);
    setTrainedLoraOfferError(null);
    // `attachCharacterLora` reports failure through the shared error channel and
    // resolves to null instead of throwing (useCharacters' withCharacterApi), so the
    // returned character is the only success signal. Anything else keeps the offer up
    // for a retry and records nothing — an adapter that never attached must not be
    // written off as answered.
    const updated = await attachCharacterLora(offer.characterId, offer.payload).catch(() => null);
    attachingTrainedLoraRef.current = false;
    setAttachingTrainedLora(false);
    if (!updated) {
      setTrainedLoraOfferError({
        jobId: offer.jobId,
        message: `Could not attach ${offer.loraName}. Try again, or attach it later from Character Studio.`,
      });
      return;
    }
    setConfigMessage(`Attached ${offer.loraName} to ${offer.characterName} — see its LoRAs panel in Character Studio.`);
    decideTrainedLoraOffer(offer.projectId, offer.jobId);
  }

  function declineTrainedLoraOffer() {
    if (!trainedLoraOffer || attachingTrainedLoraRef.current) {
      return;
    }
    decideTrainedLoraOffer(trainedLoraOffer.projectId, trainedLoraOffer.jobId);
  }

  return { trainedLoraOffer, attachingTrainedLora, trainedLoraOfferError, acceptTrainedLoraOffer, declineTrainedLoraOffer };
}
