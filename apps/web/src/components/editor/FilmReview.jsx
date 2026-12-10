import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { listFilmRuns } from "../../api/films.js";
import { HelpLink } from "../../help/HelpLink.jsx";
import { AssetMedia, assetCanRenderAsVideo } from "../assetMedia.jsx";
import {
  analyzeFilmTake,
  decideFilmTake,
  getFilmReview,
  repairFilmTake,
  replaceFilmTake,
  swapFilmTake,
} from "../../api/filmReview.js";

const TOPICS = ["identity", "object_state", "action_completion", "spatial_continuity", "cut_continuity"];
const FRAME_SCOPES = ["first", "last", "all", "any"];
const DEFAULT_ACTION_QUESTION = "Does the final frame show the authored action completed? Answer yes or no.";

function ReviewFindings({ review }) {
  const observations = review.observations ?? [];
  return <section aria-label={`${review.shotId} assistive findings`} className="ve-film-review-findings">
    <strong>Review of attempt {review.attempt}</strong>
    {review.stop ? <p>Review stopped early: {review.stop}</p> : null}
    {observations.length ? <ul>{observations.map((observation) => {
      const timedOut = /^(answer|startup|review)_timeout:/.test(observation.note ?? "");
      const startupTimedOut = observation.note?.startsWith("startup_timeout:");
      const reviewTimedOut = observation.note?.startsWith("review_timeout:");
      const answerLimit = timedOut ? observation.note.match(/max(?:Answer|Startup)?Seconds is (\d+)s/)?.[1] : null;
      const label = timedOut ? (startupTimedOut ? "Model startup timed out" : reviewTimedOut ? "Review time limit reached" : "Analysis timed out") : ({ match: "Matches the intended state", mismatch: "Possible mismatch", unobserved: "Could not determine" }[observation.verdict] ?? "Could not determine");
      return <li key={observation.questionId}>
        <strong>{label}</strong>
        <p>Expected: {observation.intended}</p>
        <p>Question: {observation.question}</p>
        {observation.questionId === `${review.shotId}_action` && observation.question === DEFAULT_ACTION_QUESTION ? <p>This older review did not include the intended state in the model's question. Analyze again to check it with that context.</p> : null}
        {observation.observed ? <p>Model answer: {observation.observed}</p> : null}
        {observation.verdict === "mismatch" ? <p>The answer conflicts with the expected state. It does not identify which part is wrong unless the model explains it below.</p> : null}
        {timedOut ? <>
          <p>No answer arrived{answerLimit ? ` within the ${answerLimit}-second limit` : " before the time limit"}. {startupTimedOut ? "The model did not finish queuing and loading in time." : reviewTimedOut ? "The overall review budget was exhausted." : "No usable answer was returned."} No conclusion was reached.</p>
          <p>Retry analysis or increase the relevant limit for a future run.</p>
          <details><summary>Timeout details</summary><p>{observation.note}</p></details>
        </> : observation.note ? <p>Reason: {observation.note}</p> : null}
        {(observation.answers ?? []).map((answer, index) => {
          const frame = review.frames?.find((item) => item.id === answer.frameId);
          return <p key={`${answer.frameId}-${index}`}>Frame {answer.frameId}{Number.isFinite(frame?.timestampSeconds) ? ` at ${frame.timestampSeconds.toFixed(2)}s` : ""}: “{answer.answer}”</p>;
        })}
        {!observation.observed && !observation.note ? <p>The model did not provide a usable answer to this question.</p> : null}
      </li>;
    })}</ul> : review.mismatches?.length ? <ul>{review.mismatches.map((flag) => <li key={`${flag.questionId}-${flag.severity}`}><strong>{flag.severity === "unobserved" ? "Could not determine" : "Possible mismatch"}</strong><p>Expected: {flag.intended}</p><p>Model answer: {flag.observed}</p></li>)}</ul> : <p>No question results were recorded. This does not establish that the take matches the intended state.</p>}
    <p>Model answers are advisory. Open review frames to check the evidence before changing a take.</p>
  </section>;
}

function list(value) {
  return value.split(",").map((item) => item.trim()).filter(Boolean);
}

function defaultQuestion(shot) {
  return {
    id: `${shot.id}_action`,
    topic: "action_completion",
    intended: shot.endState || shot.beat || "Intended end state",
    ask: DEFAULT_ACTION_QUESTION,
    expect: ["yes"],
    contradict: ["no"],
    frames: "last",
    mustObserve: true,
    acrossCut: false,
  };
}

export function normalizedPlan(draft) {
  const current = draft.reviewPlan ?? {};
  const shots = current.shots && typeof current.shots === "object" ? structuredClone(current.shots) : {};
  for (const shot of draft.productionPlan.shots) {
    if (!(shot.id in shots)) shots[shot.id] = { questions: [defaultQuestion(shot)] };
    for (const question of shots[shot.id].questions ?? []) {
      if (question.id === `${shot.id}_action` && question.ask === DEFAULT_ACTION_QUESTION && ["Closing state", "Intended end state", ""].includes(question.intended?.trim() ?? "")) {
        question.intended = shot.endState || shot.beat || "Intended end state";
      }
    }
  }
  return {
    schemaVersion: current.schemaVersion ?? 1,
    id: current.id ?? `${draft.id}-review`,
    version: current.version ?? 1,
    description: current.description || "",
    sampling: { positions: current.sampling?.positions ?? [0.1, 0.5, 0.9] },
    limits: {
      maxSeconds: current.limits?.maxSeconds ?? 180,
      maxFramesPerShot: current.limits?.maxFramesPerShot ?? 3,
      maxQuestionsPerShot: current.limits?.maxQuestionsPerShot ?? 8,
      maxAnswerSeconds: current.limits?.maxAnswerSeconds ?? 30,
      maxStartupSeconds: current.limits?.maxStartupSeconds ?? 120,
      maxNewTokens: current.limits?.maxNewTokens ?? 192,
      // The memory budget default is the API's (`film_review::DEFAULT_MAX_MEMORY_GB`, served in the
      // draft's review plan). Never invent one here: an unserved value stays absent, so the field
      // reads empty and the server applies its own default to the submitted plan.
      ...(Number.isFinite(current.limits?.maxMemoryGb) ? { maxMemoryGb: current.limits.maxMemoryGb } : {}),
    },
    shots,
    uncertainBelow: Number.isFinite(current.uncertainBelow) ? current.uncertainBelow : 0.5,
  };
}

export function FilmReview({ active = true, draft, focusShotId = "", onChange, projectId, refreshTimelines, refreshFilmTimeline, runControllerActive = false, runLocatorId = "", runSnapshot = null, onRunChange, beginRunMutation, endRunMutation, setNotice, setSelectedTimelineId, token }) {
  const [runId, setRunId] = useState("");
  const [visible, setVisible] = useState(() => !document.hidden);
  useEffect(() => {
    const changed = () => setVisible(!document.hidden);
    document.addEventListener("visibilitychange", changed);
    return () => document.removeEventListener("visibilitychange", changed);
  }, []);
  const [view, setView] = useState(null);
  const rootRef = useRef(null);
  const [pending, setPending] = useState(false);
  const [reasons, setReasons] = useState({});
  const refreshRequest = useRef(0);
  const actionController = useRef(null);
  const reviewController = useRef(null);
  const actionLease = useRef(null);
  const selectionRef = useRef(runLocatorId);
  selectionRef.current = runLocatorId;
  useEffect(() => {
    setPending(false);
    return () => {
      actionController.current?.abort();
      if (actionLease.current != null) endRunMutation?.(actionLease.current);
      actionLease.current = null;
    };
  }, [projectId, draft.id, runLocatorId, endRunMutation]);
  const plan = useMemo(() => normalizedPlan(draft), [draft]);

  const refresh = useCallback(async (signal) => {
    if (!projectId || !draft.id) return;
    const requestId = ++refreshRequest.current;
    try {
      let locatorId = runLocatorId;
      if (!locatorId) {
        const runs = await listFilmRuns(projectId, token, { signal });
        const latest = runs.find((item) => item.locator.draftId === draft.id && item.record);
        if (signal?.aborted || refreshRequest.current !== requestId) return;
        if (!latest) {
          setRunId("");
          setView(null);
          return;
        }
        locatorId = latest.locator.id;
      }
      const next = await getFilmReview(projectId, locatorId, token, { signal });
      if (signal?.aborted || refreshRequest.current !== requestId) return;
      setRunId(locatorId);
      setView(next);
    } catch (error) {
      if (!signal?.aborted && refreshRequest.current === requestId) setNotice(error.message);
    }
  }, [draft.id, projectId, runLocatorId, setNotice, token]);

  // Active snapshots refresh review progress; identical terminal snapshots do not restart reads.
  const reviewFeedRevision = runSnapshot?.controllerActive ? runSnapshot : JSON.stringify(runSnapshot);
  useEffect(() => {
    if (!active || !visible || pending) return undefined;
    const controller = new AbortController();
    reviewController.current = controller;
    refresh(controller.signal);
    return () => { controller.abort(); refreshRequest.current += 1; };
  }, [active, visible, pending, refresh, runControllerActive, reviewFeedRevision]);

  // A hand-off from a timeline clip names its shot; bring that shot's takes into view.
  const focusedShotLoaded = Boolean(focusShotId && view?.run?.record?.shots?.some((shot) => shot.shotId === focusShotId));
  useEffect(() => {
    if (!active || !focusedShotLoaded) return;
    [...(rootRef.current?.querySelectorAll(".ve-film-review-shot") ?? [])]
      .find((node) => node.dataset.shotId === focusShotId)?.scrollIntoView?.({ block: "start" });
  }, [active, focusShotId, focusedShotLoaded]);

  function changePlan(mutator) {
    onChange((next) => {
      next.reviewPlan = normalizedPlan(next);
      mutator(next.reviewPlan);
    });
  }

  async function mutate(action, message, { refreshCut = false } = {}) {
    if (!runId) return;
    actionController.current?.abort();
    if (actionLease.current != null) endRunMutation?.(actionLease.current);
    const selection = selectionRef.current;
    const lease = beginRunMutation?.();
    actionLease.current = lease ?? null;
    reviewController.current?.abort();
    refreshRequest.current += 1;
    const controller = new AbortController();
    actionController.current = controller;
    setPending(true);
    try {
      const next = await action(controller.signal);
      if (controller.signal.aborted || selectionRef.current !== selection) return;
      if (refreshCut && next?.run?.record?.timeline?.timelineId) {
        await refreshFilmTimeline?.([], controller.signal, { force: true, timelineId: next.run.record.timeline.timelineId });
      }
      if (controller.signal.aborted || selectionRef.current !== selection) return;
      if (next?.run && onRunChange?.(next.run, { select: true, actionSelection: selection }) === false) return;
      setView(next);
      setNotice(message);
    } catch (error) {
      if (!controller.signal.aborted && selectionRef.current === selection) setNotice(error.message);
    } finally {
      if (lease != null) endRunMutation?.(lease);
      if (actionLease.current === lease) actionLease.current = null;
      if (!controller.signal.aborted && selectionRef.current === selection) setPending(false);
    }
  }

  async function openTimeline(timelineId) {
    if (!timelineId) return;
    await refreshTimelines(projectId);
    setSelectedTimelineId(timelineId);
  }

  const analysisActive = Boolean(view?.run?.controllerActive && view.run.controllerOwner === `api-review:${runId}`);
  const analysisStatus = "Analyzing selected takes. Take changes are temporarily disabled while analysis runs.";
  const disabledReason = analysisActive ? analysisStatus : view?.actionDisabledReason || (pending ? "A review action is being saved." : "");
  const assetsById = new Map((view?.takeAssets ?? []).map((asset) => [asset.id, asset]));
  const observationsByShot = new Map();
  for (const observation of view?.observations ?? []) {
    const items = observationsByShot.get(observation.shotId) ?? [];
    items.push(observation);
    observationsByShot.set(observation.shotId, items);
  }

  return (
    <section aria-labelledby="film-review-heading" className="ve-film-section ve-film-review" ref={rootRef}>
      <div className="ve-film-section-heading">
        <div>
          <h3 id="film-review-heading">Review</h3>
          <p>Runs pin questions. Findings stay advisory.</p>
        </div>
      </div>

      <details>
        <summary>Review questions, frames, and limits</summary>
        <fieldset className="ve-film-review-plan">
          <legend>Future-run review plan</legend>
          <label>Description<input value={plan.description} onChange={(event) => changePlan((next) => { next.description = event.target.value; })} /></label>
          <label>Frame positions (0–1, comma separated)<input aria-label="Review frame positions" value={plan.sampling.positions.join(", ")} onChange={(event) => changePlan((next) => { next.sampling.positions = list(event.target.value).map(Number); })} /></label>
          {[
            ["maxSeconds", "Maximum seconds", 1], ["maxFramesPerShot", "Maximum frames per shot", 1],
            ["maxQuestionsPerShot", "Maximum questions per shot", 1], ["maxStartupSeconds", "Maximum model startup seconds", 1], ["maxAnswerSeconds", "Maximum answer seconds", 1],
            ["maxNewTokens", "Maximum answer tokens", 1], ["maxMemoryGb", "Maximum memory (GB)", 0.1],
          ].map(([field, label, step]) => <label key={field}>{label}<input min={step} step={step} type="number" value={plan.limits[field] ?? ""} onChange={(event) => changePlan((next) => { next.limits[field] = Number(event.target.value); })} /></label>)}
          <label>Uncertain below<input aria-label="Review uncertainty threshold" max="0.99" min="0" step="0.01" type="number" value={plan.uncertainBelow} onChange={(event) => changePlan((next) => { next.uncertainBelow = Number(event.target.value); })} /></label>
        </fieldset>
        {Object.entries(plan.shots).map(([shotId, spec]) => (
          <article className="ve-film-review-questions" key={shotId}>
            <header><strong>{shotId}</strong><button onClick={() => changePlan((next) => next.shots[shotId].questions.push({ ...defaultQuestion(draft.productionPlan.shots.find((shot) => shot.id === shotId) ?? {}), id: `question-${next.shots[shotId].questions.length + 1}` }))} type="button">Add question</button></header>
            {spec.questions.map((question, index) => (
              <fieldset key={`${question.id}-${index}`}>
                <legend>Question {index + 1}</legend>
                <label>ID<input value={question.id} onChange={(event) => changePlan((next) => { next.shots[shotId].questions[index].id = event.target.value; })} /></label>
                <label>Topic<select value={question.topic} onChange={(event) => changePlan((next) => { next.shots[shotId].questions[index].topic = event.target.value; })}>{TOPICS.map((topic) => <option key={topic}>{topic}</option>)}</select></label>
                <label>Intended state<textarea value={question.intended} onChange={(event) => changePlan((next) => { next.shots[shotId].questions[index].intended = event.target.value; })} /></label>
                <label>Question<textarea aria-label={`${shotId} review question ${index + 1}`} value={question.ask} onChange={(event) => changePlan((next) => { next.shots[shotId].questions[index].ask = event.target.value; })} /></label>
                <label>Matching answers<input value={question.expect.join(", ")} onChange={(event) => changePlan((next) => { next.shots[shotId].questions[index].expect = list(event.target.value); })} /></label>
                <label>Contradicting answers<input value={question.contradict.join(", ")} onChange={(event) => changePlan((next) => { next.shots[shotId].questions[index].contradict = list(event.target.value); })} /></label>
                <label>Frames<select aria-label={`${shotId} question ${index + 1} frames`} value={question.frames} onChange={(event) => changePlan((next) => { next.shots[shotId].questions[index].frames = event.target.value; })}>{FRAME_SCOPES.map((scope) => <option key={scope}>{scope}</option>)}</select></label>
                <label><input checked={Boolean(question.mustObserve)} onChange={(event) => changePlan((next) => { next.shots[shotId].questions[index].mustObserve = event.target.checked; })} type="checkbox" />Unobserved is actionable</label>
                <label><input checked={Boolean(question.acrossCut)} onChange={(event) => changePlan((next) => { next.shots[shotId].questions[index].acrossCut = event.target.checked; })} type="checkbox" />Compare across cut</label>
                <button disabled={spec.questions.length === 1} onClick={() => changePlan((next) => { next.shots[shotId].questions.splice(index, 1); })} type="button">Remove question</button>
              </fieldset>
            ))}
          </article>
        ))}
      </details>

      {!view ? <p>Render a shot to review takes. <HelpLink anchor="review" topic="video-editor" /></p> : (
        <div className="ve-film-review-runs">
          <div className="ve-film-actions">
            <button disabled={Boolean(disabledReason)} onClick={() => mutate((signal) => analyzeFilmTake(projectId, runId, [], token, { signal }), "Assistive review started.")} title={disabledReason} type="button">Analyze selected takes</button>
            <button disabled={!view.run.record?.timeline?.timelineId} onClick={() => openTimeline(view.run.record.timeline.timelineId)} type="button">Open saved cut</button>
            <button disabled={!view.reviewTimelineId} onClick={() => openTimeline(view.reviewTimelineId)} type="button">Open review frames</button>
          </div>
          {analysisActive ? <p role="status">{analysisStatus}</p> : disabledReason ? <p className="ve-film-warning" role="status">Actions unavailable: {disabledReason}</p> : null}
          {["failed", "rejected"].includes(view.reviewOperation?.status) ? <p role="alert">Assistive review failed: {view.reviewOperation.detail}. Correct the problem and analyze again; existing observations may be partial.</p> : null}
          {view.reviewOperation?.status === "running" && !view.run.controllerActive ? <p role="alert">Assistive review was interrupted. Analyze again to complete it; existing observations may be partial.</p> : null}
          {view.run.actionOperation?.status === "failed" ? <p role="alert">{view.run.actionOperation.action} failed: {view.run.actionOperation.detail}. Correct the problem and retry the action.</p> : null}
          <p>{view.assistiveNotice}</p>
          {(view.run.record?.shots ?? []).map((shot) => {
            const selection = view.selections.find((item) => item.shotId === shot.shotId);
            const reviews = observationsByShot.get(shot.shotId) ?? [];
            const repairDisabled = Boolean(disabledReason || selection?.trimConflict) || !shot.attempts.some((attempt) => attempt.take);
            const repairTitle = disabledReason || (selection?.trimConflict ? "Resolve the trim conflict first." : "");
            return (
              <article className={`ve-film-review-shot${focusShotId === shot.shotId ? " focused" : ""}`} data-shot-id={shot.shotId} key={shot.shotId}>
                <header><h4>{shot.shotId}</h4><span className={`ve-film-selection-state ${selection?.state ?? ""}`}>{selection?.state?.replaceAll("_", " ") || "selection unavailable"}</span></header>
                {selection?.trimConflict ? <p className="ve-film-warning">Resolve the trim conflict before using the pending take. Current saved asset: {selection.timelineAssetId || "none"}.</p> : null}
                {shot.needsReview?.length ? <ul className="ve-film-findings">{shot.needsReview.map((flag, index) => <li key={`${flag.raisedAt}-${index}`}>Dependency stale from {flag.sourceShotId} ({flag.dependency}): {flag.reason}</li>)}</ul> : null}
                <div className="ve-film-take-grid">
                  {shot.attempts.filter((attempt) => attempt.take).map((attempt) => {
                    const asset = assetsById.get(attempt.take.assetId);
                    const isGenerationSelected = shot.selectedAttempt === attempt.attempt;
                    const isSavedCut = selection?.timelineAssetId === attempt.take.assetId;
                    const canDecide = isGenerationSelected && isSavedCut && !selection?.trimConflict;
                    const decisionTitle = disabledReason || (!canDecide ? "Use this take in the saved cut first." : "");
                    return (
                      <article className="ve-film-take" key={attempt.attempt}>
                        <header><strong>Attempt {attempt.attempt}</strong><span>{attempt.rejection ? "Rejected" : isSavedCut ? "Current saved cut" : isGenerationSelected ? "Generation selection" : "History"}</span></header>
                        {asset && assetCanRenderAsVideo(asset) ? <AssetMedia aria-label={`${shot.shotId} attempt ${attempt.attempt} preview`} asset={asset} controls preload="metadata" /> : <div className="ve-film-take-missing">Preview unavailable · asset {attempt.take.assetId}</div>}
                        <dl><dt>Asset</dt><dd>{attempt.take.assetId}</dd><dt>Job</dt><dd>{attempt.jobId || "unknown"}</dd><dt>Model</dt><dd>{attempt.take.model}</dd><dt>Seed</dt><dd>{attempt.take.seed ?? "random"}</dd></dl>
                        {attempt.rejection ? <p>Rejected {attempt.rejection.at}: {attempt.rejection.reason}</p> : null}
                        <div className="ve-film-actions">
                          <button disabled={!canDecide || Boolean(disabledReason)} onClick={() => mutate((signal) => decideFilmTake(projectId, runId, shot.shotId, "accept", reasons[shot.shotId] || "Human accepted.", token, { signal }), `${shot.shotId} accepted.`)} title={decisionTitle} type="button">Accept</button>
                          <button disabled={!canDecide || Boolean(disabledReason)} onClick={() => mutate((signal) => decideFilmTake(projectId, runId, shot.shotId, "reject", reasons[shot.shotId] || "Human rejected.", token, { signal }), `${shot.shotId} rejected; history kept.`)} title={decisionTitle} type="button">Reject</button>
                          <button disabled={Boolean(disabledReason) || (isSavedCut && isGenerationSelected)} onClick={() => mutate((signal) => swapFilmTake(projectId, runId, shot.shotId, attempt.take.assetId, token, { signal }), `${shot.shotId} saved cut now uses attempt ${attempt.attempt}.`, { refreshCut: true })} title={disabledReason || (isSavedCut && isGenerationSelected ? "Already selected in the saved cut." : "")} type="button">Use in saved cut</button>
                        </div>
                      </article>
                    );
                  })}
                </div>
                <label>Decision or repair reason<input aria-label={`${shot.shotId} review reason`} value={reasons[shot.shotId] ?? ""} onChange={(event) => setReasons((current) => ({ ...current, [shot.shotId]: event.target.value }))} /></label>
                <div className="ve-film-actions">
                  <button disabled={repairDisabled} onClick={() => mutate((signal) => replaceFilmTake(projectId, runId, shot.shotId, reasons[shot.shotId] || "Replacement requested.", token, { signal }), `${shot.shotId} replacement requested; checking availability.`)} title={repairTitle} type="button">Render one replacement</button>
                  <button disabled={repairDisabled} onClick={() => mutate((signal) => repairFilmTake(projectId, runId, shot.shotId, reasons[shot.shotId] || "Repair requested.", token, { signal }), `${shot.shotId} repair requested; checking availability.`)} title={repairTitle} type="button">Repair from findings</button>
                </div>
                {reviews.map((review) => <ReviewFindings key={review.reviewId} review={review} />)}
                {shot.humanDecision ? <p><strong>Human decision:</strong> {shot.humanDecision.state} attempt {shot.humanDecision.attempt} · {shot.humanDecision.reason}</p> : <p>No human decision.</p>}
              </article>
            );
          })}
          {view.run.record?.decisions?.length ? <details><summary>Decision provenance</summary><ol>{view.run.record.decisions.map((decision, index) => <li key={`${decision.at}-${index}`}>{decision.at} · {decision.action}{decision.shotId ? ` · ${decision.shotId}` : ""}: {decision.detail}</li>)}</ol></details> : null}
        </div>
      )}
    </section>
  );
}
