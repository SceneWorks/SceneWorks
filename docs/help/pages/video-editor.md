---
id: video-editor
title: Video Editor
kind: page
summary: Turn a script into planned, rendered shots in Film mode, or cut and extend clips on a timeline.
keywords: [video editor, film, timeline, script, references, plan, shots, review, sound, storyboard, media bin, program monitor, export, guides, trim, bridge, extend, preflight]
related: [video-studio, film-editor-guide, film-script-writing-guide, audio-studio, assets, queue, models, workspaces]
appliesTo:
  - advanced:Editor
  - advanced:Editor/dialog=guides#guides
  - advanced:Editor/mode=film#film-mode
  - advanced:Editor/mode=timeline#timeline-mode
  - advanced:Editor/step=start#starting-out
  - advanced:Editor/step=script#script
  - advanced:Editor/step=references#references
  - advanced:Editor/step=plan#plan
  - advanced:Editor/step=shots#shots
  - advanced:Editor/step=review#review
  - advanced:Editor/step=sound#sound
order: 90
---

Video Editor has two modes that work on the same project assets and the same saved timeline.
**Film** starts from a script or brief, plans shots, renders them and assembles them into a
timeline. **Timeline** is a conventional editor for arranging clips you already have and for
generating extensions and bridges while you cut. Switch between them at any time with the
**Film** and **Timeline** buttons in the **Editor mode** switch. The help icon opens the section
for the Film step you are on, or for Timeline mode.

You need an open workspace. Without one the page reads **Open a project before assembling a
timeline.** See [Workspaces](help:workspaces).

## Guides

The **Guides** button, next to the mode switch, opens a dialog with the written guides that ship
with the app. Choose **Write a script & run your first test** or **Film Editor operator guide** to
read it, and **Close** to leave. The first guide helps you write a small first scene; the
second is the full walk-through of Film mode. Both are also topics here:
[Write a script & run your first test](help:film-script-writing-guide) and
[Film Editor operator guide](help:film-editor-guide). This topic names every control; the guides
explain how to work with them.

## Starting out

Film mode asks **How do you want to start?** while no film draft is open. That includes a project
that has drafts but no timeline yet: the drafts wait under **Continue a film draft** until you
choose one or start a new one.

- **Start from a script** turns prose or a screenplay into a shot plan and renders consistent
  clips in sequence. Choose **New film draft**.
- **Start with a blank timeline** lets you assemble clips you already have, and generate
  extensions or bridges as you cut. Choose **New timeline**, or **Open Timeline** when one
  exists.

If you have earlier drafts, **Continue a film draft** lists them. Both paths end in the same
editable timeline.

## Film mode

Film mode works on one film draft at a time.

1. Write or paste the script under [Script](#script) and extract its beats and dialogue.
2. Optionally add [References](#references) so characters and places stay consistent.
3. Generate a shot plan under [Plan](#plan) and apply it.
4. Check and render the shots under [Shots](#shots).
5. Judge the takes under [Review](#review) and add [Sound](#sound).
6. Open the result in Timeline mode or export it.

The [Film Editor operator guide](help:film-editor-guide) walks through each of these in detail.

### Film bar

The bar at the top holds the draft.

- **Choose a draft** switches between film drafts; **New film draft** starts another.
- **Save draft** saves your edits. Rendering saves first, so a render always uses what you see.
- **Export current cut** exports the timeline made from your rendered shots. It stays disabled
  ("Render a shot to create the film timeline.") until a shot has rendered. The export status
  next to it says when the last export is older than the saved cut, or when audio was dropped.
  See [Export the current saved cut](help:film-editor-guide#export-the-current-saved-cut).
- A run chip shows how far the current render has got.

### Film workflow

The **Film workflow** column lists the six steps with a status for each, such as whether the
script has been extracted or how many shots have rendered. Choose a step to open it; moving
between steps keeps your edits.

### Operations

**Operations** lists the planning and render [jobs](help:jobs-and-queue) of the draft. Progress stays here after you
leave the screen. Pick a run under **Review run**, and use **Cancel**, **Retry start** or
**Resume** on a job that stopped. Follow every job in the [Queue](help:queue) as well.

### Cut

The **Cut** strip under the steps shows each shot of the film in order, coloured **Accepted**,
**Needs decision**, or **Rendering or queued**, with a count of delivered shots. Choose a shot to
jump to it. **Open in Timeline** switches to [Timeline mode](#timeline-mode) on the film's cut.

### Script

**Script** holds the **Film title** and the **Brief**.

- Paste or write your **Original prose or screenplay**, then choose **Extract editable beats
  and dialogue**. Extraction only reads the text; it does not call a model or render anything.
- It fills **Synopsis**, **Visual direction** and **Target duration (seconds)**.
- **Beats** lists the story beats; **Dialogue** lists the spoken lines, each with a **Speaker**
  and a **Line**. Every field stays editable.

With nothing extracted, Beats reads "Extract the script or add a manual shot below." For how to
write a script that plans well, see
[Write a script & run your first test](help:film-script-writing-guide#what-to-write).

### References

**References** is optional; a film can stay script-only. References keep characters, locations,
props and style consistent across shots. See
[References are optional](help:film-editor-guide#references-are-optional).

- To add a reference, choose a **Project image** and **Add asset**, upload one with **Upload
  image**, or choose **Add described role** for a role with no image.
- Give each reference a **Role name**, a **Kind** (**character**, **prop**, **location**,
  **style** or **plate**) and a **Description**.
- **Locator** says which part of the image is meant, such as "the woman on the left". It is
  required when one image backs two roles; see
  [Two roles on one image](help:film-editor-guide#two-roles-on-one-image).
- Tick **Approved** to make a reference usable. **Remove** deletes it from the pack.
- Under bindings, choose a **Shot** and an approved subject, then **Add ordered binding** to
  attach it to that shot. **Up**, **Down** and **Remove** change the order. Unapproved
  references stay in the pack but cannot be bound.
- **Export pack** and **Import pack** move a reference set between drafts.

### Plan

**Plan** turns the brief into a candidate shot plan. It never overwrites your current plan on its
own and never starts rendering.

- **Planning provider** picks who writes the plan: [**Built-in prompt refiner (default)**](help:prompt-refinement#refine-my-prompt),
  **Native Qwen3.8-27B (optional)** or **Saved OpenAI-compatible connection**. When Qwen3.8-27B is
  not installed, **Install Qwen3.8-27B (large download)** downloads it. See
  [Choose a planner](help:film-editor-guide#choose-a-planner).
- **Video model** is the model the plan is written for.
- For an OpenAI-compatible server, pick an existing one under **Saved connection**, or choose
  **Create or choose a connection** there and fill **Connection label**, **Base URL**, **Credential**,
  **Timeout (seconds)** and **Maximum output tokens**, tick **Endpoint supports model listing**
  and **Endpoint supports image input** if they apply, and choose **Save connection**. **Test and
  list models** checks it and fills **Listed model**; **Planner model ID** names the model to use.
  **Data sent when you start external planning** lists what leaves your machine, and a separate
  checkbox allows sending approved reference images.
- **Advanced planning settings** holds **Thinking**, **Run model-specific prompt refinement when
  compiling shots**, **Maximum planner repair rounds** (0 to 5) and **Local planner job timeout
  (seconds)**.
- Choose **Generate candidate plan** (it needs the original script) and **Cancel planning** to
  stop. Review the result under **Generated shot plan**, then choose **Replace current edited
  plan with this candidate** to use it. See
  [Generate and apply a candidate plan](help:film-editor-guide#generate-and-apply-a-candidate-plan).

### Shots

**Shots** is where you check and render the plan.

- **Render choice** picks **Recommended turbo**, **Full quality** or **Custom**, and shows the
  **Effective request** that will be sent.
- **Add shot** adds a shot by hand. **Export production plan** / **Import production plan** and
  **Export compiled plan** / **Import compiled plan** move plans in and out. **Use authored
  prompts** sends your prompts as written.
- **Advanced video and budget settings** holds **Video model**, [**Tier**](help:quant-tiers), **Frames per second**,
  **Default resolution**, [**Adapters**](help:loras) (with **Add LoRA**), **Steps**, **Reference image short
  edge**, **Reference image resize**, the time limits (**Maximum run seconds**, **Maximum shot
  seconds**), **Attempts per shot**, and the **Execution memory budget (GB)** and **Planner memory
  budget (GB)**.
- The ordered shot list has a **Render** checkbox per shot and its state (for example **Not
  rendered**, **Queued**, **Accepted**).

Selecting a shot opens its inspector, with **Move up**, **Move down** and **Remove**:

- **Shot intent and request**: **Shot ID**, **Beat ID**, **Beat / action**, **Framing**,
  **Prompt**, **Negative prompt**, **Duration (seconds)**, **Resolution override**, **Start
  state**, **End state** and **Seed**.
- **Conditioning and continuity**: the conditioning **Mode**, **First frame role**, **Last frame
  role**, **Ordered reference roles**, **Continuity chain from**, **Continuity roles** and
  **Dependencies** (**Add dependency** links this shot to another for conditioning or
  continuity).
- **Dialogue placement** places a line in the shot: **Audio**, **Dialogue**, **Generated picture
  audio**, **Audio role**, **Timeline offset**, **Source in**, **Duration**, **Gain**, **Fade
  in**, **Fade out**, and **Clear placement**.

At the bottom, **Run preflight** shows the exact requests that would be sent, without rendering.
**Render selected shots** saves, runs preflight, and queues the ticked shots only if preflight
passes. Shots render into the saved timeline. See
[Preflight before rendering](help:film-editor-guide#preflight-before-rendering) and
[Render into the editable timeline](help:film-editor-guide#render-into-the-editable-timeline).

### Review

**Review** helps you judge each take. Review runs ask a vision model fixed questions about frames
of a take; the findings are advisory and never change a decision by themselves. Until a shot has
rendered the step reads "Render a shot to review takes."

- **Review questions, frames, and limits** sets the plan for future review runs: a
  **Description**, the **Frame positions** to look at, the time, frame, question, token and
  memory limits, and **Uncertain below** (the confidence under which an answer counts as
  uncertain).
- Each shot can have its own questions (**Add question**), each with an **ID**, **Topic**,
  **Intended state**, **Question**, **Matching answers**, **Contradicting answers**, **Frames**,
  **Unobserved is actionable** and **Compare across cut**.
- **Analyze selected takes** runs the review. **Open saved cut** opens the timeline, and **Open
  review frames** shows the frames the model looked at.
- For each take, **Accept**, **Reject** or **Use in saved cut**, with a reason. **Render one
  replacement** renders a new take; **Repair from findings** renders one that addresses the
  findings. The decision history shows who decided what.

After you render, **Review this shot** and **Edit shot plan** also appear on a selected film clip
in Timeline mode. See [Review and take history](help:film-editor-guide#review-and-take-history).

### Sound

**Sound** adds dialogue and sound beds to the film.

- **Generated picture audio** chooses whether to keep audio that the video model made with the
  picture. **Dialogue bus gain** sets the dialogue level, and **Mute dialogue bus** silences it.
- **Add generated dialogue** adds a line to be spoken. Set its **Role**, **Description**,
  **Dialogue text**, **Voice** and **Speech model**; the line is synthesized when you render, and
  you can preview it on the timeline afterwards.
- Under **Add prerecorded sound**, choose **Project audio**, a **Role** and a **Kind**
  (**dialogue**, **ambience**, **music** or **sfx**), then **Copy into sound pack**.
- **Add ambience bed**, **Add music bed** and **Add sound effect bed** lay a sound under the
  film. Each bed has a **Sound role**, **Gain**, **Muted**, **Timeline start**, **Source in**,
  **Fade in** and **Fade out**, and its own remove button (**Remove ambience bed**, **Remove music
  bed**, **Remove sound effect 1** and so on). **Remove sound** deletes a sound entry from the
  pack.

See [Sound and dialogue](help:film-editor-guide#sound-and-dialogue), and
[Audio Studio](help:audio-studio) for making speech and music.

## Timeline mode

**Timeline** mode edits a saved timeline. With no timeline it reads "Create a timeline to start
editing, or switch to Film to start from a script." and offers **New timeline**, which creates a
16:9, 30 fps timeline.

### Toolbar

- **Select timeline** switches timelines; **New timeline** (+) adds one.
- Undo and redo step through your edits.
- The timecode shows the playhead, with the timeline's name, aspect ratio and frame rate.
- When the timeline came from a film, a chip shows its render progress; choose it to open the
  Film workspace.
- The zoom buttons change the timeline scale.
- The save button saves the timeline. **Export** renders it to a video file; it is disabled on
  an empty timeline. A notice says whether the latest export matches the saved timeline or is
  stale.

### Media bin

The media bin at the upper left has two tabs.

- **Media** lists the workspace's videos, still images and audio. Choose one to add it to the
  timeline. Items made by AI show an **AI** badge. **Show more** loads more items.
- **Assets** lists workspace assets to preview.

With nothing in the workspace it reads **No media**; make clips in
[Video Studio](help:video-studio) or import them in [Assets](help:assets).

### Program monitor

The program monitor in the middle plays the timeline and shows the selected item. Use the
previous edit, play/pause and next edit buttons. Clips made by AI show an **AI clip** badge.

### Generation rail

The panel on the right acts on the selection. Its heading says what is selected (for example
**VIDEO CLIP**, **GAP** or **AUDIO**), and its actions change with it.

- **Image clip**: **Animate** queues an Image → Video render from the still, at the clip's length,
  that replaces it. **Variation** does the same with a new seed. **Send to Video** opens the still
  in Video Studio. **Extract frame** is shown but disabled for stills.
- **Video clip**: **Extend clip** queues an Extend render from the clip; the new clip lands after
  it. **Regenerate** also queues an Extend render from the selected clip, at the same length, and
  replaces the clip with the result; it does not render the clip again from its start. **Variation**
  does the same with a new seed. The earlier asset stays in the item's version history. **Extract
  frame** saves the current frame as an image.
- **Film clip**: **Review this shot** and **Edit shot plan** open it in Film mode.
- **Gap**: **Generate bridge** and **Generate to fill** both render a bridge clip that joins the
  clips on either side; they do the same thing today. **Ripple close gap** removes the gap by
  moving later clips earlier.
- **Audio**: **Regenerate music**, **Match to cut**, **Voiceover** and **Ducking** are shown but
  disabled; they are not connected yet.

The generation settings below the actions apply to these renders:

- **Video model**, and **Quality** (**Draft**, **Balanced**, **Final**). Quality changes the
  step count on Stable Video Diffusion only; other models ignore it.
- **Preset** applies a [saved preset](help:how-presets-work); **Save current settings as a preset** stores the current
  ones under a **Preset name**.
- **Resolution**, **Frame rate** and **Duration (s)**. **Motion** is saved with the request, but no
  video model reads it today.
- [LoRAs](help:loras): add one from the list, set its **Weight**, and remove it with its **×**. **Prompt**
  ("Describe the motion to generate…"), **Seed** (with a randomize button) and **Negative
  prompt**.
- **Advanced** holds the sampler and scheduler, **Scheduler shift**, **Steps**, **Guidance**,
  **Source precision**, the [generation tier](help:quant-tiers#quant-tier) and, on Wan 2.2, **Lightning (4-step)**. See
  [Video Studio model settings](help:video-model-settings) for what each does.
- **Generate** queues the render. Follow it in the [Queue](help:queue).

### Storyboard

The storyboard strip above the timeline shows one key card per clip on the main video track, in
order, with its thumbnail, start time and name. Choosing a key moves the playhead to it and
selects its clip, so the rail then offers that clip's actions.

Between two keys, a pill marks the join. It shows the next clip's length (for example
**▸ 1.8s**) when that clip was made by AI, and **＋ generate** otherwise. The pills are labels
only: nothing in the strip generates motion between keys today, and **＋ generate** does nothing
when chosen. To make a clip that joins two others, leave a gap between them on the timeline and
use **Generate bridge**. The **+** at the end (**Add key image**) is not connected yet and only
shows a notice.

### Timeline tracks

The **TIMELINE** area at the bottom holds the tracks: **V2** (overlay video), **V1** (main video)
and the audio tracks **A1** and up. AI clips are marked in the legend.

- Click the ruler to move the playhead, and a clip to select it.
- **M** mutes an audio track and **S** solos it. Solo is for listening only; export includes all
  unmuted tracks.
- **+ Audio** (tooltip "Add audio track") adds an audio track.
- The visibility toggle on the video tracks does not change preview or export today.
- **Snap** turns snapping on and off, but clips are not dragged on the timeline, so it has no
  effect today. Use the trim fields and move buttons below instead.
- Shots that are still rendering appear as pending clips.

### Clip editing

Selecting a video clip shows **Source in (seconds)** and **Source out (seconds)** with **Apply
trim**, and **Move clip earlier** and **Move clip later** to reorder it.

Selecting an audio clip shows **Timeline start**, **Source in**, **Source out**, **Clip gain**
(0 to 2), **Fade in**, **Fade out**, **Track gain** (0 to 4) and **Mute track**, with **Apply
audio edit** and **Remove audio**.

When a regenerated take is a different length from the clip it replaces, a notice offers
**Keep in-point, shorten end**, **Use full new take** or **Keep current take**.
