---
id: video-editor
title: Video Editor
kind: page
summary: Turn a script into planned, rendered shots in Film mode, or cut and extend clips on a timeline.
keywords: [video editor, film, timeline, script, shots, storyboard, media bin, export, guides, sound]
related: [video-studio, audio-studio, assets, queue, models]
appliesTo:
  - advanced:Editor
order: 90
---

Video Editor has two modes that work on the same project assets and the same saved timeline.
**Film** starts from a script or brief, plans shots, renders them and assembles them into a
timeline. **Timeline** is a conventional editor for arranging clips you already have and for
generating extensions and bridges while you cut. Switch between them at any time with the
**Film** and **Timeline** buttons in the **Editor mode** switch.

You need an open workspace. Without one the page reads **Open a project before assembling a
timeline.**

## Guides

The **Guides** button, next to the mode switch, opens a dialog with the written guides that ship
with the app. Choose **Write a script & run your first test** or **Film Editor operator guide** to
read it, and **Close** to leave. The first guide helps you write a small first scene; the
second is the full walk-through of Film mode. Both are also topics here:
[Write a script & run your first test](help:film-script-writing-guide) and
[Film Editor operator guide](help:film-editor-guide).

## Starting out

With no timeline yet, Film mode asks **How do you want to start?**

- **Start from a script** turns prose or a screenplay into a shot plan and renders consistent
  clips in sequence. Choose **New film draft**.
- **Start with a blank timeline** lets you assemble clips you already have, and generate
  extensions or bridges as you cut. Choose **New timeline**.

If you have earlier drafts, **Continue a film draft** lists them.

## Film mode

Film mode keeps a draft in the bar at the top: pick one under **Choose a draft**, or choose
**New film draft**. **Save draft** saves your edits. **Export current cut** exports the
timeline made from your rendered shots; it is available once a shot has rendered.

The **Film workflow** column lists six steps. Moving between steps keeps your edits.

### Script

**Script** holds the **Film title** and the **Brief**. Paste or write your **Original prose or
screenplay**, then choose **Extract editable beats and dialogue**. That fills **Synopsis**,
**Visual direction** and **Target duration (seconds)**, and lists the **Beats** and
**Dialogue** (each line has a **Speaker** and a **Line**). Every part stays editable.

### References

**References** is optional. It lists the images and descriptions that keep characters,
locations and props consistent across shots. Add an existing image with **Project image** and
**Add asset**, upload one with **Upload image**, or name a role that has no image with **Add
described role**. Each reference has a **Role name**, **Kind**, **Description** and approval
checkbox. Choose **Add ordered binding** to attach an approved subject to a shot. **Export
pack** and **Import pack** move a reference set between drafts.

### Plan

**Plan** turns the brief into a candidate shot plan. Choose a planner: **Built-in prompt
refiner (default)**, **Native Qwen3.8-27B (optional)** (with an **Install Qwen3.8-27B (large
download)** button when it is missing) or **Saved OpenAI-compatible connection**. **Advanced
planning settings** holds options such as the maximum planner repair rounds. Choose **Generate
candidate plan**, review the result under **Generated shot plan**, and choose **Replace
current edited plan with this candidate** to use it. Regenerating never overwrites your
current plan on its own, and never starts rendering.

### Shots

**Shots** is the render control. Each shot has a **Shot ID**, **Beat / action**, **Framing**,
**Prompt**, **Negative prompt**, **Resolution override** and **Start state**; you can reorder
shots with **Move up** and **Move down**. Tick the checkbox on each shot you want to render. **Render
choice** picks **Recommended turbo**, **Full quality** or **Custom**. **Advanced video and
budget settings** holds the video model tier, default resolution, adapters and reference
image resize mode. Export or import the production plan with **Export production plan** and
**Import production plan**.

When you are ready, **Run preflight** shows the exact requests that would be sent, and
**Render selected shots** queues the render. Shots render into the saved timeline. Follow the
job in the [Queue](help:queue), or under **Operations**, which keeps progress after you leave
the screen.

### Review

**Review** helps you judge each take. Review questions and findings are advisory: the model
looks at frames from a take and answers questions you set. Once shots have rendered you can review each take, and
**Open saved cut** jumps to the timeline. After you render,
**Review this shot** and **Edit shot plan** appear on a selected film clip in Timeline mode.

### Sound

**Sound** adds dialogue and sound beds. **Generated picture audio** sets what happens to audio
generated with the picture, and **Dialogue bus gain** sets the dialogue level. **Add generated
dialogue** synthesizes a spoken line with a **Voice** and **Speech model**; under **Add
prerecorded sound**, choose **Project audio**, a **Role** and a **Kind**, then **Copy into
sound pack**. See [Audio Studio](help:audio-studio) for making speech and sound.

## Timeline mode

**Timeline** mode edits the saved timeline.

- The toolbar has a timeline selector (**Select timeline**), **New timeline**, undo and redo,
  zoom buttons, a save button and **Export**. The timeline name and its aspect ratio and frame
  rate are shown beside the timecode.
- The media bin at the upper left has two tabs. **Media** lists clips you can add; choose
  one to add it to a track. **Assets** lists workspace assets to preview. Items made by AI show
  an AI badge.
- The program monitor in the middle plays the timeline and the selected clip, with previous,
  play and next controls.
- The panel at the right generates new media for the selection. What it offers depends on what
  you select. For an image clip: **Animate**, **Send to Video**, **Variation**. For a video
  clip: **Extend clip**, **Regenerate**, **Extract frame**, **Variation**. For a gap:
  **Generate bridge**, **Generate to fill**, **Ripple close gap**.
- The **TIMELINE** area at the bottom shows tracks for overlay video, main video and audio.
  You can toggle visibility, **Mute** and **Solo** a track, and add an audio track. **Snap**
  makes clips snap to edges as you move them. Solo only affects your preview; export includes
  all unmuted tracks.
- Selecting a video clip shows trim fields, **Source in (seconds)** and **Source out
  (seconds)**, with **Apply trim**, **Move clip earlier** and **Move clip later**. Selecting an
  audio clip shows **Timeline start**, **Source in**, **Source out**, **Clip gain**, **Fade
  in**, **Fade out** and **Track gain**, with **Apply audio edit** and **Remove audio**.

When a regenerated take is a different length from the clip it replaces, a notice offers
**Keep in-point, shorten end**, **Use full new take** or **Keep current take**.
