# In-app help system — requirements (approved 2026-12-10)

Status: approved by Michael on 2026-12-10, with the recommended answer for
D1–D4. The CodeGraph feature carries the live copy of these requirements.

## Goal

Every concept, page and function in SceneWorks has help that a user can search,
link to, and reach from where they are. A **Help** page opens from the sidebar,
and a help icon in the top bar opens the help for the page (and the part of the
page) the user is on.

## Current state (2026-12-10)

- The Advanced sidebar has 21 pages in three sections (`ShellChrome.jsx`
  `navSections`). Licenses sits directly below Settings. The Simple UI has its
  own 8-page sidebar (`SimpleShell.jsx` `SIMPLE_SCREENS`) and top bar.
- The app has no URL routing. Pages switch on in-memory `activeView` state;
  `navTo` passes through the page leave guard (`requestPageExit`).
- Existing explanations are scattered: page blurbs in the top bar, ~24
  `InfoTip` tooltips, 26 `ui.tooltip` strings across ~1,800 generated option
  entries, 75 per-model prompt guides (`public/prompt-guides/`), and three
  bundled Markdown guides (`docs/refmods.md`, `docs/film-editor.md`,
  `docs/film-script-writing.md`, served by `vite-plugin-editor-guides.js`).
- The generated option panels carry about 675 distinct control labels (some
  are option values, so the true control count is lower).
- The initial bundle has a hard budget (`bundle-budgets.json`); lazy chunks
  are each capped at 1.1 MB raw.

## Requirements

### Entry points

- **E1 — Help page in the sidebar.** A **Help** item sits directly below
  Settings (above Licenses) in the Advanced sidebar's System section, and
  directly below Settings in the Simple sidebar. It opens the Help home: search
  box, the topic tree, and a Getting Started entry. The top bar shows the title
  "Help" and a one-line blurb.
- **E2 — Context help icon in the top bar.** A question-mark-in-a-circle icon
  button sits in the Advanced top bar and the Simple top bar on every page. Its
  accessible name is "Help for <page name>". Clicking it opens the Help page at
  the topic for the current page and, when the page reports one, the current
  sub-view (tab, mode, tool or dialog).
- **E3 — Context resolution.** Each page reports its active sub-view to the
  shell through one shared hook. A single registry maps
  `(ui mode, page id, sub-view id)` to a topic id and optional section anchor.
  Resolution falls back from sub-view to page topic to Help home; it never
  opens an empty or missing topic.
- **E4 — Return to work.** A help topic opened from the icon shows a
  "Back to <page>" control that returns to the originating page and sub-view.
  Navigation to and from Help goes through the existing page leave guard, so
  unsaved-work prompts still appear.

### Content

- **E5 — Topic files.** Each topic is one Markdown file with front matter:
  `id` (stable, unique), `title`, `kind` (`concept`, `page`, `sub-view`,
  `task`, `reference`), `summary` (one sentence), `keywords`, `related`, and
  `appliesTo` (UI mode and page/sub-view ids). Every heading gets a stable
  anchor.
- **E6 — Coverage.** Topics exist for:
  1. **Getting started:** setup wizard, first workspace, Simple vs Advanced UI,
     first image/video/audio generation.
  2. **Concepts:** workspaces, assets and the trash, jobs/queue/workers, models
     and downloads, quant tiers, license acknowledgment, memory admission and
     memory target, LoRAs, RefMods, presets, styles, characters and likeness,
     datasets and captions, training runs, recipes and replay, workflow
     embedding and sharing, prompt batches, poses and key points, prompt
     guides and prompt refinement.
  3. **Every page:** all 21 Advanced pages, all 8 Simple pages, the setup
     wizard and the first-workspace screen.
  4. **Every sub-view:** each tab, mode, tool and major dialog listed in the
     appendix (for example Image Studio's Text/Edit/With-character modes and
     six settings tabs; Video Studio's 12 modes; the Image Editor's 12 tools;
     the Video Editor's Film steps).
  5. **Every function:** each user action and control on a page or sub-view
     has a named section with an anchor in its topic, by its visible label.
  6. **Generated model options:** each distinct generated control is explained
     once, in a reference topic grouped by studio, with the list of models
     that expose it generated from the option schemas so it stays current.
- **E7 — One source for existing guides.** The three bundled Markdown guides
  become help topics from their current files (not copies), and the per-model
  prompt guides are reachable from a Prompt Guides topic. Existing entry
  points (`RefModGuideLink`, the Video Editor "Guides" button, the studio
  prompt-guide button) keep working.

### Search and linking

- **E8 — Search.** The Help page searches titles, summaries, keywords,
  headings and body text as the user types. Results show the topic title, the
  matching section and a text snippet, ranked by relevance, and open at the
  matching section. Search tolerates prefixes and small typos, works with the
  keyboard alone, and works offline with no network request.
- **E9 — Topic links.** Topics link to other topics and sections by id
  (`help:<topic>#<section>`), and to app pages (`app:<page>`), which navigate
  through the page leave guard.
- **E10 — Links from the app.** A shared `HelpLink` component opens a topic or
  section from anywhere in the UI. `InfoTip` accepts an optional help topic and
  shows a "Learn more" link. Empty states and model-availability gates link to
  the relevant topic.
- **E11 — Addressable help.** While Help is open, the browser address carries
  the topic and section (`#help/<topic>/<section>`), so a remote-browser user
  can bookmark or share it. Loading that address opens the topic. Back and
  forward move between visited topics. This hash routing applies to Help only.

### Quality

- **E12 — Integrity checks in CI.** A test fails when any sidebar page,
  registered sub-view, topic link, `HelpLink`, or `InfoTip` topic points at a
  missing topic or anchor, or when a topic id is duplicated. Adding a page or
  sub-view without help therefore fails CI.
- **E13 — Accurate content.** Each page and sub-view topic is checked against
  the running app: every control the topic names exists with that label, and
  every visible control on that page has a section.
- **E14 — Bundle.** Help content and its search index load only when Help
  first opens. The initial bundle budget does not change; the help chunk fits
  the lazy-chunk budget.
- **E15 — Accessibility and display.** Help works by keyboard and screen
  reader, in light and dark themes and every accent, at phone width (Simple
  UI locked), and in the desktop app and a remote browser.

## Feature acceptance tests

1. From every Advanced and Simple page, the top-bar help icon opens a
   non-empty topic for that page; from each appendix sub-view it opens that
   sub-view's section. Appendix entries marked as always-visible sections are
   part of the page rather than a state of it, so they have a section that
   search and links reach, and the icon opens the page topic.
2. The sidebar Help item sits directly below Settings in both UIs and opens
   Help home.
3. Searching a control label taken from any page (for example "Quant tier",
   "Apply crop", "Clear completed") returns the topic section that explains it.
4. Opening `#help/<topic>/<section>` in a fresh browser tab shows that section.
5. The integrity test passes, and fails when a sidebar page loses its topic.
6. The build's initial bundle size is unchanged within its budget.

## Decisions (approved 2026-12-10)

- **D1 — Full page or side panel for context help.** You asked for the icon
  to bring users to the help section, so E2 opens the Help page. Cost: leaving
  a creative page unmounts it; its controls restore on return and jobs keep
  running, but unsaved editor/timeline work triggers the leave prompt. A side
  panel over the current page avoids that and lets the user read help next to
  the controls. Decided: full Help page as asked, plus the
  "Back to <page>" control (E4).
- **D2 — Where topic files live.** Decided: `docs/help/`, bundled by
  extending the existing `vite-plugin-editor-guides.js`, so the same files
  read correctly on GitHub.
- **D3 — Simple UI topics.** Decided: one topic per capability with a
  "Simple UI" section, instead of separate Simple topics; the Simple help icon
  opens that section.
- **D4 — Search engine.** Decided: MiniSearch (small, no runtime
  dependencies, prefix and fuzzy matching).

## Appendix — sub-views needing their own section

| Page | Sub-views |
|---|---|
| Image Studio | modes Text / Edit / With character; tabs Model & output, LoRAs, RefMods, Style & look, Sampling, Upscale & finish; Batch; dataset batch; prompt tools (Image reference, Structure control, Prompt from image, Refine my prompt, Qwen rewriter, Expand prompt) |
| Video Studio | 12 modes (Create, From video, People groups); tabs Model, Character & LoRAs, RefMods, Style, Sampling; comparison Side by Side / A/B; Refine; Upscale; Replace Person |
| Audio Studio | Speech, Sound FX, Music, Voice Clone; Song Lab (compose, cover, presets, license) |
| Characters | Character, Assets, Angles, Poses, Test tabs; archived view; likeness compare |
| Document Studio | quick-start templates; advanced options |
| Training Studio | New training, Continue training, RefMod (single/batch); run history; Dataset Doctor |
| Data Sets | grid, Training extras; caption filters; Add dialog (File, Asset Library, Character, Dataset); caption, move, rename dialogs |
| Image Editor | Move, Transform, Crop, Upscale, Detail, Color grade, DLSS 5, De-AI, Cutout, AI Edit, Boxes, Depth map; Layers; Properties; keyboard shortcuts |
| Vector Studio | Convert image; Create from prompt |
| Video Editor | Film (start screen, Script, References, Plan, Shots, Review, Sound); Timeline; Media bin (an always-visible section: reached by search and links, not reported as a sub-view) |
| Assets | Assets / Trashcan; type and tag filters; preview; batch operations |
| Dataset Catalogs | create/attach; source, analyzer, processing, storage, lifecycle; curation; video shot editor |
| Pose Library | Poses / Create |
| Key Point Library | Library / Capture / Collections |
| Presets | list; editor sections |
| Models | Image, Video, Audio, Vector, Utility, LoRA, RefMod tabs; linked libraries; checkpoint import |
| Queue | project filter; prioritize; worker cards (an always-visible section: reached by search and links, not reported as a sub-view) |
| Stats | group-by options (an always-visible section: reached by search and links, not reported as a sub-view); run detail |
| Settings | Appearance, Settings, Device, Server tabs |
| Simple UI | Image (Text/Edit), Video (Text/Image), Audio (Music/Speech/SFX), Assets, Models tabs, Queue, Settings, sheets (Size & aspect, LoRA, Prompt guide, Refine; a sheet covers the top-bar icon, so each titled sheet has its own "?" that resolves the screen's sub-views, including the open sheet) |
