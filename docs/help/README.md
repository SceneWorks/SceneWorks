# Writing in-app help topics

Every Markdown file under `docs/help/<group>/` is one help topic. The web build bundles them
into the Help page (`virtual:help-topics`, built by `apps/web/vite-plugin-editor-guides.js`),
and the build fails with a file-and-line message when a topic breaks a rule below. This
README is the only file in `docs/help/` that is not a topic.

## Where topics go

| Folder | Help tree group | Use for |
|---|---|---|
| `getting-started/` | Getting started | First-run screens and first tasks |
| `concepts/` | Concepts | Ideas that span pages (workspaces, quant tiers, LoRAs) |
| `pages/` | Pages | One topic per page; sub-view topics too |
| `reference/` | Reference | Lookup material (generated options, glossary) |

Subfolders inside a group folder are allowed (`pages/image-studio/edit-mode.md`). The file
name is free; the `id` is what links and contexts use. The development server reloads edits
to existing topics; restart it after adding a topic file.

## Front matter

Each topic starts with a front-matter block. It is a strict YAML subset, so GitHub still
renders it as a table:

```markdown
---
id: image-studio
title: Image Studio
kind: page
summary: Generate still images from a prompt, an edit request or a character.
keywords: [image, text to image, generate, edit]
related: [models, presets]
appliesTo:
  - advanced:Image
  - simple:image#simple-ui
order: 10
---
```

| Field | Required | Rule |
|---|---|---|
| `id` | yes | Stable, unique, kebab-case. Never rename one: links and contexts use it. |
| `title` | yes | Shown as the topic heading and in the tree. |
| `kind` | yes | `concept`, `page`, `sub-view`, `task` or `reference`. |
| `summary` | yes | One sentence. Shown under the title and in search results. |
| `keywords` | yes | List, at least one entry. Words a user might search for. |
| `related` | yes | List of topic ids (may be `[]`). Shown as "Related topics". |
| `appliesTo` | yes | List of context entries (may be `[]`); see below. |
| `order` | no | Integer sort key inside the group (default 1000, then title). |

A value is plain text or a JSON double-quoted string. Quote a value that contains `: ` or
` #`, or that starts with a YAML symbol (`[`, `{`, `-`, `"`, `'`, `*`, `&`, `!`, `|`, `>`,
`%`, `@`, `` ` ``). A list is `[a, b]` on one line or one `- item` per line. Unknown fields
are errors, so a misspelt field fails the build instead of being ignored.

## Contexts: which topic the help icon opens

A topic claims the places it explains in `appliesTo`. There is no central registry: add
the claim to your own topic.

```
<mode>:<page>[/<subView>][#<anchor>]
```

- `mode` is `advanced` or `simple`.
- `page` is an Advanced sidebar id from `navSections` in
  `apps/web/src/components/shell/ShellChrome.jsx` (`Image`, `LibraryDataSets`, `Help`), a
  Simple screen id from `SIMPLE_SCREENS` in `apps/web/src/simple/SimpleShell.jsx` (`image`,
  `models`, `help`), or a first-run screen: `SetupWizard` or `FirstWorkspace`.
- `subView` names a tab, mode, tool or dialog the page reports, written `<facet>=<value>`
  with the page's own state values: `mode=edit_image`, `tab=loras`, `tool=crop`.
- `#anchor` opens the topic at that heading instead of the top.

Examples:

| Entry | Meaning |
|---|---|
| `advanced:Image` | Image Studio in the Advanced UI opens this topic. |
| `simple:image#simple-ui` | Simple Image opens this topic at its "Simple UI" section. |
| `advanced:Image/mode=edit_image#edit` | Image Studio's Edit mode opens this topic at "Edit". |
| `advanced:SetupWizard` | The desktop setup wizard opens this topic. |

Each context key (everything before `#`) may be claimed by one topic only. The help icon
resolves the most specific claim first and falls back: sub-view, then page, then Help home.
It never opens a missing topic or anchor.

Simple screens do not get their own topics. A Simple screen points at the topic for the same
capability, at a `## Simple UI` section that explains the Simple version of the page.

## Sections and anchors

- Do not repeat the title as an H1; start sections at `##` and subsections at `###`.
- Every heading gets an anchor: the GitHub slug of its visible text (lowercase, punctuation
  dropped, each space a hyphen). `## Model & output` anchors as `model--output`;
  `## Quant tier` anchors as `quant-tier`. The rule lives in `apps/web/src/help/helpSlug.js`.
- Headings inside one topic must have distinct anchors.
- Name a section after the control's visible label, so the heading, the anchor and the
  label on screen all match.

## Links

| Write | Opens |
|---|---|
| `[Quant tiers](help:quant-tiers)` | Another topic, at the top. |
| `[Quant tier](help:models#quant-tier)` | Another topic, at a section. |
| `[below](#simple-ui)` or `[below](help:#simple-ui)` | A section of this topic. |
| `[Docs](https://example.com)` | An external page, in a new window. |

A help link to a missing topic or anchor fails the build and the integrity test.

## The integrity test

`apps/web/src/help/helpIntegrity.test.js` runs in the web suite (`npm test` in `apps/web`)
and fails when:

- an Advanced sidebar page, a Simple screen or a first-run screen has no topic;
- a topic id is used twice;
- a help link or `appliesTo` anchor points at a missing topic or anchor;
- a required front-matter field is missing or malformed.

Adding a sidebar page or a Simple screen therefore needs a topic in the same change.

## Code map

All under `apps/web/src/help/` unless noted.

| Module | Role |
|---|---|
| `topicFormat.js` | Front-matter parser and corpus validator (`buildHelpCorpus`), shared by the build and the integrity test. |
| `helpSlug.js` | The anchor rule: `helpSlug`, `headingAnchor`, and `helpAnchorId` (the DOM id `help-<anchor>`). |
| `helpContext.js` | Context grammar (`helpContextKey`, `parseAppliesTo`), links (`parseHelpLink`, `helpHref`), and `resolveHelpTarget({ contexts, topics }, { mode, page, subView })`. `subView` may be one id or a list, most specific first. |
| `useHelpNavigation.js` | App-level Help state `{ topic, anchor, context, origin, request }` and its actions `openHome()`, `openFor(context, origin)`, `showTopic(topic, anchor)`, `settle(topic, anchor)`. In the initial bundle; holds no content. |
| `helpPages.js` | `HELP_GATE_PAGES`: the first-run page ids `SetupWizard` and `FirstWorkspace`. |
| `HelpScreen.jsx` | The lazy Help page. Imports `virtual:help-topics` (`topics`, `contexts`) and renders topics with `components/Markdown.jsx`. |
| `apps/web/vite-plugin-editor-guides.js` | Builds `virtual:help-topics` and fails the build on any topic error. |
| `modelSettingsReference.js` | Builds the model settings reference topics (below) from the panel schemas, the catalog fixture and the explanations. |
| `modelSettingsReferenceFiles.js` | Node-only: reads those inputs; shared by `npm run gen:help-reference` and its test. |

## Model settings reference (generated)

`docs/help/reference/model-settings/<studio>.md` (Image, Document, Characters, Video, Audio,
Training) are generated. Do not edit them by hand: edit the explanations and run
`npm run gen:help-reference` in `apps/web`, then commit both.

- **Controls** are the option ids the studio's panels draw. `MODEL_SETTINGS_STUDIOS`
  (`apps/web/src/help/modelSettingsReference.js`) lists each studio's panel files (`panels`); the
  generator reads their source for `id: "..."` items, `REGISTRY.require("...")` lookups and
  template lookups (`` require(`training.advanced.${field}`) ``, expanded only to keys the same
  file names), plus the `handRendered` ids of `apps/web/src/help/studioControlGates.js` for
  fields a studio builds by hand. A control is one option id (`advanced.steps`), however many
  models show it; a schema entry the panels do not draw is not listed, whatever its `intent`.
  Every source file that draws generated options must be in some studio's `panels` or in
  `OTHER_OPTION_SURFACES` with a reason; the test fails on a file in neither.
- **Model lists** follow what the studio shows. A control drawn through GeneratedOptionPanel's
  predicate lists the models whose `appliesWhen` holds (narrowed by the studio gate if it has
  one). A control drawn without it (`skipPredicate: true`, GeneratedOptionControl, a hand-built
  field) lists the models its gate in `studioControlGates.js` admits; the gate mirrors the
  studio's own `visible:` flags and JSX conditions, through the studio's helpers where they exist.
  A gate that depends on machine state the catalog fixture lacks (installed text encoders) uses
  `onThisMachine(text)`, and the topic prints that text. A bypassed control without a gate, a gate
  for a control no panel draws, and a control no model shows are errors.
- **Facts** (default, range, choices, setting key) come from the schema; models come from the
  native catalog fixture (`apps/web/src/testUtils/catalogBaseline/candidate-catalog.json`). A
  schema, panel or catalog change therefore needs a regenerate too;
  `scripts/rearchitecture/update-catalog-candidate.mjs` runs it after refreshing the catalog.
- **Explanations** are hand-written, one JSON file per studio in
  `docs/help/reference/explanations/<studio>.json`:

  ```json
  {
    "complete": true,
    "intro": "Optional Markdown paragraph that opens the topic.",
    "controls": {
      "advanced.steps": "One to four plain sentences: what it does and when to change it.",
      "advanced.h3ImageSampler": { "heading": "Sampler (MiniMax-H3-Image)", "text": "..." }
    }
  }
  ```

  The section heading is the control's visible label; give `heading` only when two controls share
  a label (otherwise the generator appends the option id to both). Write Markdown that the help
  renderer supports, and put option names and values with underscores in backticks.
- **The test** (`apps/web/src/help/modelSettingsReference.test.js`) fails when a committed topic
  is stale, when a control's model list cannot be worked out, when an explanations file names a
  control that no longer exists, or when a studio whose file says `"complete": true` has a
  control without an explanation. It also checks, for every studio with gates, that each control
  drawn without its `appliesWhen` lists exactly the models its gate admits. Set `complete` once
  every control of the studio is explained.

## Writing the content

Write from the source code and the running app, not from memory. Name controls by the label
the user sees, in **bold**. Explain what a control does and when to use it; skip what the
label already says.
