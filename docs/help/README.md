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
  with the page's own state values: `mode=edit_image`, `tab=loras`, `tool=crop`. The page
  must declare the value in its `*.help.js` file; see [Sub-views](#sub-views).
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

## Sub-views

A page tells the help icon which tab, mode or tool is showing, and a topic maps each one to a
section. The Advanced Settings tabs are the worked example.

**1. Declare the values** in a `*.help.js` file next to the page. Every export of the file is
one declaration: `mode` (`advanced` or `simple`), `page` (the page id from
[Contexts](#contexts-which-topic-the-help-icon-opens)) and `facets`, each facet listing every
value the page can report. List facets **most specific first**: the help icon tries them in
that order, then the page topic. Write plain data with no imports; the integrity test imports
these files on their own.

```js
// apps/web/src/screens/settings/settings.help.js
export const settingsHelp = {
  mode: "advanced",
  page: "Settings",
  facets: { tab: ["appearance", "settings", "device", "server"] },
};
```

A page with a mode and a tool would write `facets: { tool: [...], mode: [...] }`.

**2. Report the active values** from the page with `useHelpSubView(declaration, facets)`:

```jsx
import { useHelpSubView } from "../help/useHelpSubView.js";
import { settingsHelp } from "./settings/settings.help.js";

useHelpSubView(settingsHelp, { tab: activeTab });
```

- Pass the declaration by its imported name, imported from the `*.help.js` file (an `as`
  rename is fine). The integrity test fails on any other first argument, such as an inline
  object or a copy, and on a declaration that no `useHelpSubView` call passes. A facet whose
  value is `null` or `undefined` is not reported. A value the declaration does not list is
  dropped, with a console warning in development.
- Several components of one page may each call the hook with the same declaration; their
  facets merge. If two of them report **different values for the same facet**, the most
  recent report wins: the one from the component that mounted or changed its facets last.
  Development builds log a console warning naming both values. Give each facet one owner.
- The hook adds its report to a set held by the shell and never re-renders anything. It
  withdraws its report when the component unmounts. Help ignores a report for another page or
  UI mode.
- Call it at the top level of the component, like any hook, even when no tab is active.

**3. Map every value to a section** in a topic's `appliesTo`. The integrity test fails on a
declared value that no topic claims, so declare only values that have a section to open:

```yaml
appliesTo:
  - advanced:Settings
  - advanced:Settings/tab=appearance#appearance
  - advanced:Settings/tab=settings#settings
  - advanced:Settings/tab=device#device
  - advanced:Settings/tab=server#server
```

At runtime a value with no claim (for example, one added before its section is written) still
falls back to the page topic, so Help never opens empty.

The Simple shell works the same way with `mode: "simple"` and a Simple screen id.

## Links from the app

`HelpLink` opens a topic, or a section of it, from any page in either UI. It goes through
the same path as the help icon: the Advanced page leave guard (unsaved-work prompts still
appear) or the Simple screen switch, and it records the current page for "Back to <page>".

It also works inside the App-level overlays: the model library prompt and its restart notice,
the workflow sharing choice and (Advanced only) the fullscreen preview. Opening Help from
anywhere (help icon, `HelpLink`, InfoTip "Learn more", the Help item in the sidebar, or
back/forward onto a `#help` address) closes those overlays first, after the leave guard
agrees, and closes a dropped workflow's offer too. Closing them abandons the blocked
model-library action, cancels the held generation and dismisses the offer, the same as their
own Cancel, Settings and Close buttons do.

One state is not closed: while a model library relocation is being checked and written,
stopping halfway could leave the library half moved. Help does not open then, and a `#help`
address is cleared. The dialog's status line says "Checking that library… Help opens when this
check finishes." for the whole check, and the next attempt after it settles opens Help.

In the Simple UI these overlays render through `SimpleShell`'s `overlays` prop so that they
sit inside its help provider. The dropped-workflow offer renders outside both shells, so a
`HelpLink` placed in its panel falls back to its `#help` address. An App-level overlay added
later belongs in the `overlays` prop too, and in `enterHelp` in `App.jsx`, the one way into
Help that every entry above goes through.

```jsx
import { HelpLink } from "../help/HelpLink.jsx";

<HelpLink topic="settings" anchor="device">How the memory target works</HelpLink>
<HelpLink topic="queue" />   {/* text defaults to "Learn more"; or pass label="..." */}
```

Props: `topic` (required), `anchor` (optional), `children` or `label` (link text, default
"Learn more"), `className` and any other `<a>` attribute. The `href` is the `#help/<topic>/<anchor>`
address, so a modified click opens it in a new tab or window.

`InfoTip` takes an optional `help="<topic>#<anchor>"` (or `help="<topic>"`). The bubble then
ends with a **Learn more** link to that section, described by the tip's text
(`aria-describedby`) so screen readers can tell several "Learn more" links apart. The bubble stays open while the pointer is on
it or the link has focus, so the link works on hover, from the keyboard (Tab from the (i)) and
when the tip is pinned. A tip without `help` is unchanged.

```jsx
<InfoTip help="settings#device">Caps how much unified memory SceneWorks uses.</InfoTip>
```

A `Modal`'s **Help for this dialog** button (and a Simple sheet's "?") opens Help with no target,
so the page's sub-view reports pick the section. A dialog that has its own section declares a
`dialog=<value>` facet (Image Studio's Prompt guide, the Assets Batch dialog, the Video Editor's
Guides). A dialog that can sit over any page, so no page can report it, passes its section as
`help="<topic>#<anchor>"` instead; the model library prompts take theirs from
`components/modelLibraryHelpTargets.js`, which the integrity test checks. Confirmations and
required choices set `help={false}`.

Write `topic`, `anchor` and `help` as **string literals**. The integrity test parses each
`<HelpLink>` and `<InfoTip>` tag (also under an `import { X as Y }` name) and checks its
target. It cannot check a computed value (`topic={name}`), a spread (`{...props}`) or a
component handed on under another name (`makeRenderer(InfoTip)`, a `Tip` parameter). It
lists every such use by file, and the test fails unless that list equals
`REVIEWED_HELP_TARGET_USES` in `helpIntegrity.test.js`. Adding an entry is a reviewed
decision: whoever adds it tests that the targets it passes resolve.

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
| `[Settings](app:Settings)` | An app page, by its Advanced `navSections` id, through the page leave guard. In the Simple UI it opens the matching Simple screen, or switches to the Advanced page when there is none. |
| `[Docs](https://example.com)` | An external page, in a new window. |

A help link to a missing topic or anchor fails the build and the integrity test. An `app:`
link to a page that is not in `navSections` fails the integrity test.

## Search and addresses

Search (`helpSearch.js`, MiniSearch) indexes each topic as sections: the text before the first
heading (with the title, summary and keywords) and one section per heading. A result opens its
topic at that heading, so name sections after the controls they explain. Nothing to register:
a new topic or heading is searchable once it is in `docs/help/`.

While Help is open the address is `#help`, `#help/<topic>` or `#help/<topic>/<anchor>`
(`helpHref` writes it, `readHelpAddress` reads it); loading it opens that topic, and
back/forward move between visited topics. No other page uses the address.

## The integrity test

`apps/web/src/help/helpIntegrity.test.js` runs in the web suite (`npm test` in `apps/web`)
and fails when:

- an Advanced sidebar page, a Simple screen or a first-run screen has no topic;
- a topic id is used twice;
- a help link or `appliesTo` anchor points at a missing topic or anchor;
- an `app:` link names a page that is not in the Advanced sidebar;
- a required front-matter field is missing or malformed;
- a literal `HelpLink` target or `InfoTip` `help` target in `apps/web/src` points at a missing
  topic or anchor, or a file passes a computed target or forwards `HelpLink`/`InfoTip` without
  an entry in the test's reviewed list;
- a `*.help.js` declaration is malformed, names an unknown page, repeats a mode and page
  another file already declares, or is not passed to any `useHelpSubView` call; or a
  `useHelpSubView` call passes something other than a declaration imported from a `*.help.js`
  file;
- a declared sub-view value has no `appliesTo` claim, an `appliesTo` sub-view names a value no
  `*.help.js` file declares, or a claim points at a missing anchor.

Adding a sidebar page or a Simple screen therefore needs a topic in the same change.

## Code map

All under `apps/web/src/help/` unless noted.

| Module | Role |
|---|---|
| `topicFormat.js` | Front-matter parser and corpus validator (`buildHelpCorpus`), shared by the build and the integrity test. |
| `helpSlug.js` | The anchor rule: `helpSlug`, `headingAnchor`, and `helpAnchorId` (the DOM id `help-<anchor>`). |
| `helpContext.js` | Context grammar (`helpContextKey`, `parseAppliesTo`), links (`parseHelpLink`, `parseAppLink`, `helpHref`), and `resolveHelpTarget({ contexts, topics }, { mode, page, subView })`. `subView` may be one id or a list, most specific first. |
| `useHelpNavigation.js` | App-level Help state `{ topic, anchor, context, origin, request }` (`useHelpNavigation(start)`, `start` = the address at load) and its actions `openHome()`, `openFor(context, origin)`, `showTopic(topic, anchor)`, `settle(topic, anchor)`; `useHelpHistory(showTopic, { open, onOpen, onLeave })` handles back/forward. In the initial bundle; holds no content. |
| `helpAddress.js` | `readHelpAddress(hash)`, and `clearHelpAddress()` for a back/forward into Help that the page leave guard refused. In the initial bundle. |
| `helpSections.js` | `splitSections(body)` and `sectionRecords(topic, parts)`: a topic as search sections. The build splits every body with it; the browser completes the parts with the topic's front matter. |
| `helpSearch.js` | `searchSections(sections, query)` -> ranked section results with a snippet (the index is built once per section list); `searchHelp(topics, query)` does the same over whole topics (the integrity test). |
| `helpSearchCorpus.js` | The lazy search chunk: loads every search shard and builds the index. |
| `helpContent.js` | Loads text on demand: `useTopicBody(id)` (`{ body, error, retry }`) for the open topic, and `loadHelpSearch()` the first time the search box is used. |
| `HelpSearch.jsx` | The search box (combobox + listbox). Calls its `load` prop on first focus or typing; shows "Loading search…" until it resolves, and a retry if it fails. |
| `helpActions.js` | `HelpActionsContext` and `useHelpActions(open)`, the shell side. Each shell provides `{ open(target), reports }`: `open()` is the help icon, `open({ topic, anchor })` a HelpLink, and `reports` holds the mounted `useHelpSubView` entries. In the initial bundle: keep it tiny. |
| `useHelpSubView.js` | `useHelpSubView(declaration, facets)`, the page side of sub-view reporting, and `reportedSubViews(context)`, which the Help screen uses to resolve them. |
| `HelpLink.jsx` | The `HelpLink` component. It ships in its own `help-link` chunk (about 0.3 KB Brotli; `manualChunks` in `apps/web/vite.config.js`), so any page, Licenses and the setup wizard included, can use it without loading `studio-shared`. `components/InfoTip.jsx` imports it from there. |
| `helpSourceChecks.js` | Node-only checks of help targets, `*.help.js` declarations and `useHelpSubView` calls, used by the integrity test. |
| `helpPages.js` | `HELP_GATE_PAGES`: the first-run page ids `SetupWizard` and `FirstWorkspace`. |
| `HelpScreen.jsx` | The lazy Help page. Imports the topic index `virtual:help-topics` (`topics`, `contexts`), loads the open topic's body through `helpContent.js` (a loading line, or an error with Try again; focus and scrolling wait for it) and renders it with `components/Markdown.jsx`. Props: `help`, `mode`, `onBack`, and `onOpenPage(pageId)` for `app:` links. Writes the address while mounted; on unmount (leaving Help for a page) pushes an entry without it, so each topic keeps its own history entry. |
| `apps/web/vite-plugin-editor-guides.js` | Builds `virtual:help-topics` and fails the build on any topic error. The Help chunk gets only the topic index (front matter, headings, anchors, contexts); each topic body is its own lazy chunk (`virtual:help-body-<id>`), and the search corpus is split into lazy shards of about 160,000 characters (`virtual:help-search-<n>`), so no chunk grows with the whole of `docs/help/`. |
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
