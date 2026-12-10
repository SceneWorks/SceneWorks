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
- a required front-matter field is missing or malformed.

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
| `helpSearch.js` | `searchHelp(topics, query)` -> ranked section results with a snippet; the index is built on first search. |
| `HelpSearch.jsx` | The search box (combobox + listbox). |
| `helpPages.js` | `HELP_GATE_PAGES`: the first-run page ids `SetupWizard` and `FirstWorkspace`. |
| `HelpScreen.jsx` | The lazy Help page. Imports `virtual:help-topics` (`topics`, `contexts`) and renders topics with `components/Markdown.jsx`. Props: `help`, `mode`, `onBack`, and `onOpenPage(pageId)` for `app:` links. Writes the address while mounted; on unmount (leaving Help for a page) pushes an entry without it, so each topic keeps its own history entry. |
| `apps/web/vite-plugin-editor-guides.js` | Builds `virtual:help-topics` and fails the build on any topic error. |

## Writing the content

Write from the source code and the running app, not from memory. Name controls by the label
the user sees, in **bold**. Explain what a control does and when to use it; skip what the
label already says.
