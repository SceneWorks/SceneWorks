import React, { useCallback, useEffect, useId, useMemo, useRef } from "react";
import { topics, contexts } from "virtual:help-topics";
import { Icon } from "../components/Icons.jsx";
import { Markdown } from "../components/Markdown.jsx";
import { helpHref, parseAppLink, parseHelpLink, resolveHelpTarget } from "./helpContext.js";
import { readHelpAddress } from "./helpAddress.js";
import { loadHelpSearch, useTopicBody } from "./helpContent.js";
import { HelpSearch } from "./HelpSearch.jsx";
import { reportedSubViews } from "./useHelpSubView.js";
import { headingAnchor, helpAnchorId } from "./helpSlug.js";
import { PromptGuideList } from "./PromptGuideList.jsx";
import { GETTING_STARTED_TOPIC, HELP_GROUPS } from "./topicFormat.js";
import "./help.css";

// The Help page (SW-7491): Help home (topic tree + Getting started) and the topic reader, with
// the search box above both (SW-7492). Lazy-loaded through the app's screen path with the topic
// index only; each topic body and the search corpus load on demand (helpContent.js, SW-F404), so
// none of it is in the initial bundle. Navigation state lives in App (useHelpNavigation); this
// screen reads it and calls back into it.
//
// `onOpenPage(pageId)` follows an `app:<pageId>` link (an Advanced `navSections` id); each
// shell routes it through its own navigation, so the page leave guard still applies.

const TOPICS = new Map(topics.map((topic) => [topic.id, topic]));
const GROUPS = HELP_GROUPS.map((group) => ({
  ...group,
  topics: topics
    .filter((topic) => topic.group === group.folder)
    .sort((a, b) => a.order - b.order || a.title.localeCompare(b.title)),
})).filter((group) => group.topics.length);
const GROUP_LABEL = new Map(HELP_GROUPS.map((group) => [group.folder, group.label]));
// The topic whose body is followed by the generated list of every prompt guide (SW-7494).
const PROMPT_GUIDES_TOPIC = "prompt-guides";
const headingId = (text) => helpAnchorId(headingAnchor(text));
const SCROLL_GAP = 12;

// The Help screen's scroll container and what is pinned at its top: the Advanced top bar is
// `position: sticky` inside the `.workspace` scroller; the Simple top bar sits outside the
// `.su-body` scroller, so nothing is pinned there.
function helpScroller(root) {
  const view = root.ownerDocument.defaultView;
  let scroller = root.parentElement;
  while (scroller && !/^(auto|scroll)$/.test(view.getComputedStyle(scroller).overflowY)) scroller = scroller.parentElement;
  scroller ??= root.ownerDocument.scrollingElement;
  const pinned = scroller
    ? [...scroller.children].filter((child) => !child.contains(root) && view.getComputedStyle(child).position === "sticky")
    : [];
  return { scroller, pinned, pinnedHeight: () => pinned.reduce((height, child) => height + child.getBoundingClientRect().height, 0) };
}

// Scroll so a section heading sits just below whatever is pinned at the container's top, or,
// with no section, so the top of the Help screen (search, Back, title) shows. A plain
// scrollIntoView put the heading under the sticky top bar.
function scrollHelpView(root, section) {
  const { scroller, pinnedHeight } = helpScroller(root);
  if (!scroller) return;
  const top = (section ?? root).getBoundingClientRect().top - scroller.getBoundingClientRect().top + scroller.scrollTop;
  scroller.scrollTop = Math.max(0, top - pinnedHeight() - SCROLL_GAP);
}

// Input that means the user is moving the view themselves.
const USER_SCROLL_EVENTS = ["wheel", "touchstart", "pointerdown", "keydown"];

// Scroll as scrollHelpView does, then keep doing so while the Help screen's layout changes,
// until the user scrolls. The layout can still move after a body lands: a Simple shell that has
// just mounted (a swap from Advanced, say) lays out in its desktop band, beside a 244px sidebar,
// until its first width measurement arrives (simple/breakpoint.js), and then reflows to the phone
// band. A one-time scroll measured in the first layout leaves the section thousands of pixels
// above the view in the second. Returns the release.
//
// Any scroll the hold did not make releases it too (a dragged scrollbar thumb, Find in page
// opening a <details>, a screen reader or a popover scrolling the page), except one that ends at
// the bottom: a reflow that shortens the page clamps there before the ResizeObserver reports it.
function holdHelpView(root, section) {
  scrollHelpView(root, section);
  if (typeof ResizeObserver !== "function") return () => {};
  const { scroller } = helpScroller(root);
  if (!scroller) return () => {};
  // The document's own scroller reports its scroll events on the document.
  const scrollEvents = scroller === root.ownerDocument.scrollingElement ? root.ownerDocument : scroller;
  let held = scroller.scrollTop;
  const observer = new ResizeObserver(() => {
    scrollHelpView(root, section);
    held = scroller.scrollTop;
  });
  const onScroll = () => {
    const { scrollTop, scrollHeight, clientHeight } = scroller;
    if (Math.abs(scrollTop - held) <= 1 || scrollTop >= scrollHeight - clientHeight - 1) return;
    release();
  };
  const release = () => {
    observer.disconnect();
    for (const type of USER_SCROLL_EVENTS) scroller.removeEventListener(type, release, true);
    scrollEvents.removeEventListener("scroll", onScroll);
  };
  observer.observe(root);
  for (const type of USER_SCROLL_EVENTS) scroller.addEventListener(type, release, { capture: true, passive: true });
  scrollEvents.addEventListener("scroll", onScroll, { passive: true });
  return release;
}

function TopicTree({ current, onOpen, withSummaries = false }) {
  return (
    <nav aria-label="Help topics" className={withSummaries ? "help-tree help-tree--home" : "help-tree"}>
      {GROUPS.map((group) => (
        <section className="help-tree-group" key={group.folder}>
          <h3>{group.label}</h3>
          <ul>
            {group.topics.map((topic) => (
              <li key={topic.id}>
                <button
                  aria-current={topic.id === current ? "page" : undefined}
                  className={topic.id === current ? "help-tree-item active" : "help-tree-item"}
                  onClick={() => onOpen(topic.id)}
                  type="button"
                >
                  <span className="help-tree-title">{topic.title}</span>
                  {withSummaries ? <span className="help-tree-summary">{topic.summary}</span> : null}
                </button>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </nav>
  );
}

export function HelpScreen({ help, mode = "advanced", onBack, onOpenPage }) {
  const titleId = useId();
  const rootRef = useRef(null);
  const { context, showTopic, settle } = help;

  // A pending context resolves here, where the topic index is loaded (SW-7493): a HelpLink's
  // `{ topic, anchor }`, or the help icon's page with the sub-views it reported, falling back
  // sub-view -> page -> Help home. Never a missing topic or anchor.
  const target = useMemo(() => {
    const wanted = context && !("topic" in context)
      ? resolveHelpTarget({ contexts, topics: TOPICS }, { ...context, subView: reportedSubViews(context) })
      : context ?? help;
    const topic = wanted.topic && TOPICS.get(wanted.topic);
    if (!topic) return { topic: null, anchor: null };
    return { topic: topic.id, anchor: wanted.anchor && topic.anchors.includes(wanted.anchor) ? wanted.anchor : null };
  }, [context, help]);
  const topic = target.topic ? TOPICS.get(target.topic) : null;
  const content = useTopicBody(topic?.id);
  // Focus and scrolling wait for the body: its headings are the anchors. A failed load settles
  // on the title.
  const settled = !topic || content.body !== null || content.error !== null;

  useEffect(() => {
    if (context) settle(target.topic, target.anchor);
  }, [context, settle, target]);

  // The address bar shows what Help shows (SW-7492, E11): `#help/<topic>/<anchor>`. A new
  // topic (or arriving in Help) pushes a history entry, so back/forward move between topics; a
  // section of the same topic, or the correction of an address naming a missing topic, replaces
  // it. Back/forward arrive in useHelpHistory (App).
  useEffect(() => {
    const { history, location } = window;
    const current = readHelpAddress(location.hash);
    if (current?.topic === target.topic && current.anchor === target.anchor) return;
    const replace = current && (current.topic === target.topic || (current.topic && !TOPICS.has(current.topic)));
    history[replace ? "replaceState" : "pushState"](history.state, "", helpHref(target.topic, target.anchor));
  }, [target.topic, target.anchor]);
  // Leaving Help for a page pushes an entry without the hash, so the last topic keeps its own
  // entry and Back returns to it. (Leaving by Back lands on an entry without one: no write.)
  useEffect(() => () => {
    const { history, location } = window;
    if (readHelpAddress(location.hash)) history.pushState(null, "", location.pathname + location.search);
  }, []);

  // Pinned below the Advanced sticky top bar: the topic rail sticks at its bottom edge, which
  // follows the bar's height (`--help-pinned-top`, help.css). Simple pins nothing: 0.
  useEffect(() => {
    const root = rootRef.current;
    const { pinned, pinnedHeight } = helpScroller(root);
    const update = () => root.style.setProperty("--help-pinned-top", `${pinnedHeight()}px`);
    update();
    const observer = typeof ResizeObserver === "function" ? new ResizeObserver(update) : null;
    for (const element of pinned) observer?.observe(element);
    return () => observer?.disconnect();
  }, []);

  // Where focus was when the navigation happened. A body that loads later moves focus only if
  // the user has not moved it since (to the search box, say).
  const focusAtNavigation = useRef(null);
  useEffect(() => {
    focusAtNavigation.current = rootRef.current?.ownerDocument.activeElement ?? null;
  }, [help.request, target.topic, target.anchor]);

  // Every navigation moves focus (and the view) to what it opened: the section heading, the
  // topic title, or the Help home title. Focus never scrolls by itself (holdHelpView does, and
  // keeps the target in view until the next navigation or the user's own scroll).
  useEffect(() => {
    const root = rootRef.current;
    if (!root || !settled) return undefined;
    const { activeElement, body } = root.ownerDocument;
    if (activeElement !== focusAtNavigation.current && activeElement !== body) return undefined;
    const section = target.anchor && root.ownerDocument.getElementById(helpAnchorId(target.anchor));
    const element = (section && root.contains(section) ? section : null) || root.querySelector("[data-help-focus]");
    if (!element) return undefined;
    if (!element.hasAttribute("tabindex")) element.setAttribute("tabindex", "-1");
    const release = holdHelpView(root, element === section ? section : null);
    element.focus({ preventScroll: true });
    focusAtNavigation.current = element;
    return release;
  }, [help.request, target.topic, target.anchor, settled]);

  const link = useCallback(
    (href) => {
      const page = parseAppLink(href);
      if (page) {
        return {
          href: "#",
          onClick: (event) => {
            event.preventDefault();
            onOpenPage?.(page);
          },
        };
      }
      const parsed = parseHelpLink(href);
      if (!parsed) return undefined;
      const id = parsed.topic || topic?.id;
      return {
        href: helpHref(id, parsed.anchor),
        onClick: (event) => {
          event.preventDefault();
          showTopic(id, parsed.anchor);
        },
      };
    },
    [onOpenPage, showTopic, topic],
  );

  const origin = help.origin?.mode === mode ? help.origin : null;
  const back = origin && onBack ? (
    <button className="help-back" onClick={onBack} type="button">
      <Icon.ArrowLeft size={16} />
      <span>Back to {origin.label}</span>
    </button>
  ) : null;
  const gettingStarted = TOPICS.get(GETTING_STARTED_TOPIC);

  return (
    <section className={topic ? "page-frame help-screen help-screen--topic" : "page-frame help-screen"} ref={rootRef}>
      <div className="help-search" data-help-search-slot="">
        <HelpSearch load={loadHelpSearch} onChoose={showTopic} />
      </div>
      {topic ? (
        <div className="help-layout">
          <aside className="help-rail">
            <TopicTree current={topic.id} onOpen={(id) => showTopic(id)} />
          </aside>
          <article aria-labelledby={titleId} className="help-topic">
            <div className="help-topic-bar">
              {back}
              <button className="help-all-topics" onClick={() => showTopic(null)} type="button">
                All topics
              </button>
            </div>
            <p className="eyebrow">{GROUP_LABEL.get(topic.group)}</p>
            <h2 className="help-topic-title" data-help-focus="" id={titleId}>
              {topic.title}
            </h2>
            <p className="help-topic-summary">{topic.summary}</p>
            {content.body !== null ? (
              <>
                <Markdown content={content.body} headingId={headingId} link={link} />
                {topic.id === PROMPT_GUIDES_TOPIC ? <PromptGuideList /> : null}
              </>
            ) : content.error ? (
              <div className="help-topic-load" role="alert">
                <span>This topic could not be loaded. Check the connection and try again.</span>
                <button onClick={content.retry} type="button">Try again</button>
              </div>
            ) : (
              <p aria-busy="true" className="help-topic-load" role="status">Loading topic…</p>
            )}
            {topic.related.length ? (
              <section aria-label="Related topics" className="help-related">
                <h3>Related topics</h3>
                <ul>
                  {topic.related.map((id) => (
                    <li key={id}>
                      <a href={helpHref(id)} onClick={(event) => { event.preventDefault(); showTopic(id); }}>
                        {TOPICS.get(id)?.title ?? id}
                      </a>
                    </li>
                  ))}
                </ul>
              </section>
            ) : null}
          </article>
        </div>
      ) : (
        <div className="help-home">
          {back ? <div className="help-topic-bar">{back}</div> : null}
          <header className="help-home-head">
            <h2 data-help-focus="" id={titleId}>Help topics</h2>
            <p>How each page, concept and control in SceneWorks works.</p>
          </header>
          {gettingStarted ? (
            <button className="help-start" onClick={() => showTopic(gettingStarted.id)} type="button">
              <span className="help-start-label">{gettingStarted.title}</span>
              <span className="help-start-summary">{gettingStarted.summary}</span>
            </button>
          ) : null}
          <TopicTree current={null} onOpen={(id) => showTopic(id)} withSummaries />
        </div>
      )}
    </section>
  );
}

export default HelpScreen;
