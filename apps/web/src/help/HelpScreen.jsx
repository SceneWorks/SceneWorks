import React, { useCallback, useEffect, useId, useMemo, useRef } from "react";
import { topics, contexts } from "virtual:help-topics";
import { Icon } from "../components/Icons.jsx";
import { Markdown } from "../components/Markdown.jsx";
import { helpHref, parseAppLink, parseHelpLink, resolveHelpTarget } from "./helpContext.js";
import { HelpSearch } from "./HelpSearch.jsx";
import { headingAnchor, helpAnchorId } from "./helpSlug.js";
import { GETTING_STARTED_TOPIC, HELP_GROUPS } from "./topicFormat.js";
import "./help.css";

// The Help page (SW-7491): Help home (topic tree + Getting started) and the topic reader, with
// the search box above both (SW-7492). Lazy-loaded through the app's screen path with the whole
// topic corpus and the search engine, so none of it is in the initial bundle. Navigation state
// lives in App (useHelpNavigation); this screen reads it and calls back into it.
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
const headingId = (text) => helpAnchorId(headingAnchor(text));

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

  // A pending help-icon context resolves here, where the topic index is loaded. Fallback:
  // sub-view -> page -> Help home; never a missing topic or anchor.
  const target = useMemo(() => {
    if (context) return resolveHelpTarget({ contexts, topics: TOPICS }, context);
    const topic = help.topic && TOPICS.get(help.topic);
    if (!topic) return { topic: null, anchor: null };
    return { topic: topic.id, anchor: help.anchor && topic.anchors.includes(help.anchor) ? help.anchor : null };
  }, [context, help.topic, help.anchor]);
  const topic = target.topic ? TOPICS.get(target.topic) : null;

  // Commit what is shown: a resolved context, or the correction of a topic or section that
  // does not exist (an old address), so the address bar never names a missing topic.
  useEffect(() => {
    if (context || help.topic !== target.topic || help.anchor !== target.anchor) settle(target.topic, target.anchor);
  }, [context, settle, target, help.topic, help.anchor]);

  // Every navigation moves focus (and the view) to what it opened: the section heading, the
  // topic title, or the Help home title.
  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const section = target.anchor && root.ownerDocument.getElementById(helpAnchorId(target.anchor));
    const element = (section && root.contains(section) ? section : null) || root.querySelector("[data-help-focus]");
    if (!element) return;
    if (!element.hasAttribute("tabindex")) element.setAttribute("tabindex", "-1");
    element.scrollIntoView?.({ block: "start" });
    element.focus({ preventScroll: true });
  }, [help.request, target.topic, target.anchor]);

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
        <HelpSearch onChoose={showTopic} topics={topics} />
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
            <Markdown content={topic.body} headingId={headingId} link={link} />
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
