import { sectionRecords } from "./helpSections.js";
import { helpSearchIndex, searchSections } from "./helpSearch.js";

// The lazy half of help search (SW-F404): MiniSearch and the corpus, loaded on first use of the
// search box (helpContent.js loadHelpSearch). `topics` is the topic index and `shards` the
// `virtual:help-topics` loaders of the corpus, both passed in, so this chunk never imports the
// Help screen's. Sections keep corpus order, so ranking matches searchHelp over whole topics.
export async function createHelpSearch(topics, shards) {
  const parts = await Promise.all(shards.map((load) => load()));
  const byId = new Map(topics.map((topic) => [topic.id, topic]));
  const sections = parts.flatMap(({ sections: entries }) => entries.flatMap(([id, split]) => sectionRecords(byId.get(id), split)));
  helpSearchIndex(sections);
  return (query) => searchSections(sections, query);
}
