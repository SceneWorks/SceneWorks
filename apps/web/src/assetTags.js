export function normalizeTagInput(value) {
  return String(value ?? "").trim().toLowerCase();
}

export function parseAssetTags(value, { quoted = false } = {}) {
  const tags = quoted ? splitQuotedTags(value) : value.split(",");
  return [...new Set(tags.map(normalizeTagInput).filter(Boolean))];
}

// Batch files can contain commas or quotes inside a single tag. Use CSV quoting
// for an editable, reversible representation, without changing legacy editors.
export function formatAssetTags(tags) {
  return tags.map((tag) => /[,"\r\n]/.test(tag) ? `"${tag.replaceAll('"', '""')}"` : tag).join(", ");
}

function splitQuotedTags(value) {
  const tags = [];
  let tag = "";
  let inQuotes = false;
  for (let index = 0; index < value.length; index += 1) {
    const character = value[index];
    if (character === '"' && (inQuotes || !tag.trim())) {
      if (inQuotes && value[index + 1] === '"') {
        tag += '"';
        index += 1;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (character === "," && !inQuotes) {
      tags.push(tag);
      tag = "";
    } else {
      tag += character;
    }
  }
  tags.push(tag);
  return tags;
}
