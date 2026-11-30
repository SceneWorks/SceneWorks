import { describe, expect, it } from "vitest";
import { formatAssetTags, parseAssetTags } from "./assetTags.js";

describe("quoted batch tags", () => {
  it("round-trips commas and literal quotes inside tags", () => {
    const tags = ["red, wavy", 'say "hello"', '"quoted"', ",", "reference"];
    expect(parseAssetTags(formatAssetTags(tags), { quoted: true })).toEqual(tags);
  });

  it("normalizes and deduplicates complete tag values", () => {
    expect(parseAssetTags(' "Red, Wavy", reference, "red, wavy", , ', { quoted: true }))
      .toEqual(["red, wavy", "reference"]);
  });

  it("accepts an unfinished quoted draft without throwing during rendering", () => {
    expect(parseAssetTags('"red, wavy', { quoted: true })).toEqual(["red, wavy"]);
  });

  it("keeps the existing parsing behavior for other asset-tag editors", () => {
    expect(parseAssetTags('"red, wavy", Reference')).toEqual(['"red', 'wavy"', "reference"]);
  });
});
