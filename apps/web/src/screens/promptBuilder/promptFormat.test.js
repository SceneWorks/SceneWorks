import { describe, expect, it } from "vitest";
import appearance from "../../../../../config/manifests/builtin.appearance.json";
import { parseDirectiveLines, STYLE_DIRECTIVE_KEYS } from "../../styleComposer.js";
import { emptyBuild, reducePromptBuild, stepText } from "./buildState.js";
import { catalogView, PROMPT_BUILDER_CATALOG, resolvePromptBuilderCatalog } from "./catalog.js";
import {
  directiveKeyFor,
  formatPrompt,
  PROMPT_FORMAT_DIRECTIVES,
  PROMPT_FORMAT_PHRASES,
  PROMPT_FORMAT_TAGS,
  promptFormatForModel,
  promptLimitForModel,
  SUBJECT_NOUN_CATEGORY_ID,
} from "./promptFormat.js";

// SW-7474 (E9, E11): the builder's output in the target model's format, its negative phrases, and
// its length against the model's prompt limit.

const PROSE = { id: "z_image_turbo", name: "Z-Image", family: "z-image" };
const TAGS = { id: "anima", name: "Anima", captionStyle: "tags" };
const STRUCTURED = { id: "ideogram_4", name: "Ideogram 4", structuredPrompt: true };
const MOSS = { id: "moss_image_base", name: "MOSS Image", family: "moss_image" };

const catalog = PROMPT_BUILDER_CATALOG;
const apply = (build, ...actions) => actions.reduce((state, action) => reducePromptBuild(state, action, catalog), build);
const pick = (categoryId, optionId) => ({ type: "toggle", categoryId, optionId });
// An option of a shipped category, as the given variant words it.
const shipped = (categoryId, index = 0, variant = "person") => catalogView(catalog, variant).categoryById.get(categoryId).options[index];
const firstAppearance = (axis) => appearance.entries.find((entry) => entry.axis === axis && entry.variants.moss && entry.variants.z_image);

describe("promptFormatForModel (SW-7474)", () => {
  it("reads the model's catalog fields: tags, structured prompt, otherwise phrases", () => {
    expect(promptFormatForModel(TAGS)).toBe(PROMPT_FORMAT_TAGS);
    expect(promptFormatForModel(STRUCTURED)).toBe(PROMPT_FORMAT_DIRECTIVES);
    expect(promptFormatForModel({ captionStyle: "structured" })).toBe(PROMPT_FORMAT_DIRECTIVES);
    expect(promptFormatForModel(PROSE)).toBe(PROMPT_FORMAT_PHRASES);
    expect(promptFormatForModel(null)).toBe(PROMPT_FORMAT_PHRASES);
  });
});

describe("formatPrompt formats (SW-7474 AC1)", () => {
  const age = shipped("subject-age");
  const hair = shipped("subject-hair", 1);
  const setting = shipped("environment-setting", 1);
  const shot = shipped("camera-shot-size", 2);
  const angle = shipped("camera-angle", 1);
  const film = firstAppearance("film");
  const lighting = firstAppearance("lighting");
  const build = apply(
    emptyBuild("person"),
    pick("subject-age", age.id),
    pick("subject-hair", hair.id),
    pick("environment-setting", setting.id),
    pick("camera-shot-size", shot.id),
    pick("camera-angle", angle.id),
    pick("camera-film", film.id),
    pick("camera-lighting", lighting.id),
  );

  it("gives a natural-language model the steps' phrases, comma-joined in step order", () => {
    const output = formatPrompt(build, catalog, PROSE);
    expect(output.format).toBe(PROMPT_FORMAT_PHRASES);
    const stepTexts = catalogView(catalog, build.variant).steps.map((step) => stepText(build, catalog, step.id)).filter(Boolean);
    expect(output.prompt).toBe(stepTexts.join(", "));
    expect(output.prompt.startsWith(`${age.phrase}, ${hair.phrase}`)).toBe(true);
  });

  it("gives a tag-style model each option's tag form", () => {
    const output = formatPrompt(build, catalog, TAGS);
    expect(output.format).toBe(PROMPT_FORMAT_TAGS);
    expect(output.prompt).toBe([age.tag, hair.tag, setting.tag, shot.tag, angle.tag, film.name, lighting.name].join(", "));
  });

  it("gives a structured-prompt model directive lines every studio parser recognises", () => {
    const output = formatPrompt(build, catalog, STRUCTURED);
    expect(output.format).toBe(PROMPT_FORMAT_DIRECTIVES);
    expect(output.prompt.split("\n")).toEqual([
      `Subject: ${age.phrase}, ${hair.phrase}`,
      `Environment: ${setting.phrase}`,
      `Composition: ${shot.phrase}`,
      `Angle: ${angle.phrase}`,
      `Film: ${film.variants.z_image.prompt.replace(/[\s.,;]+$/, "")}`,
      `Lighting: ${lighting.variants.z_image.prompt.replace(/[\s.,;]+$/, "")}`,
    ]);
    expect(parseDirectiveLines(output.prompt).every((line) => line.type === "directive")).toBe(true);
  });

  it("maps Pose to Action, Clothing into Subject, Style to Style and an appearance camera to Camera", () => {
    const camera = firstAppearance("camera");
    const look = firstAppearance("look");
    const styleCategory = catalog.steps.find((step) => step.id === "style").categories[0];
    const styleOption = styleCategory.options[1];
    const directives = formatPrompt(
      apply(
        emptyBuild("woman"),
        pick("subject-age", shipped("subject-age", 0, "woman").id),
        pick("pose-body", shipped("pose-body", 0, "woman").id),
        pick("clothing-outfit", shipped("clothing-outfit", 0, "woman").id),
        pick(styleCategory.id, styleOption.id),
        pick("camera-body", camera.id),
        pick("camera-look", look.id),
      ),
      catalog,
      STRUCTURED,
    ).prompt;
    const keys = parseDirectiveLines(directives).map((line) => line.key);
    expect(keys).toEqual(["Subject", "Action", "Style", "Camera", "Look"]);
    expect(directives.split("\n")[0]).toBe(
      `Subject: ${shipped("subject-age", 0, "woman").phrase}, ${shipped("clothing-outfit", 0, "woman").phrase}`,
    );
  });

  it("uses a hand-edited step's text as written in every format", () => {
    const edited = apply(build, { type: "edit", stepId: "subject", text: "a tall stranger\nin a grey coat" });
    expect(formatPrompt(edited, catalog, PROSE).prompt.startsWith("a tall stranger\nin a grey coat, ")).toBe(true);
    expect(formatPrompt(edited, catalog, TAGS).prompt.startsWith("a tall stranger\nin a grey coat, ")).toBe(true);
    // A directive line stays one line, so the parser never reads the rest as prose.
    expect(formatPrompt(edited, catalog, STRUCTURED).prompt.split("\n")[0]).toBe("Subject: a tall stranger in a grey coat");
  });

  it("writes an empty prompt for an empty build", () => {
    for (const model of [PROSE, TAGS, STRUCTURED]) expect(formatPrompt(emptyBuild(), catalog, model).prompt).toBe("");
  });

  it("words appearance options in the target model's profile", () => {
    const filmOnly = apply(emptyBuild(), pick("camera-film", film.id));
    expect(formatPrompt(filmOnly, catalog, PROSE).prompt).toBe(film.variants.z_image.prompt.replace(/[\s.,;]+$/, ""));
    expect(formatPrompt(filmOnly, catalog, MOSS).prompt).toBe(film.variants.moss.prompt.replace(/[\s.,;]+$/, ""));
  });
});

describe("formatPrompt subject noun (SW-7474)", () => {
  it("names the subject when no Age option does, in the variant's words", () => {
    const hair = shipped("subject-hair", 0, "man");
    const build = apply(emptyBuild("man"), pick("subject-hair", hair.id));
    expect(formatPrompt(build, catalog, PROSE).prompt).toBe(`a man, ${hair.phrase}`);
    expect(formatPrompt(build, catalog, TAGS).prompt).toBe(`man, ${hair.tag}`);
    expect(formatPrompt(build, catalog, STRUCTURED).prompt).toBe(`Subject: a man, ${hair.phrase}`);
    const woman = apply(emptyBuild("woman"), pick("pose-expression", shipped("pose-expression").id));
    expect(formatPrompt(woman, catalog, PROSE).prompt).toBe(`a woman, ${shipped("pose-expression").phrase}`);
    expect(formatPrompt(woman, catalog, STRUCTURED).prompt.split("\n")).toEqual([
      "Subject: a woman",
      `Action: ${shipped("pose-expression").phrase}`,
    ]);
    const person = apply(emptyBuild("person"), pick("clothing-eyewear", shipped("clothing-eyewear").id));
    expect(formatPrompt(person, catalog, TAGS).prompt).toBe(`person, ${shipped("clothing-eyewear").tag}`);
  });

  it("adds no noun when Age names the subject, the Subject step is hand-edited, or there is no subject content", () => {
    expect(catalog.categoryById.has(SUBJECT_NOUN_CATEGORY_ID)).toBe(true);
    const hair = shipped("subject-hair", 0, "man");
    const aged = apply(emptyBuild("man"), pick("subject-age", shipped("subject-age", 0, "man").id), pick("subject-hair", hair.id));
    expect(formatPrompt(aged, catalog, PROSE).prompt).toBe(`${shipped("subject-age", 0, "man").phrase}, ${hair.phrase}`);
    const edited = apply(emptyBuild("man"), pick("pose-gaze", shipped("pose-gaze").id), { type: "edit", stepId: "subject", text: "an old sailor" });
    expect(formatPrompt(edited, catalog, PROSE).prompt).toBe(`an old sailor, ${shipped("pose-gaze").phrase}`);
    const scene = apply(emptyBuild("man"), pick("environment-setting", shipped("environment-setting").id));
    expect(formatPrompt(scene, catalog, PROSE).prompt).toBe(shipped("environment-setting").phrase);
  });

  it("adds no noun when hand-edited Subject, Pose or Clothing text already says it", () => {
    const hair = shipped("subject-hair", 0, "man");
    const withEdit = (variant, stepId, text) =>
      apply(emptyBuild(variant), pick("subject-hair", shipped("subject-hair", 0, variant).id), { type: "edit", stepId, text });
    expect(formatPrompt(withEdit("man", "pose", "A man leaning on a rail"), catalog, PROSE).prompt).toBe(
      `${hair.phrase}, A man leaning on a rail`,
    );
    expect(formatPrompt(withEdit("woman", "clothing", "a woman in a red coat"), catalog, STRUCTURED).prompt).toBe(
      `Subject: ${shipped("subject-hair", 0, "woman").phrase}, a woman in a red coat`,
    );
    expect(formatPrompt(withEdit("man", "pose", "man, leaning"), catalog, TAGS).prompt).toBe(`${hair.tag}, man, leaning`);
    // Another noun ("a woman" holds "man") or none at all still gets the variant's noun.
    expect(formatPrompt(withEdit("man", "pose", "talking to a woman"), catalog, PROSE).prompt).toBe(
      `a man, ${hair.phrase}, talking to a woman`,
    );
  });
});

describe("formatPrompt on the shipped catalog's variants (SW-7474)", () => {
  const womanPicks = ["subject-age", "subject-hair", "pose-body", "clothing-outfit"].map((categoryId) => [categoryId, shipped(categoryId, 0, "woman")]);
  const womanBuild = apply(emptyBuild("woman"), ...womanPicks.map(([categoryId, option]) => pick(categoryId, option.id)));

  it("returns a Woman build's own wording, tags and directive lines", () => {
    const [age, hair, pose, outfit] = womanPicks.map(([, option]) => option);
    expect(age.phrase).toMatch(/^a woman\b/);
    expect(formatPrompt(womanBuild, catalog, PROSE).prompt).toBe([age, hair, pose, outfit].map((option) => option.phrase.replace(/[\s.,;]+$/, "")).join(", "));
    expect(formatPrompt(womanBuild, catalog, TAGS).prompt).toBe([...new Set([age, hair, pose, outfit].map((option) => option.tag))].join(", "));
    expect(formatPrompt(womanBuild, catalog, STRUCTURED).prompt.split("\n")).toEqual([
      `Subject: ${[age, hair, outfit].map((option) => option.phrase.replace(/[\s.,;]+$/, "")).join(", ")}`,
      `Action: ${pose.phrase.replace(/[\s.,;]+$/, "")}`,
    ]);
    // The same picks as Man read the Man wording.
    const man = formatPrompt(apply(womanBuild, { type: "setVariant", variant: "man" }), catalog, PROSE).prompt;
    expect(man.startsWith("a man")).toBe(true);
    expect(man).not.toContain("woman");
  });

  it("never doubles the subject noun when an Age pick names the subject", () => {
    expect(catalog.categoryById.get(SUBJECT_NOUN_CATEGORY_ID)?.stepId).toBe("subject");
    for (const variant of ["man", "woman", "person"]) {
      for (const age of catalogView(catalog, variant).categoryById.get(SUBJECT_NOUN_CATEGORY_ID).options) {
        const build = apply(emptyBuild(variant), pick(SUBJECT_NOUN_CATEGORY_ID, age.id), pick("subject-hair", shipped("subject-hair", 0, variant).id));
        for (const model of [PROSE, STRUCTURED]) {
          const prompt = formatPrompt(build, catalog, model).prompt;
          expect(prompt.match(new RegExp(`\\ba ${variant}\\b`, "g"))?.length ?? 0).toBeLessThanOrEqual(1);
        }
      }
    }
  });

  it("maps every shipped category to a directive key the studios parse", () => {
    for (const step of catalog.steps) {
      expect(STYLE_DIRECTIVE_KEYS).toContain(directiveKeyFor(step.id));
      for (const category of step.categories) {
        for (const option of category.options) {
          expect(STYLE_DIRECTIVE_KEYS).toContain(directiveKeyFor(step.id, category.id, option));
        }
      }
    }
    expect(directiveKeyFor("subject", "subject-skin-detail")).toBe("Subject");
    expect(directiveKeyFor("clothing", "clothing-watches")).toBe("Subject");
    expect(directiveKeyFor("pose", "pose-hands")).toBe("Action");
    expect(directiveKeyFor("camera-light", "camera-shot-size")).toBe("Composition");
    expect(directiveKeyFor("camera-light")).toBe("Camera");
  });

  it("writes only recognised directive lines for a pick in every shipped category", () => {
    let build = emptyBuild("person");
    for (const category of catalogView(catalog, "person").steps.flatMap((step) => step.categories)) {
      if (category.options.length) build = apply(build, pick(category.id, category.options[0].id));
    }
    const prompt = formatPrompt(build, catalog, STRUCTURED).prompt;
    expect(parseDirectiveLines(prompt).every((line) => line.type === "directive")).toBe(true);
  });
});

describe("formatPrompt negatives (SW-7474 AC2)", () => {
  const negativeCatalog = resolvePromptBuilderCatalog({
    schemaVersion: 1,
    steps: [
      {
        id: "subject",
        title: "Subject",
        categories: [
          {
            id: "subject-hair",
            title: "Hair",
            selection: "multiple",
            subjectVariants: true,
            options: [
              {
                id: "hair-shaved",
                title: "Shaved",
                variants: {
                  man: { phrase: "a shaved head", tag: "bald", negative: "hair on the scalp" },
                  woman: { phrase: "a closely shaved head", tag: "buzz cut", negative: "long hair" },
                },
              },
              { id: "hair-wet", title: "Wet", variants: { man: { phrase: "wet hair", tag: "wet hair", negative: "Hair on the scalp" } } },
            ],
          },
        ],
      },
      {
        id: "camera-light",
        title: "Camera and light",
        categories: [
          { id: "camera-shot", title: "Shot", selection: "single", options: [{ id: "shot-wide", title: "Wide", phrase: "a wide shot", tag: "wide shot", negative: "cropped" }] },
          { id: "camera-film", title: "Film", ref: { catalog: "appearance", axis: "film" } },
        ],
      },
    ],
  });
  const film = appearance.entries.find((entry) => entry.axis === "film" && entry.variants.moss?.negative && entry.variants.z_image);
  const build = (variant, ...actions) => actions.reduce((state, action) => reducePromptBuild(state, action, negativeCatalog), emptyBuild(variant));

  it("collects the picked options' negative phrases in the build's variant, deduped and comma-joined", () => {
    const man = build("man", pick("subject-hair", "hair-shaved"), pick("subject-hair", "hair-wet"), pick("camera-shot", "shot-wide"));
    expect(formatPrompt(man, negativeCatalog, PROSE).negative).toBe("hair on the scalp, cropped");
    const woman = build("woman", pick("subject-hair", "hair-shaved"));
    expect(formatPrompt(woman, negativeCatalog, PROSE).negative).toBe("long hair");
    // Tag models get the negative phrase (the catalog carries no negative tag form).
    expect(formatPrompt(woman, negativeCatalog, TAGS).negative).toBe("long hair");
    expect(formatPrompt(build("man"), negativeCatalog, PROSE).negative).toBe("");
  });

  it("keeps a hand-edited step's pick's negative only while the edited text still holds its phrase or tag", () => {
    const picked = build("man", pick("subject-hair", "hair-shaved"), pick("camera-shot", "shot-wide"));
    const edit = (text) => reducePromptBuild(picked, { type: "edit", stepId: "subject", text }, negativeCatalog);
    // The user kept the pick's phrase (any case) or its tag: the pick still asks for its negative.
    expect(formatPrompt(edit("a monk with A Shaved Head"), negativeCatalog, STRUCTURED)).toMatchObject({
      prompt: "Subject: a monk with A Shaved Head\nCamera: a wide shot",
      negative: "hair on the scalp, cropped",
    });
    expect(formatPrompt(edit("monk, bald"), negativeCatalog, TAGS).negative).toBe("hair on the scalp, cropped");
    // The user wrote the pick out of the text: its negative goes too; an unedited step's stays.
    expect(formatPrompt(edit("a monk"), negativeCatalog, STRUCTURED)).toMatchObject({
      prompt: "Subject: a monk\nCamera: a wide shot",
      negative: "cropped",
    });
  });

  it("keeps an appearance option's negative only for a profile that takes negatives", () => {
    const filmBuild = build("person", pick("camera-film", film.id));
    expect(formatPrompt(filmBuild, negativeCatalog, MOSS).negative).toBe(film.variants.moss.negative);
    expect(formatPrompt(filmBuild, negativeCatalog, PROSE).negative).toBe("");
    expect(formatPrompt(filmBuild, negativeCatalog, { id: "flux_klein", family: "flux" }).negative).toBe("");
  });
});

describe("formatPrompt length and limit (SW-7474 AC3)", () => {
  it("measures the prompt in characters against the model's prompt limit", () => {
    const build = apply(emptyBuild(), { type: "edit", stepId: "subject", text: "a café 🌧" });
    expect(formatPrompt(build, catalog, PROSE)).toMatchObject({ prompt: "a café 🌧", length: 8, limit: 4000 });
    expect(formatPrompt(build, catalog, { id: "h3", image: { maxPromptTokens: 4096 } }).limit).toBe(16384);
    expect(formatPrompt(build, catalog, null).limit).toBeNull();
    expect(promptLimitForModel({ id: "wan_t2v", type: "video" })).toBe(4000);
  });
});
