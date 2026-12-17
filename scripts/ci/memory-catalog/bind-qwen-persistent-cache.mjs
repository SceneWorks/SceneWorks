// sc-24163: opt-in reuse of the shared Hugging Face hub the terminal MLX job also
// reads (HF_HUB_CACHE, else the Tower models share mounted on both Macs). The
// catalog's existing resolver selects exact manifest revisions and
// --download-missing only fetches missing snapshots. This step neither downloads
// nor deletes weights.
import { appendFile, lstat, realpath, stat } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

// sc-25907: the distilled Turbo sibling is measured by the same terminal MLX job over the same
// shared hub, so it is accepted beside base. Each id's snapshots stay its own (the resolver pins
// each manifest revision); this only widens which ids may share the hub.
const QWEN_PERSISTENT_MODELS = new Set(["qwen_image_2_1", "qwen_image_2_1_turbo"]);
const MODELS_MOUNT = "/Volumes/Models"; // dev-host: allow-path models mount, E2
const DEFAULT_HUB = path.join(MODELS_MOUNT, "huggingface", "hub");

export async function bindQwenPersistentCache(env = process.env) {
  const models = (env.MODELS_INPUT ?? "").trim().split(/\s+/).filter(Boolean);
  if (
    env.BACKEND !== "mlx" ||
    models.length === 0 ||
    models.some((model) => !QWEN_PERSISTENT_MODELS.has(model))
  ) {
    throw new Error(
      "qwen_persistent_weights requires backend=mlx and models drawn from qwen_image_2_1 / qwen_image_2_1_turbo",
    );
  }
  if (env.HF_CACHE_INPUT?.trim()) {
    throw new Error("qwen_persistent_weights requires empty hf_cache_roots");
  }
  if (env.ANCHORS_INPUT?.trim()) {
    const anchors = env.ANCHORS_INPUT.split(",").map((anchor) => anchor.trim());
    const outOfScope = (anchor) => {
      const match = /^(qwen_image_2_1(?:_turbo)?):(q4|q8|bf16):mlx$/.exec(anchor);
      return !match || !models.includes(match[1]);
    };
    if (anchors.some(outOfScope)) {
      throw new Error("qwen_persistent_weights accepts only MLX anchors of the selected Qwen-Image 2.1 models");
    }
  }
  const configured = env.HF_HUB_CACHE?.trim() || DEFAULT_HUB;
  if (!path.isAbsolute(configured) || /[\r\n]/.test(configured) || !env.GITHUB_ENV) {
    throw new Error("the persistent Qwen cache requires an absolute HF_HUB_CACHE and GITHUB_ENV");
  }
  const root = path.resolve(configured);
  // The hub is never created here: a missing share must not leave a new, empty hub
  // on the local disk. The default hub must also sit on the mounted share, not on a
  // stale local folder at the mount point.
  const entry = await lstat(root).catch(() => null);
  if (!entry) {
    throw new Error(`the persistent Qwen hub ${root} must be an existing directory (is the models share mounted?)`);
  }
  // A link (the hub itself or a folder above it) could send the hub somewhere else, such as the
  // local disk: the hub must be a real directory at the path given.
  if (!entry.isDirectory() || entry.isSymbolicLink() || await realpath(root) !== root) {
    throw new Error(`the persistent Qwen hub ${root} must be a physical directory, not a link or inside a linked folder`);
  }
  if (root === DEFAULT_HUB && (await stat(MODELS_MOUNT)).dev === (await stat(path.dirname(MODELS_MOUNT))).dev) {
    throw new Error(`${MODELS_MOUNT} is not a mounted volume; the persistent Qwen hub must be on the models share`);
  }
  await appendFile(env.GITHUB_ENV, `HF_CACHE_INPUT=${root}\n`);
  return root;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  bindQwenPersistentCache().then((root) => {
    console.log(`Qwen manifest-pinned snapshot hub: ${root}`);
  }).catch((error) => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
