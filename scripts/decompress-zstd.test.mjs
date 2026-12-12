import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import * as zlib from "node:zlib";

test("MLX extractor fallback streams exact bytes and rejects invalid frames", {
  skip: typeof zlib.zstdCompressSync !== "function",
}, async () => {
  const root = await mkdtemp(join(tmpdir(), "mlx-zstd-test-"));
  try {
    const archive = join(root, "fixture.tar.zst");
    const content = Buffer.from("verified prebuilt archive bytes\n".repeat(4096));
    const compressed = zlib.zstdCompressSync(content);
    const decoder = fileURLToPath(new URL("./decompress-zstd.mjs", import.meta.url));
    await writeFile(archive, compressed);
    const valid = spawnSync(process.execPath, [decoder, archive]);
    assert.equal(valid.status, 0, valid.stderr.toString());
    assert.deepEqual(valid.stdout, content);
    await writeFile(archive, Buffer.from("not a Zstandard frame"));
    const invalid = spawnSync(process.execPath, [decoder, archive]);
    assert.notEqual(invalid.status, 0);
    assert.match(invalid.stderr.toString(), /error|unknown|unsupported/i);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
