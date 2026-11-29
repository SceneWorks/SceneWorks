// Streaming fallback for verified MLX archives on runners without the zstd CLI.
import { createReadStream } from "node:fs";
import { pipeline } from "node:stream/promises";
import { createZstdDecompress } from "node:zlib";

if (process.argv.length !== 3) {
  throw new Error("Usage: node scripts/decompress-zstd.mjs ARCHIVE");
}
await pipeline(createReadStream(process.argv[2]), createZstdDecompress(), process.stdout);
