import { spawnSync } from "node:child_process";

const args = process.argv.slice(2);
const result = spawnSync("cargo", ["doc", "--locked", "--no-deps", ...(args.length ? args : ["--workspace"])], {
  stdio: "inherit",
  env: { ...process.env, RUSTDOCFLAGS: "-D warnings" },
});
if (result.error) console.error(result.error.message);
process.exitCode = result.status ?? 1;
