// Launch npm the same way on every platform.
//
// On Windows npm is a batch shim (npm.cmd), not an executable: `execFileSync("npm")`
// fails with ENOENT, and Node refuses to exec a .cmd directly (CVE-2024-27980). Route
// it through cmd.exe there, and reject any argument cmd.exe could reinterpret instead
// of trying to escape it: every caller passes plain subcommands, flags, and versions.
import { execFileSync } from "node:child_process";

const CMD_SAFE_ARG = /^[\w.+:=@/-]+$/;

export function npmCommand(args, { platform = process.platform, env = process.env } = {}) {
  if (platform !== "win32") return { file: "npm", args: [...args], options: {} };
  for (const arg of args) {
    if (!CMD_SAFE_ARG.test(arg)) {
      throw new Error(`run-npm: argument is not safe to pass through cmd.exe: ${JSON.stringify(arg)}`);
    }
  }
  return {
    file: env.ComSpec || "cmd.exe",
    args: ["/d", "/s", "/c", `"npm.cmd ${args.join(" ")}"`],
    options: { windowsVerbatimArguments: true },
  };
}

export function runNpm(args, options = {}) {
  const command = npmCommand(args);
  return execFileSync(command.file, command.args, { ...options, ...command.options });
}
