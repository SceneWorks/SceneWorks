import { execFileSync, spawn } from "node:child_process";
import { cp, mkdtemp, mkdir, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import process from "node:process";
import { setTimeout as sleep } from "node:timers/promises";
import { pathToFileURL } from "node:url";

const runtime = "rust";
const port = process.env.SCENEWORKS_API_PORT || "18000";
const projectName = "sceneworks-rust-api-check";
const compose = ["compose", "-p", projectName];

function runDocker(args, env) {
  return new Promise((resolve, reject) => {
    const child = spawn("docker", args, { env, stdio: "inherit", shell: false });
    child.on("error", reject);
    child.on("exit", (code) => {
      if (code === 0) {
        resolve();
      } else {
        reject(new Error(`docker ${args.join(" ")} exited with code ${code}`));
      }
    });
  });
}

export async function waitForHealth({
  url = `http://127.0.0.1:${port}/api/v1/health`,
  readinessTimeoutMs = 120_000,
  requestTimeoutMs = 5_000,
  retryDelayMs = 2_000,
} = {}) {
  const deadline = Date.now() + readinessTimeoutMs;
  let lastError;
  let attempts = 0;
  while (Date.now() < deadline) {
    attempts += 1;
    try {
      // Publishing the Docker port can accept a connection before the API has
      // finished create_app(). Bound every individual probe so a connection
      // that accepts but never responds cannot make the overall deadline
      // toothless and consume the parity job's 30-minute timeout (sc-14076).
      const response = await fetch(url, {
        signal: AbortSignal.timeout(
          Math.max(1, Math.min(requestTimeoutMs, deadline - Date.now())),
        ),
      });
      if (response.ok) {
        const health = await response.json();
        if (health.runtime !== runtime) {
          throw new Error(`expected runtime ${runtime}, got ${health.runtime}`);
        }
        console.log(`SceneWorks ${runtime} API Docker health check passed on ${url}.`);
        return;
      }
      lastError = `HTTP ${response.status}`;
    } catch (error) {
      lastError = error.message;
    }
    const remainingMs = deadline - Date.now();
    if (remainingMs > 0) {
      await sleep(Math.min(retryDelayMs, remainingMs));
    }
  }
  throw new Error(
    `SceneWorks ${runtime} API did not become healthy within ${readinessTimeoutMs}ms ` +
      `after ${attempts} attempt(s): ${lastError}`,
  );
}

export async function prepareSmokeConfig(tempRoot, sourceConfig = path.resolve("config")) {
  const tempConfig = path.join(tempRoot, "config");
  await cp(sourceConfig, tempConfig, { recursive: true, dereference: true });
  return tempConfig;
}

async function main() {
  const tempRoot = await mkdtemp(path.join(os.tmpdir(), "sceneworks-rust-api-"));
  const tempData = path.join(tempRoot, "data");
  let tempConfig;
  try {
    await mkdir(path.join(tempData, "cache"), { recursive: true });
    // The API may persist configuration during the smoke. Keep those writes in scratch.
    tempConfig = await prepareSmokeConfig(tempRoot);
  } catch (error) {
    await rm(tempRoot, { recursive: true, force: true });
    throw error;
  }

  const env = {
    ...process.env,
    SCENEWORKS_API_PORT: port,
    SCENEWORKS_DATA_BIND: tempData,
    SCENEWORKS_CONFIG_BIND: tempConfig,
    // Leave this absent so Docker creates the bind as root. The one-shot
    // credentials initializer must prepare it for the non-root API.
    SCENEWORKS_CREDENTIALS_BIND: path.join(tempRoot, "credentials"),
    // This smoke intentionally exercises the Docker API container's wider in-container
    // bind through a host-loopback published port, without provisioning auth.
    SCENEWORKS_ALLOW_OPEN_BIND: "1",
    SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE:
      process.env.SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE || "1",
    // Run the container as this (host) user so the api isn't root and the files it
    // seeds into the bind-mounted data dir stay owned by the runner (sc-4285 /
    // F-INFRA-10), matching the compose `user:` default.
    ...(typeof process.getuid === "function"
      ? {
          SCENEWORKS_UID: String(process.getuid()),
          SCENEWORKS_GID: String(process.getgid()),
        }
      : {}),
  };

  // Keep-alive: a ref'd timer guarantees the event loop always has an active handle
  // for the whole run. `docker compose up -d` detaches (the container is owned by the
  // daemon and the CLI child exits quickly), so between the detached `up` finishing and
  // waitForHealth's first `fetch()` registering a socket, Node can momentarily have zero
  // active handles. Combined with running off the module top level (main() below, not a
  // top-level await), this closes both routes to the intermittent exit-13 CI flake
  // ("unsettled top-level await") seen while the container is in fact healthy. Cleared in
  // `finally` so the process can exit normally once the smoke completes.
  const keepAlive = setInterval(() => {}, 1000);

  try {
    await runDocker([...compose, "up", "--build", "-d", "api"], env).catch((error) => {
      // The health check below is the real gate (it polls for 120s and fails if the
      // container is not serving), so a spurious non-zero `up` is tolerated rather than
      // aborting before we ever probe the container.
      console.error(`compose up reported: ${error.message} (continuing to health check)`);
    });
    // Surface the container's boot logs so a genuine CI failure has the API banner/errors
    // in the run output. (This is no longer load-bearing for exit-13 avoidance — the
    // keepAlive handle and main() wrapper cover that — it's purely diagnostic now.)
    await runDocker([...compose, "logs", "--no-color", "api"], env).catch(() => {});
    try {
      await waitForHealth();
      const image = execFileSync("docker", [...compose, "images", "-q", "api"], {
        env,
        encoding: "utf8",
      }).trim();
      if (!image) throw new Error("compose did not produce an API image");
      // Exercise the image default separately: Compose's numeric user override
      // would otherwise mask a regression to a root image.
      execFileSync("docker", ["run", "--rm", "--entrypoint", "sh", image, "-ec",
        'test "$(id -u)" = 1000; test "$(id -g)" = 1000; test "$HOME" = /home/sceneworks; touch "$HOME/.docker-smoke"; rm "$HOME/.docker-smoke"'], // dev-host: allow-path container path
        { stdio: "inherit" });
      // The API has now populated the bind. A different UID must fail before
      // the initializer can inspect or re-own its stored secrets.
      const wrongUidEnv = {
        ...env,
        SCENEWORKS_UID: String(Number(env.SCENEWORKS_UID ?? "1000") + 1),
      };
      let refusedForeignOwner = false;
      try {
        execFileSync("docker", [...compose, "run", "--no-deps", "--rm", "credentials-init"], {
          env: wrongUidEnv, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"],
        });
      } catch (error) {
        if (!String(error.stderr).includes("credentials bind belongs to another UID")) throw error;
        refusedForeignOwner = true;
      }
      if (!refusedForeignOwner) throw new Error("credentials init took over a populated foreign-owned bind");
      // The mounted data tree is the home/cache root for arbitrary host UID/GID
      // overrides. Prove the effective identity and a real bind-mounted write.
      execFileSync("docker", [...compose, "exec", "-T", "api", "sh", "-ec",
        'test "$(id -u)" = "$1"; test "$(id -g)" = "$2"; test "$HOME" = /sceneworks/data; touch "$HOME/cache/.docker-smoke"; rm "$HOME/cache/.docker-smoke"; test -w /sceneworks/credentials; test "$(stat -c %u /sceneworks/credentials)" = "$1"; test "$(stat -c %u /sceneworks/credentials/worker-source-proof-master)" = "$1"; test "$(stat -c %a /sceneworks/credentials)" = 700; test "$(stat -c %a /sceneworks/credentials/worker-source-proof-master)" = 600', // dev-host: allow-path container path
        "sh", env.SCENEWORKS_UID ?? "1000", env.SCENEWORKS_GID ?? "1000"], { env, stdio: "inherit" });
      console.log("Docker API image, Compose UID/GID, and persisted proof-key checks passed.");
    } catch (error) {
      // The initial log snapshot often happens before create_app reaches the
      // stalled operation. Capture final health and boot logs at the deadline.
      await runDocker([...compose, "ps", "--all"], env).catch(() => {});
      await runDocker([...compose, "logs", "--no-color", "api"], env).catch(() => {});
      throw error;
    }
  } finally {
    // Compose runs the API as the calling host uid/gid above, so its bind-mounted
    // files are host-removable. Tear the container down before removing the scratch
    // root; no privileged cleanup container is needed.
    await runDocker([...compose, "down", "--remove-orphans"], env).catch((error) => {
      console.error(error.message);
    });
    await rm(tempRoot, { recursive: true, force: true });
    clearInterval(keepAlive);
  }
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((error) => {
    // A genuine failure (unhealthy container hitting the 120s waitForHealth deadline,
    // an unexpected throw, etc.) surfaces as a normal rejection here and exits non-zero —
    // not via Node's top-level-await exit-13 path.
    console.error(error);
    process.exitCode = 1;
  });
}
