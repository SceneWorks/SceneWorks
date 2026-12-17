import assert from "node:assert/strict";
import { access, mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { lockedInferenceRevs, pruneStaleInferenceCache, revMatchesLocked } from "./prune-stale-inference-cache.mjs";

async function exists(targetPath) {
  try {
    await access(targetPath);
    return true;
  } catch {
    return false;
  }
}

test("lockedInferenceRevs parses locked inference revisions and matches short prefixes", () => {
  const lock = `
[[package]]
name = "mlx-gen-flux"
source = "git+https://github.com/SceneWorks/inference?rev=ac2551fc3fe2a1d24c28bdf967625e9f61ae541f#ac2551fc3fe2a1d24c28bdf967625e9f61ae541f"
`;
  const revs = lockedInferenceRevs(lock);
  assert.deepEqual([...revs], ["ac2551fc3fe2a1d24c28bdf967625e9f61ae541f"]);
  assert.equal(revMatchesLocked("ac2551f", revs), true);
  assert.equal(revMatchesLocked("93d72c9", revs), false);
});

test("pruneStaleInferenceCache removes superseded inference deps, fingerprints, and checkouts while keeping current and crates.io artifacts", async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), "prune-stale-inf-"));
  try {
    const lockPath = path.join(root, "Cargo.lock");
    const targetDir = path.join(root, "target"); // dev-host: allow-path test fixture
    const cargoHome = path.join(root, "cargo-home");
    const depsDir = path.join(targetDir, "debug", "deps");
    const fpDir = path.join(targetDir, "debug", ".fingerprint");
    const oldCheckout = path.join(cargoHome, "git", "checkouts", "inference-49f35a375a576bbb", "93d72c9");
    const curCheckout = path.join(cargoHome, "git", "checkouts", "inference-49f35a375a576bbb", "ac2551f");

    await mkdir(depsDir, { recursive: true });
    await mkdir(path.join(fpDir, "mlx-gen-flux-1111111111111111"), { recursive: true });
    await mkdir(path.join(fpDir, "mlx-gen-flux-2222222222222222"), { recursive: true });
    await mkdir(path.join(fpDir, "tokio-3333333333333333"), { recursive: true });
    await mkdir(oldCheckout, { recursive: true });
    await mkdir(curCheckout, { recursive: true });

    await writeFile(
      lockPath,
      'source = "git+https://github.com/SceneWorks/inference?rev=ac2551fc3fe2a1d24c28bdf967625e9f61ae541f#ac2551fc3fe2a1d24c28bdf967625e9f61ae541f"\n',
    );

    // Stale inference revision (93d72c9)
    await writeFile(
      path.join(depsDir, "mlx_gen_flux-1111111111111111.d"),
      "x: /Users/runner/.cargo/git/checkouts/inference-49f35a375a576bbb/93d72c9/crates/mlx-gen-flux/src/lib.rs\n",
    );
    await writeFile(path.join(depsDir, "libmlx_gen_flux-1111111111111111.rlib"), "0123456789");
    await writeFile(path.join(depsDir, "libmlx_gen_flux-1111111111111111.rmeta"), "01234");
    await writeFile(path.join(depsDir, "mlx_gen_flux-1111111111111111.abc.rcgu.o"), "012");

    // Current inference revision (ac2551f)
    await writeFile(
      path.join(depsDir, "mlx_gen_flux-2222222222222222.d"),
      "x: /Users/runner/.cargo/git/checkouts/inference-49f35a375a576bbb/ac2551f/crates/mlx-gen-flux/src/lib.rs\n",
    );
    await writeFile(path.join(depsDir, "libmlx_gen_flux-2222222222222222.rlib"), "keep-current");

    // Unrelated crates.io dependency
    await writeFile(
      path.join(depsDir, "tokio-3333333333333333.d"),
      "x: /Users/runner/.cargo/registry/src/index.crates.io/tokio-1.0.0/src/lib.rs\n",
    );
    await writeFile(path.join(depsDir, "libtokio-3333333333333333.rlib"), "keep-tokio");

    const summary = await pruneStaleInferenceCache({ lockPath, targetDir, cargoHome });
    assert.equal(summary.removedDepsFiles, 4);
    assert.equal(summary.removedFingerprints, 1);
    assert.equal(summary.removedCheckouts, 1);
    assert.ok(summary.removedDepsBytes > 0);

    assert.equal(await exists(path.join(depsDir, "libmlx_gen_flux-1111111111111111.rlib")), false);
    assert.equal(await exists(path.join(depsDir, "mlx_gen_flux-1111111111111111.abc.rcgu.o")), false);
    assert.equal(await exists(path.join(fpDir, "mlx-gen-flux-1111111111111111")), false);
    assert.equal(await exists(oldCheckout), false);

    assert.equal(await exists(path.join(depsDir, "libmlx_gen_flux-2222222222222222.rlib")), true);
    assert.equal(await exists(path.join(fpDir, "mlx-gen-flux-2222222222222222")), true);
    assert.equal(await exists(curCheckout), true);
    assert.equal(await exists(path.join(depsDir, "libtokio-3333333333333333.rlib")), true);
    assert.equal(await exists(path.join(fpDir, "tokio-3333333333333333")), true);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
