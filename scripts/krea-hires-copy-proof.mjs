// SW-7263: isolate the verified-source copy removal. Both product builds use the same native pin.
import assert from "node:assert/strict";
import { sha256 } from "./lib/file-sha256.mjs";
import { kreaWorkerLogEvents } from "./krea-tier2-allocation.mjs";

export const HIRES_COPY_BASE = "466e87587b437a2c2830048ce1042b766382ea0b";
export const HIRES_COPY_HEAD = "b64de2a01d02d7723c87043b9dd98e6f858b4711";
export const HIRES_COPY_ENGINE = "4af7f6d756cf46269e1318d466261c695f0d8199";
export const HIRES_COPY_GPU = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
export const HIRES_COPY_SAMPLER_SHA256 = "9bc6624bf083411e18056bd8692893036a97654b00859c52b579145aab0feb57";
export const HIRES_COPY_SOURCE_FILE = "crates/sceneworks-worker/src/external_library_runtime.rs";
const CHECKPOINT_BYTES = 26283332608;
const CHECKPOINT_SHA256 = "78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3";
const SOURCE_SHA256 = {
  base: "2b79936713a3157a71abc4e79cf02f7151bcda26ecb70a3c49bf9213347bd26f",
  head: "92f57ed2608c6051450628377fabda5a7e1df2b5ba60f04c26a8b60449acacde",
};

export function assertHiresCopyPins(base, head, inference) {
  assert.equal(base, HIRES_COPY_BASE, "Hires copy diagnostic requires the exact pre-change commit");
  assert.equal(head, HIRES_COPY_HEAD, "Hires copy diagnostic requires the exact copy-removal commit");
  assert.equal(inference, HIRES_COPY_ENGINE, "both Hires copy arms use the same exact inference revision");
}

export function bindHiresCopyOverlay(original, side) {
  const source = original.toString("utf8").replaceAll("\r\n", "\n");
  const sourceSha256 = sha256(source);
  assert.ok(["base", "head"].includes(side));
  assert.equal(sourceSha256, SOURCE_SHA256[side], "unreviewed Hires checkpoint source observer");
  const replace = (content, anchor, replacement) => {
    assert.equal(content.split(anchor).length, 2, "expected exactly one source observation boundary");
    return content.replace(anchor, replacement);
  };
  const verify = "    match cache.verify(real, &expected.sha256, &check)? {";
  const copy = "                io::copy(&mut input, &mut output).map_err(WorkerError::Io)?;\n                output.sync_all().map_err(WorkerError::Io)?;";
  const privateVerify = "        cache\n            .verify(&real, &file.sha256, &|| Ok(()))\n            .map_err(|_| failed())?;";
  let content = replace(source, verify, `    let started = std::time::Instant::now();
    let verdict = cache.verify(real, &expected.sha256, &check)?;
    tracing::info!(event = "sw7263_source_verify", bytes = expected.size_bytes,
        digest = %expected.sha256, reused = matches!(&verdict, SourceVerification::Reused),
        elapsed_ns = started.elapsed().as_nanos() as u64);
    match verdict {`);
  content = replace(content, copy, `                let started = std::time::Instant::now();
                let copied = io::copy(&mut input, &mut output).map_err(WorkerError::Io)?;
                output.sync_all().map_err(WorkerError::Io)?;
                tracing::info!(event = "sw7263_private_copy", bytes = copied,
                    digest = %file.sha256, elapsed_ns = started.elapsed().as_nanos() as u64);`);
  content = replace(content, privateVerify, `        let started = std::time::Instant::now();
        let verdict = cache
            .verify(&real, &file.sha256, &|| Ok(()))
            .map_err(|_| failed())?;
        tracing::info!(event = "sw7263_private_verify", bytes = file.size_bytes,
            digest = %file.sha256, reused = matches!(&verdict, SourceVerification::Reused),
            elapsed_ns = started.elapsed().as_nanos() as u64);`);
  return { content, sourceSha256, overlaySha256: sha256(content) };
}

export function hiresCopyReceipt(log, side, postedMonotonicMs, events) {
  assert.ok(["base", "head"].includes(side));
  const rows = kreaWorkerLogEvents(log).filter(({ digest, event }) => digest === `sha256:${CHECKPOINT_SHA256}` && event.startsWith("sw7263_"));
  assert.ok(rows.length && rows.every(({ bytes, elapsed_ns }) => bytes === CHECKPOINT_BYTES && Number.isSafeInteger(elapsed_ns) && elapsed_ns > 0), "exact source verification timing is missing or invalid");
  const original = rows.filter(({ event }) => event === "sw7263_source_verify");
  const copies = rows.filter(({ event }) => event === "sw7263_private_copy");
  const privateVerification = rows.filter(({ event }) => event === "sw7263_private_verify");
  assert.ok(original.length && original.every(({ reused }) => typeof reused === "boolean"), "original checkpoint verification must be observed");
  assert.equal(copies.length, side === "base" ? 1 : 0, "unexpected actual private checkpoint copy count");
  assert.ok(privateVerification.every(({ reused }) => typeof reused === "boolean"), "private verification cache verdict is missing");
  if (side === "base") assert.ok(privateVerification.some(({ reused }) => reused === false), "private checkpoint bytes must be verified before publication");
  else assert.equal(privateVerification.length, 0, "in-place checkpoint must not be verified as a private copy");
  const claim = events.find(({ message }) => message?.startsWith("Worker claimed job."));
  assert.ok(claim && Number.isFinite(claim.receivedMonotonicMs) && claim.receivedMonotonicMs >= postedMonotonicMs, "worker admission event was not observed");
  const elapsed = (entries) => entries.reduce((total, entry) => total + entry.elapsed_ns, 0) / 1e9;
  return { checkpointSha256: CHECKPOINT_SHA256, originalVerificationSeconds: elapsed(original), privateCopySeconds: elapsed(copies), privateVerificationSeconds: elapsed(privateVerification), requestToClaimSeconds: (claim.receivedMonotonicMs - postedMonotonicMs) / 1000, rows };
}
