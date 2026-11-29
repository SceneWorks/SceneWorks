#!/usr/bin/env python3
"""Run a packaged SceneWorks copy with fresh native paths and loopback-only descendants."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import plistlib
import pwd
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_json(base, route):
    with build_opener(ProxyHandler({})).open(base + route, timeout=2) as response:
        return json.load(response)


def ready(process, log):
    endpoint = None
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Packaged desktop exited at startup ({process.returncode})")
        if endpoint is None and log.is_file():
            for line in log.read_text(errors="replace").splitlines():
                if "api_listening" in line:
                    match = re.search(r"address[^\n]*127\.0\.0\.1:(\d+)", line)
                    if match:
                        endpoint = f"http://127.0.0.1:{match.group(1)}"
                        break
        if endpoint:
            try:
                health = get_json(endpoint, "/api/v1/health")
                workers = get_json(endpoint, "/api/v1/workers")
                rows = workers if isinstance(workers, list) else workers.get("workers", [])
                if any(item.get("gpuId") == "cpu" for item in rows):
                    return endpoint, health, workers
            except (OSError, ValueError):
                pass
        time.sleep(0.25)
    raise RuntimeError("No ready loopback host with a registered CPU utility worker")


def group_members(group):
    rows = subprocess.check_output(["/bin/ps", "-axo", "pid=,pgid=,stat="], text=True, timeout=2)
    pids = []
    for row in rows.splitlines():
        pid, pgid, status = row.split()
        if int(pgid) == group and not status.startswith("Z"):
            pids.append(int(pid))
    return pids


def stop_process_group(process, term_timeout=10, kill_timeout=3):
    """Reap the desktop while waiting for every live member of its new process group."""
    group = process.pid
    initial = group_members(group)
    for sig, timeout in ((signal.SIGTERM, term_timeout), (signal.SIGKILL, kill_timeout)):
        if not group_members(group):
            process.poll()
            return {"initialPids": initial, "escalated": sig == signal.SIGKILL, "remainingPids": []}
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + timeout
        while True:
            process.poll()
            remaining = group_members(group)
            if not remaining:
                return {"initialPids": initial, "escalated": sig == signal.SIGKILL, "remainingPids": []}
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    raise RuntimeError(f"Live members remain in task process group {group}: {remaining}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--hf-home", type=Path, help="Read-only source of a task HF cache to copy into the isolated run")
    parser.add_argument("--models", type=Path, help="Source of the installed detector records in the task data_dir/models tree")
    parser.add_argument("--steps", type=Path, help="Optional test executable. Without it, only health/worker/AX preflight runs.")
    parser.add_argument("--seed", action="store_true", help="Run the steps executable's seed subcommand in a preceding isolated launch")
    args = parser.parse_args()
    if args.seed and not args.steps:
        parser.error("--seed requires --steps")
    app_source = args.app.resolve(strict=True)
    if app_source.suffix != ".app":
        raise SystemExit("Supply the exact packaged .app input")
    evidence = args.evidence.resolve(strict=False)
    evidence.mkdir(parents=True, exist_ok=False)
    swift_source = Path(__file__).with_name("scene_ax.swift")
    real_home = pwd.getpwuid(os.getuid()).pw_dir
    root = Path(tempfile.mkdtemp(prefix="sw385-", dir="/private/tmp"))  # dev-host: allow-path APFS GUI sandbox outside the personal home
    desktop_stopped = True
    try:
        app = root / app_source.name
        subprocess.run(["/usr/bin/ditto", str(app_source), str(app)], check=True)
        with (app / "Contents/Info.plist").open("rb") as file:
            info = plistlib.load(file)
        binary = app / "Contents/MacOS" / info["CFBundleExecutable"]
        sidecar = app / "Contents/MacOS/sceneworks-api"
        with (evidence / "codesign.txt").open("wb") as log:
            subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", "--verbose=2", str(app)], stdout=log, stderr=log, check=True)
        with (evidence / "provenance.json").open("w") as manifest:
            json.dump({"appSource": str(app_source), "bundleId": info["CFBundleIdentifier"], "version": info["CFBundleShortVersionString"],
                       "binarySha256": [sha256(path) for path in [binary, sidecar]]}, manifest, indent=2)

        home, data, cache, tmp = [root / name for name in ("h", "data", "hf", "tmp")]
        settings = home / "Library/Application Support/SceneWorks/settings.json"  # dev-host: allow-path synthetic HOME inside the task APFS root
        settings.parent.mkdir(parents=True)
        data.mkdir()
        if args.models:
            subprocess.run(["/usr/bin/ditto", str(args.models.resolve(strict=True)), str(data / "models")], check=True)
        tmp.mkdir()
        if args.hf_home:
            subprocess.run(["/usr/bin/ditto", str(args.hf_home.resolve(strict=True)), str(cache)], check=True)
        else:
            cache.mkdir()
        settings.write_text(json.dumps({"dataDir": str(data), "hfHome": str(cache), "storageConfigured": True,
                                        "setupCompleted": True, "remoteAccessEnabled": False, "credentials": []}))
        profile = root / "offline.sb"
        profile.write_text(f'''(version 1)
(allow default)
(deny file-write* (subpath {json.dumps(real_home)}))
(deny network-outbound (remote ip "*:*"))
(allow network-outbound (remote ip "localhost:*"))
''')
        shutil.copy2(profile, evidence / "offline.sb")
        env = {key: os.environ[key] for key in ["PATH", "LANG", "LC_ALL", "USER", "LOGNAME", "SECURITYSESSIONID", "__CF_USER_TEXT_ENCODING"] if key in os.environ}
        env.update({"HOME": str(home), "CFFIXED_USER_HOME": str(home), "TMPDIR": str(tmp), "HF_HOME": str(cache),
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "SCENEWORKS_RUST_WORKER_GPU_ID": "cpu",
                    "SCENEWORKS_UTILITY_WORKERS": "1", "SCENEWORKS_DISABLE_MODEL_SIZE_ESTIMATE": "true"})
        ax = root / "scene_ax"
        local_source = root / "scene_ax.swift"
        local_source.write_bytes(swift_source.read_bytes())
        subprocess.run(["/usr/bin/xcrun", "swiftc", str(local_source), "-o", str(ax)], check=True)
        subprocess.run([str(ax), "--preflight"], check=True)

        def session(phase, step_args):
            nonlocal desktop_stopped
            phase.mkdir(exist_ok=True)
            with (phase / "desktop-stdio.log").open("wb") as stdio:
                process = subprocess.Popen(["/usr/bin/sandbox-exec", "-f", str(profile), str(binary)], env=env,
                                           cwd=root, stdout=stdio, stderr=subprocess.STDOUT, start_new_session=True)
                desktop_stopped = False
                logs = home / "Library/Logs/SceneWorks"
                try:
                    endpoint, health, workers = ready(process, logs / "api.log")
                    (phase / "ready.json").write_text(json.dumps({"pid": process.pid, "endpoint": endpoint, "health": health, "workers": workers}, indent=2))
                    scoped_curl = ["/usr/bin/sandbox-exec", "-f", str(profile), "/usr/bin/curl", "--noproxy", "*", "-fsS", "--connect-timeout", "2", "--max-time", "3"]
                    check_local = subprocess.run([*scoped_curl, endpoint + "/api/v1/health"], capture_output=True, text=True, check=True)
                    check_external = subprocess.run([*scoped_curl, "-v", "http://192.0.2.1:8080"], capture_output=True, text=True)
                    (phase / "network-probe.txt").write_text(f"Loopback status: {check_local.returncode}\n{check_local.stdout}\nExternal status: {check_external.returncode}\n{check_external.stderr}")
                    if check_external.returncode == 0 or "Operation not permitted" not in check_external.stderr:
                        raise RuntimeError("The profile did not prove local rejection of an external connection")
                    target = [str(ax), str(process.pid), str(app)]
                    with (phase / "ax-preflight.txt").open("wb") as dump:
                        web_area = subprocess.run([*target, "wait", "AXWebArea", "*"], stdout=dump, stderr=dump, timeout=20)
                        subprocess.run([*target, "dump"], stdout=dump, stderr=dump, check=True, timeout=15)
                        web_area.check_returncode()
                    if args.steps:
                        test_env = {**os.environ, "SCENEWORKS_TEST_ENDPOINT": endpoint, "SCENEWORKS_TEST_PID": str(process.pid),
                                    "SCENEWORKS_TEST_APP": str(app), "SCENEWORKS_TEST_AX": str(ax),
                                    "SCENEWORKS_TEST_DATA": str(data), "SCENEWORKS_TEST_HF": str(cache),
                                    "SCENEWORKS_TEST_EVIDENCE": str(evidence)}
                        subprocess.run([str(args.steps.resolve(strict=True)), *step_args], env=test_env,
                                           check=True, timeout=1500)
                finally:
                    shutdown = stop_process_group(process)
                    desktop_stopped = True
                    (phase / "shutdown.json").write_text(json.dumps(shutdown, indent=2) + "\n")
                    if logs.is_dir():
                        shutil.copytree(logs, phase / "native-logs")

        if args.seed:
            session(evidence / "seed", ["seed"])
            logs = home / "Library/Logs/SceneWorks"
            if logs.is_dir():
                # Preserve the seeded project but give readiness fresh API startup logs.
                logs.rename(root / "seed-logs")
        session(evidence, [])
    finally:
        if desktop_stopped:
            shutil.rmtree(root)
        else:
            print(f"Preserving task profile while process cleanup is unresolved: {root}", file=sys.stderr)


if __name__ == "__main__":
    main()
