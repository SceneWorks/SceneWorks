#!/usr/bin/env python3
"""Read the AX tree of one exact workflow-owned SceneWorks app from the trusted console."""
from contextlib import contextmanager
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import subprocess
import sys
import tempfile
import time

SOCKET = "ax.sock"
REQUEST_LIMIT = 512
REPLY_LIMIT = 1 << 20
APP = "SceneWorks.app"
EXECUTABLE = Path("Contents/MacOS/sceneworks-desktop")


def reject(message):
    raise ValueError(message)


def owned(path, kind, mode=None):
    info = path.lstat()
    if (not kind(info.st_mode) or info.st_uid != os.getuid() or
            (mode is not None and stat.S_IMODE(info.st_mode) != mode)):
        reject(f"Unexpected owner, type or mode for {path.name}")
    return info


def peer_uid(conn):
    uid, gid = ctypes.c_uint32(), ctypes.c_uint32()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.getpeereid(conn.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
        raise OSError(ctypes.get_errno(), "getpeereid")
    return uid.value


def process_path(pid):
    libc = ctypes.CDLL(None, use_errno=True)
    output = ctypes.create_string_buffer(4096)
    if libc.proc_pidpath(pid, output, ctypes.sizeof(output)) <= 0:
        raise OSError(ctypes.get_errno(), "proc_pidpath")
    return Path(os.fsdecode(output.value))


@contextmanager
def in_channel(path):
    # Unix sockaddr.sun_path is only 104 bytes on Darwin, so never pass the long job path.
    old = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(directory)
            if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
                reject("AX channel must be a private directory owned by this user")
            os.fchdir(directory)
            yield
        finally:
            os.close(directory)
    finally:
        os.fchdir(old)
        os.close(old)


def send(conn, value, limit):
    data = json.dumps(value, ensure_ascii=False).encode() + b"\n"
    if len(data) > limit:
        reject("AX message exceeds its limit")
    conn.sendall(data)


def receive(conn, limit):
    timeout = conn.gettimeout()
    deadline = time.monotonic() + timeout
    data = bytearray()
    try:
        while len(data) <= limit and not data.endswith(b"\n"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("AX message deadline exceeded")
            conn.settimeout(remaining)
            chunk = conn.recv(min(8192, limit + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
    finally:
        conn.settimeout(timeout)
    if not data.endswith(b"\n") or len(data) > limit:
        reject("Invalid AX message framing")
    return json.loads(data)


class Channel:
    def __init__(self, run, profiles=Path("/private/tmp")):  # dev-host: allow-path APFS job profiles outside the personal home
        self.run = run.resolve()
        identity = re.fullmatch(r"cv-macos-installed-([1-9][0-9]*-[1-9][0-9]*)", self.run.name)
        if not identity:
            reject("Use the exact cv-macos-installed-<run>-<attempt> directory")
        self.directory = self.run / "ax"
        self.profile = profiles.resolve() / f"sw385-{identity[1]}"
        self.app = self.profile / APP
        self.staged_app = self.run / "macos-app" / APP

    def claim(self, pid):
        claim = {"app": str(self.app), "pid": pid, "uid": os.getuid(), "launcherPid": os.getpid()}
        with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, delete=False) as file:
            json.dump(claim, file)
        os.replace(file.name, self.directory / "claim.json")

    def clear(self):
        (self.directory / "claim.json").unlink(missing_ok=True)

    def finish(self):
        (self.directory / "closed").touch(mode=0o600, exist_ok=False)

    def request(self, operation, pid=None, wait=0):
        message = {"operation": operation} if pid is None else {"operation": operation, "pid": pid}
        deadline = time.monotonic() + wait
        while True:
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(15)
                    with in_channel(self.directory):
                        owned(Path(SOCKET), stat.S_ISSOCK, 0o600)
                        client.connect(SOCKET)
                    if peer_uid(client) != os.getuid():
                        reject("Unexpected AX broker peer uid")
                    send(client, message, REQUEST_LIMIT)
                    reply = receive(client, REPLY_LIMIT)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"AX broker unavailable at {self.directory}") from None
                time.sleep(0.25)
        if reply.get("ok") is not True:
            raise RuntimeError(f"AX broker rejected {operation}: {reply.get('error')}")
        return reply["text"]

    def authorize(self, pid):
        claim_file = self.directory / "claim.json"
        info = owned(claim_file, stat.S_ISREG, 0o600)
        if info.st_size > REQUEST_LIMIT:
            reject("Invalid AX target claim")
        claim = json.loads(claim_file.read_text())
        if (not isinstance(claim, dict) or type(pid) is not int or pid <= 1 or claim.get("pid") != pid or
                claim.get("uid") != os.getuid() or claim.get("app") != str(self.app) or
                type(claim.get("launcherPid")) is not int):
            reject("PID or app is outside the active workflow claim")
        owned(self.profile, stat.S_ISDIR, 0o700)
        if self.app.resolve(strict=True) != self.app or self.staged_app.resolve(strict=True) != self.staged_app:
            reject("Unexpected symlink in packaged app path")
        output = subprocess.check_output(["/bin/ps", "-p", str(pid), "-o", "uid=,pgid=,ppid="],
                                         text=True, timeout=2)
        if tuple(map(int, output.split())) != (os.getuid(), pid, claim["launcherPid"]):
            reject("Process is outside the exact workflow-owned app group")
        expected = self.app / EXECUTABLE
        if expected.resolve(strict=True) != expected or process_path(pid) != expected:
            reject("Running executable is outside the exact packaged app")
        return expected


def execute(channel, helper, request, verified):
    if request == {"operation": "preflight"}:
        return subprocess.check_output([helper, "--preflight"], text=True, timeout=10)
    if (not isinstance(request, dict) or set(request) != {"operation", "pid"} or
            request["operation"] != "dump"):
        reject("Only native preflight and read-only dump are supported")
    pid = request["pid"]
    binary = channel.authorize(pid)
    staged = channel.staged_app / EXECUTABLE
    if staged.resolve(strict=True) != staged:
        reject("Unexpected symlink in staged executable path")
    files = [owned(path, stat.S_ISREG) for path in (binary, staged)]
    identity = (pid, tuple((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) for info in files))
    if identity not in verified:
        with binary.open("rb") as live, staged.open("rb") as source:
            if hashlib.file_digest(live, "sha256").digest() != hashlib.file_digest(source, "sha256").digest():
                reject("Copied executable differs from the verified package")
        verified.add(identity)
    return subprocess.check_output([helper, str(pid), str(channel.app), "dump-web"], text=True, timeout=10)


def serve(channel, helper, wait=240, lifetime=2700):
    deadline = time.monotonic() + wait
    while not channel.directory.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("Workflow did not create the private AX channel")
        time.sleep(0.25)
    owned(channel.run, stat.S_ISDIR, 0o700)
    verified = set()
    with in_channel(channel.directory), socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        socket_path = Path(SOCKET)
        mask = os.umask(0o177)
        try:
            listener.bind(SOCKET)
        finally:
            os.umask(mask)
        info = owned(socket_path, stat.S_ISSOCK, 0o600)
        try:
            listener.listen(2)
            listener.settimeout(0.25)
            print(f"Read-only AX broker ready at {channel.directory}", flush=True)
            deadline = time.monotonic() + lifetime
            while time.monotonic() < deadline and not Path("closed").exists():
                try:
                    conn, _ = listener.accept()
                except TimeoutError:
                    continue
                with conn:
                    conn.settimeout(2)
                    if peer_uid(conn) != os.getuid():
                        continue
                    try:
                        text = execute(channel, helper, receive(conn, REQUEST_LIMIT), verified)
                        send(conn, {"ok": True, "text": text}, REPLY_LIMIT)
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        try:
                            send(conn, {"ok": False, "error": str(error)}, REPLY_LIMIT)
                        except OSError:
                            # The failed client may have disconnected before the reply.
                            continue
        finally:
            if socket_path.exists() and socket_path.lstat().st_ino == info.st_ino:
                socket_path.unlink()


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3.12 -B ax_broker.py /absolute/cv-macos-installed-<run>-<attempt>")
    channel = Channel(Path(sys.argv[1]))
    # Compile from the console operator's trusted checkout, independently of the runner.
    with tempfile.TemporaryDirectory(prefix="sw385-console-ax-") as scratch:
        helper = str(Path(scratch) / "scene_ax")
        source = Path(__file__).resolve().with_name("scene_ax.swift")
        subprocess.run(["/usr/bin/xcrun", "swiftc", str(source), "-o", helper], check=True)
        subprocess.run([helper, "--preflight"], check=True, timeout=10)
        serve(channel, helper)


if __name__ == "__main__":
    main()
