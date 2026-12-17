"""Build the encoder-free HF hub for the Iris depth / restoration smokes (sc-25690).

    clone_hub.py <destination root> <hub repo dir>@<revision>[,<revision>...]...

Each `models--org--name` directory is rebuilt under the destination as a real directory tree whose
files are real COPIES of the resolved hub blobs. The shared hub is the Hugging Face hub on the
Tower SMB share (HF_HUB_CACHE, else the models mount; see run.sh), so an APFS clone (`cp -c`) is
impossible; the destination is the job's scratch ($RUNNER_TEMP on the DevHost volume). A copy
has its own inode — unlike a hard link into the shared hub — so nothing a job writes through the
encoder-free hub can reach the shared hub. (A symlink is not an option either: the worker
canonicalizes a training base path and requires it inside the app-managed hub.)

Only what the job needs is copied: the named pinned snapshot(s), the blobs they point to, and the
repo's refs. Other revisions in the shared hub and unfinished `*.incomplete` downloads are left
out. The destination must have room for every byte to copy plus a margin; this is checked before
anything is copied.

A blob that the repo reaches more than once (`blobs/<sha>` and each snapshot entry that links to
it) is copied once; its other paths are hard links to that copy inside the destination, never to
the shared hub. Every file is checked: it must be its own file (not the shared blob's device and
inode), the shared blob's link count must be what it was, and its size must match the shared blob.
"""

import os
import re
import shutil
import sys

REVISION = re.compile(r"^[0-9a-f]{40}$")
MARGIN_BYTES = 2 * 1024**3


def _files(top):
    for here, _dirs, files in os.walk(top, followlinks=True):
        for name in sorted(files):
            if not name.endswith(".incomplete"):
                yield os.path.join(here, name)


def plan_repo(repo, revisions):
    """The (resolved source, path relative to the repo) pairs to copy for these revisions."""
    repo = os.path.normpath(repo)
    blobs = os.path.realpath(os.path.join(repo, "blobs"))
    entries, seen = [], set()

    def add(source, rel):
        if rel not in seen:
            seen.add(rel)
            entries.append((source, rel))

    for revision in revisions:
        if not REVISION.match(revision):
            raise SystemExit(f"{revision!r} is not an exact 40-character revision")
        snapshot = os.path.join(repo, "snapshots", revision)
        if not os.path.isdir(snapshot):
            raise SystemExit(f"{repo} has no pinned snapshot {revision}")
        for path in _files(snapshot):
            source = os.path.realpath(path)
            if os.path.dirname(source) == blobs:
                # Keep the hub layout: the blob is a real file, the snapshot entry links to it.
                add(source, os.path.join("blobs", os.path.basename(source)))
            add(source, os.path.relpath(path, repo))
    refs = os.path.join(repo, "refs")
    if os.path.isdir(refs):
        for path in _files(refs):
            add(os.path.realpath(path), os.path.relpath(path, repo))
    return entries


def needed_bytes(plans):
    sources = {source for _repo, entries in plans for source, _rel in entries}
    return sum(os.stat(source).st_size for source in sources)


def check_free_space(dest_root, needed, margin=MARGIN_BYTES):
    free = shutil.disk_usage(dest_root).free
    if free < needed + margin:
        gib = 1024**3
        raise SystemExit(
            f"not enough free space at {dest_root}: the copy needs {needed / gib:.1f} GiB plus a "
            f"{margin / gib:.1f} GiB margin, and {free / gib:.1f} GiB is free"
        )


def clone_repo(repo, entries, dest_root):
    base = os.path.join(dest_root, os.path.basename(os.path.normpath(repo)))
    copied = {}  # resolved shared blob -> its first copy in the destination
    for source, rel in entries:
        target = os.path.join(base, rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        before = os.stat(source)
        if source in copied:
            os.link(copied[source], target)
        else:
            shutil.copyfile(source, target)
            copied[source] = target
        after, made = os.stat(source), os.stat(target)
        if (made.st_dev, made.st_ino) == (before.st_dev, before.st_ino) or after.st_nlink != before.st_nlink:
            raise SystemExit(f"{target} shares its inode with the shared hub blob {source}")
        if made.st_size != before.st_size:
            raise SystemExit(f"{target} is not a whole copy of {source}")
    return len(entries)


def parse_repo(argument):
    repo, sep, revisions = argument.rpartition("@")
    if not sep or not repo:
        raise SystemExit(f"{argument!r}: name the pinned revision(s) as <hub repo dir>@<revision>")
    return repo, revisions.split(",")


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    dest_root = argv[0]
    plans = [(repo, plan_repo(repo, revisions)) for repo, revisions in map(parse_repo, argv[1:])]
    os.makedirs(dest_root, exist_ok=True)
    check_free_space(dest_root, needed_bytes(plans))
    for repo, entries in plans:
        print(f"copied {clone_repo(repo, entries, dest_root)} files of {os.path.basename(os.path.normpath(repo))}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
