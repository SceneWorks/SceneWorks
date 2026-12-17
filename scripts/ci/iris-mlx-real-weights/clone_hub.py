"""Build the encoder-free HF hub for the Iris depth / restoration smokes (sc-25690).

    clone_hub.py <destination root> <hub repo dir>...

Each `models--org--name` directory is rebuilt under the destination as a real directory tree whose
files are real COPIES of the resolved hub blobs. The shared hub is the Hugging Face hub on the
Tower SMB share (HF_HUB_CACHE, else the models mount; see run.sh), so an APFS clone (`cp -c`) is
impossible; the destination is the job's scratch ($RUNNER_TEMP on the DevHost volume). A copy
has its own inode — unlike a hard link into the shared hub — so nothing a job writes through the
encoder-free hub can reach the shared hub. (A symlink is not an option either: the worker
canonicalizes a training base path and requires it inside the app-managed hub.)

A blob that the repo reaches more than once (`blobs/<sha>` and each snapshot entry that links to
it) is copied once; its other paths are hard links to that copy inside the destination, never to
the shared hub. Every file is checked: it must be its own inode (not the shared blob's), the shared
blob's link count must be what it was, and its size must match the shared blob.
"""

import os
import shutil
import sys


def clone_repo(repo, dest_root):
    base = os.path.join(dest_root, os.path.basename(os.path.normpath(repo)))
    copied = {}  # resolved shared blob -> its first copy in the destination
    cloned = 0
    for here, _dirs, files in os.walk(repo, followlinks=True):
        rel = os.path.relpath(here, repo)
        os.makedirs(os.path.join(base, rel), exist_ok=True)
        for name in files:
            source = os.path.realpath(os.path.join(here, name))
            target = os.path.join(base, rel, name)
            before = os.stat(source)
            if source in copied:
                os.link(copied[source], target)
            else:
                shutil.copyfile(source, target)
                copied[source] = target
            after, made = os.stat(source), os.stat(target)
            if made.st_ino == before.st_ino or after.st_nlink != before.st_nlink:
                raise SystemExit(f"{target} shares its inode with the shared hub blob {source}")
            if made.st_size != before.st_size:
                raise SystemExit(f"{target} is not a whole copy of {source}")
            cloned += 1
    return cloned


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    dest_root, repos = argv[0], argv[1:]
    os.makedirs(dest_root, exist_ok=True)
    for repo in repos:
        print(f"copied {clone_repo(repo, dest_root)} files of {os.path.basename(repo)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
