"""Download what the Qwen4 / Qwen3.8-27B describer comparison needs, when it is missing (SW-F394 AT2, AT3).

For one tier and one platform it reads the compiled catalog (config/manifests/registry/specs.json):
each describer's download row for that tier on that platform (Qwen4-35B-A3B from the SceneWorks
re-hosts; Qwen3.8-27B from its re-host, or the upstream repository for bf16) and every block-draft
co-requisite row of both entries (Qwen4's RadixArk DFlash2; Qwen3.8's DFlash2 and DSpine), so each
describer's `speculative: auto` makes the choice it makes in the product. Each row is listed on
Hugging Face at its pinned revision; the files its selectors match must total the catalog's size.
Files missing from the hub snapshot, or present at the wrong size, are downloaded anonymously into
the standard hub layout; nothing is downloaded when every file is present at its published size.
It refuses a download that would leave less than --min-free-gb free on the hub's volume.

--dry-run lists the rows, their files and what is missing, and downloads nothing. Runs no model.

    python -I scripts/ci/describer_compare_provision.py --tier q4 --platform macos --hub <hub> [--dry-run]
"""
from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path
import shutil
import sys

SPECS = Path(__file__).resolve().parents[2] / "config" / "manifests" / "registry" / "specs.json"
# Run order of the comparison: Qwen4 first, then Qwen3.8-27B.
ENTRIES = ("vision_describe_qwen4_35b_a3b", "vision_describe_qwen3_8_27b")
TIERS = ("q4", "q8", "bf16")
PLATFORMS = ("macos", "windows", "linux")
# A row without an exact size (the upstream bf16 row's `estimatedSizeBytes`) must list within this.
ESTIMATE_TOLERANCE = 0.01


def rows_for(specs, tier, platform):
    """Every catalog row the comparison needs, as (entry, label, row)."""
    needed = []
    for entry in ENTRIES:
        downloads = specs[entry]["product"]["downloads"]
        tier_rows = [row for row in downloads
                     if row.get("variant") == tier and not row.get("coRequisite")
                     and not row.get("pendingArtifact")
                     and platform in row.get("platforms", PLATFORMS)]
        if len(tier_rows) != 1:
            raise RuntimeError(f"{entry}: expected one {platform} {tier} row, found {len(tier_rows)}")
        needed.append((entry, f"{entry} {tier}", tier_rows[0]))
        drafts = [row for row in downloads if row.get("coRequisite") and not row.get("pendingArtifact")]
        if not drafts:
            raise RuntimeError(f"{entry}: the catalog ships no block-draft co-requisite")
        needed += [(entry, f"{entry} block draft {row['repo']}", row) for row in drafts]
    return needed


def expected_files(row, listing):
    """The listed files the row's selectors match, as {path: size}, checked against the catalog's size."""
    files = {name: size for name, size in listing
             if any(fnmatchcase(name, pattern) for pattern in row["files"])}
    unmatched = [pattern for pattern in row["files"] if not any(fnmatchcase(name, pattern) for name in files)]
    if unmatched or any(not isinstance(size, int) or size <= 0 for size in files.values()):
        raise RuntimeError(f"{row['repo']}@{row['revision']} lists no sized file for {unmatched or row['files']}")
    total = sum(files.values())
    exact = (row.get("footprint") or {}).get("diskSizeBytes")
    if exact is not None:
        if total != exact:
            raise RuntimeError(f"{row['repo']}@{row['revision']} totals {total} bytes, the catalog says {exact}")
    else:
        estimate = row["estimatedSizeBytes"]
        if abs(total - estimate) > estimate * ESTIMATE_TOLERANCE:
            raise RuntimeError(f"{row['repo']}@{row['revision']} totals {total} bytes, the catalog estimates {estimate}")
    return files


def snapshot_dir(hub: Path, row) -> Path:
    return hub / ("models--" + row["repo"].replace("/", "--")) / "snapshots" / row["revision"]


def mismatched(snapshot: Path, files):
    """Files absent from the snapshot or of the wrong size."""
    result = []
    for name, size in sorted(files.items()):
        path = snapshot.joinpath(*name.split("/"))
        if not path.is_file() or path.stat().st_size != size:
            result.append(name)
    return result


def list_row(row):
    from huggingface_hub import HfApi

    info = HfApi().model_info(row["repo"], revision=row["revision"], files_metadata=True, token=False)
    if info.sha != row["revision"]:
        raise RuntimeError(f"{row['repo']} resolved {row['revision']} to {info.sha}")
    return [(sibling.rfilename, sibling.size) for sibling in info.siblings]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tier", required=True, choices=TIERS)
    parser.add_argument("--platform", required=True, choices=PLATFORMS)
    parser.add_argument("--hub", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    args = parser.parse_args(argv)
    if not args.hub.is_absolute():
        raise RuntimeError(f"--hub must be absolute, got {args.hub}")
    if not args.dry_run:
        args.hub.mkdir(parents=True, exist_ok=True)
    specs = json.loads(SPECS.read_text(encoding="utf-8"))
    plan = []
    for entry, label, row in rows_for(specs, args.tier, args.platform):
        files = expected_files(row, list_row(row))
        missing = mismatched(snapshot_dir(args.hub, row), files)
        plan.append({
            "entry": entry, "label": label, "repo": row["repo"], "revision": row["revision"],
            "selectors": row["files"], "files": len(files), "bytes": sum(files.values()),
            "missing": len(missing), "missingBytes": sum(files[name] for name in missing),
        })
        if args.dry_run or not missing:
            print(f"{label}: {row['repo']}@{row['revision']} {len(files)} files, "
                  f"{sum(files.values())} bytes, {len(missing)} missing", flush=True)
            continue
        need = sum(files[name] for name in missing)
        free = shutil.disk_usage(args.hub).free
        if (free - need) / 1e9 < args.min_free_gb:
            raise RuntimeError(f"{free / 1e9:.1f} GB free; the {need / 1e9:.1f} GB {label} download "
                               f"would leave less than {args.min_free_gb:.0f} GB")
        print(f"{label}: downloading {len(missing)} of {len(files)} files ({need / 1e9:.1f} GB)", flush=True)
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=row["repo"], repo_type="model", revision=row["revision"],
                          allow_patterns=row["files"], cache_dir=str(args.hub), token=False, max_workers=4)
        still = mismatched(snapshot_dir(args.hub, row), files)
        if still:
            raise RuntimeError(f"{label}: files have the wrong size after download: {still}")
    print(json.dumps({"tier": args.tier, "platform": args.platform, "hub": str(args.hub),
                      "dryRun": args.dry_run, "rows": plan}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as error:
        print(f"::error::{error}", file=sys.stderr)
        sys.exit(1)
