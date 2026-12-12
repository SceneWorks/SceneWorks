"""Reuse exact global predictions for the independent regional comparison."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from metrics import write_json
from models import sha256

RUN_ID = "46301603320"
SOURCE = "0ec15a4e8a13ed0a1fa8525e5005df7eb08d87fa"
ARCHIVE = "e31b66634bccc1b0a87de5ddce1bb68c60dbe78bb567e1b9dc907f68a7685b50"
ARTIFACT_ID = "15327568721"


def restore(archive, work, output):
    if sha256(archive) != ARCHIVE:
        raise ValueError("Unexpected regional replay archive digest")
    with zipfile.ZipFile(archive) as z:
        def read(name):
            return z.read("image-analysis-report/" + name)
        dispatch = json.loads(read("dispatch.json"))
        if (dispatch["source_sha"] != SOURCE or dispatch["run_id"] != RUN_ID
                or dispatch["run_attempt"] != "1" or dispatch["profile"] != "qualification"):
            raise ValueError("Source dispatch identity mismatch")
        # Reproduce the same 168 source pairs, native PNGs and masks before
        # attaching the former run's measured global scores to the cases.
        for local, retained in [(work / "regional" / "cases.json", "regional-cases.json"),
                                (work / "regional_global_inputs.json", "regional_global_inputs.json")]:
            if local.read_bytes() != read(retained):
                raise ValueError(f"Regenerated cohort differs from {retained}")
        frozen = read("frozen-bands.json")
        bands = json.loads(frozen)
        data = read("regional_global_scores.json")
        scores = json.loads(data)
        scorer = scores["scorer"]
        if (scores["global_profile"] != "qualification" or scorer["candidate"] != bands["selected"]
                or scorer["bands_file_sha256"] != hashlib.sha256(frozen).hexdigest()
                or scores["low_score_threshold"] != bands["calibrations"][bands["selected"]]["bands"]["low_below"]):
            raise ValueError("Retained scores do not use the frozen global decision")
        inputs = json.loads(read("regional_global_inputs.json"))
        expected = {r["id"]: r["sha256"] for r in inputs}
        actual = {k: r["input_sha256"] for k, r in scores["scores"].items()}
        if actual != expected or len(expected) != len(inputs):
            raise ValueError("Retained scores do not cover the exact cohort")
        (work / "regional_global_scores.json").write_bytes(data)
        write_json(output / "regional-replay.json", {
            "source_sha": SOURCE, "run_id": RUN_ID, "run_attempt": "1",
            "artifact_id": ARTIFACT_ID, "archive_sha256": ARCHIVE, "global_scorer": scorer,
            "low_score_threshold": scores["low_score_threshold"], "cases": len(inputs),
            "cases_sha256": sha256(work / "regional" / "cases.json"),
            "scores_sha256": hashlib.sha256(data).hexdigest(),
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "work", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    restore(args.archive, args.work, args.output)
