"""Pick the CUDA card a guarded Windows job runs on, before the guard claims it.

The rule of inference `scripts/ci/model_proof_resources.py` (`select_cuda_card` / `choose_card`,
rule `most-free-card-covering-estimate-plus-reserve-v1`), ported without its veda guard
dependency: each poll reads every card's free memory with
`nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits`. A card is refused
(the reason logged, at most once a minute per kind) when it has less free than the job's need plus
the reserve. Among the cards that fit, the one with the most free memory is chosen at once (a tie
goes to the lower index): the job never waits on a short card while another fits. Only when no card
fits does it wait, polling every card, until the budget ends; then it fails without running
anything.

`--override N` (default `$CUDA_GPU_OVERRIDE`, a workflow's optional card input) skips the selection: card N is written as given
and the guard admits or waits for that card alone.

The chosen card goes to `$GITHUB_ENV` as CUDA_VISIBLE_DEVICES, NVIDIA_VISIBLE_DEVICES and
SCENEWORKS_GPU_ID (the guard's `--probe-visible` and `--require-physical-index`), with
SCENEWORKS_CUDA_REMAINING_BUDGET_MINUTES: the budget left after the wait, which the guard then
spends, so selection and guard together stay within the job's one budget. The selection record is
written to `--receipt`. Card indices are nvidia-smi's, which are PCI bus order
(CUDA_DEVICE_ORDER=PCI_BUS_ID).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

RULE = "most-free-card-covering-need-plus-reserve-v1"
QUERY = ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"]
POLL_SECONDS = 15
NOTICE_SECONDS = 60
READ_TIMEOUT_SECONDS = 30


def read_cards(run=subprocess.run) -> list[dict]:
    """Every card nvidia-smi lists: index, UUID and free MiB."""
    output = run(QUERY, capture_output=True, text=True, timeout=READ_TIMEOUT_SECONDS, check=True).stdout
    cards = []
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3 or not fields[0].isdecimal() or not fields[2].isdecimal():
            raise RuntimeError(f"unexpected nvidia-smi line: {line!r}")
        cards.append({"index": int(fields[0]), "uuid": fields[1], "free_mib": int(fields[2])})
    if not cards or len({card["index"] for card in cards}) != len(cards):
        raise RuntimeError(f"nvidia-smi listed no cards or a repeated index: {output!r}")
    return cards


def assess(cards: list[dict], required_mib: int) -> list[dict]:
    """Each card with its refusal, if it has less free than `required_mib`."""
    return [dict(card, **({} if card["free_mib"] >= required_mib else
                          {"refusal": f"{card['free_mib']} MiB free < {required_mib} MiB required"}))
            for card in cards]


def choose(assessed: list[dict]) -> dict | None:
    """The fitting card with the most free memory (lower index on a tie), or None."""
    fits = [card for card in assessed if "refusal" not in card]
    return max(fits, key=lambda card: (card["free_mib"], -card["index"])) if fits else None


def select(need_mib: int, reserve_mib: int, deadline: float, *, reader=None,
           clock=time.monotonic, pause=time.sleep, log=sys.stderr) -> tuple[dict | None, dict]:
    """Poll until a card fits or `deadline`; return the chosen card (or None) and the record."""
    reader = reader or read_cards
    required = need_mib + reserve_mib
    started, polls, last_notice, last_kind = clock(), 0, -math.inf, None
    while True:
        polls += 1
        try:
            assessed = assess(reader(), required)
            error = None
        except (OSError, RuntimeError, subprocess.SubprocessError) as failure:
            assessed, error = [], f"nvidia-smi failed: {str(failure)[:200]}"
        chosen = choose(assessed)
        record = {"rule": RULE, "need_mib": need_mib, "reserve_mib": reserve_mib,
                  "required_free_mib": required, "polls": polls,
                  "wait_seconds": round(clock() - started, 1), "cards": assessed}
        if error:
            record["error"] = error
        if chosen is not None:
            record.update(chosen_index=chosen["index"], chosen_uuid=chosen["uuid"])
            print(f"CUDA card selected: index {chosen['index']} {chosen['uuid']} ({chosen['free_mib']} MiB "
                  f"free, the most of {sum('refusal' not in c for c in assessed)} fitting card(s))",
                  file=log, flush=True)
            return chosen, record
        reason = error or "; ".join(f"card {c['index']} refused: {c['refusal']}" for c in assessed)
        kind = re.sub(r"\d+", "N", reason)
        if kind != last_kind or clock() - last_notice >= NOTICE_SECONDS:
            print(f"CUDA card selection waiting: {reason}; no card fits", file=log, flush=True)
            last_notice, last_kind = clock(), kind
        remaining = deadline - clock()
        if remaining <= 0:
            return None, record
        pause(min(POLL_SECONDS, remaining))


def write_env(path: Path, values: dict) -> None:
    with path.open("a", encoding="utf-8") as env:
        for key, value in values.items():
            env.write(f"{key}={value}\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--need-mib", type=int, required=True, help="free MiB the job needs (the guard's --min-free-mib)")
    parser.add_argument("--reserve-mib", type=int, default=1024, help="margin above the need (default 1024)")
    parser.add_argument("--budget-minutes", type=float, required=True, help="the job's whole guard budget")
    parser.add_argument("--override", default=os.environ.get("CUDA_GPU_OVERRIDE", ""),
                        help="a card index to use without selection; empty selects (default $CUDA_GPU_OVERRIDE)")
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.need_mib <= 0 or args.reserve_mib < 0 or not (math.isfinite(args.budget_minutes) and args.budget_minutes > 0):
        raise SystemExit("--need-mib, --reserve-mib and --budget-minutes must be positive")
    env_file = Path(os.environ["GITHUB_ENV"])
    started = time.monotonic()
    override = args.override.strip()
    if override:
        if not override.isdecimal():
            raise SystemExit(f"--override must be a card index, got {override!r}")
        index, record = int(override), {"rule": "override", "chosen_index": int(override)}
    else:
        chosen, record = select(args.need_mib, args.reserve_mib, started + args.budget_minutes * 60)
        if chosen is None:
            args.receipt.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(f"::error::no CUDA card had {args.need_mib + args.reserve_mib} MiB free within "
                  f"{args.budget_minutes} minutes; nothing ran", flush=True)
            return 1
        index = chosen["index"]
    remaining = args.budget_minutes - (time.monotonic() - started) / 60
    record["remaining_budget_minutes"] = round(remaining, 2)
    args.receipt.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if remaining < 1:
        print("::error::the card selection used the whole budget; nothing ran", flush=True)
        return 1
    write_env(env_file, {"CUDA_VISIBLE_DEVICES": index, "NVIDIA_VISIBLE_DEVICES": index,
                         "SCENEWORKS_GPU_ID": index,
                         "SCENEWORKS_CUDA_REMAINING_BUDGET_MINUTES": f"{remaining:.1f}"})
    print(json.dumps({"cuda_card": index, "rule": record["rule"],
                      "remaining_budget_minutes": round(remaining, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
