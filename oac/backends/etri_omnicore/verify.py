"""Check XRT hardware context counters for this inference process."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def process_counts(report, pid):
    counts = {"submitted": 0, "completed": 0, "errors": 0}
    for device in report["devices"]:
        for partition in device["aie_partitions"]["partitions"] or []:
            for context in partition["hw_contexts"] or []:
                if str(context["pid"]) == str(pid):
                    counts["submitted"] += int(context["command_submissions"])
                    counts["completed"] += int(context["command_completions"])
                    counts["errors"] += int(context["errors"])
    return counts


def snapshot():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "partitions.json"
        subprocess.run(
            [
                "xrt-smi",
                "examine",
                "--batch",
                "-r",
                "aie-partitions",
                "-f",
                "JSON",
                "-o",
                path,
            ],
            stdout=subprocess.DEVNULL,
            timeout=10,
            check=True,
        )
        try:
            return process_counts(json.loads(path.read_text()), os.getpid())
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Unexpected xrt-smi partition report: {exc}") from exc


def verify(before, after, expected):
    delta = {key: after[key] - value for key, value in before.items()}
    if expected <= 0 or delta != {
        "submitted": expected,
        "completed": expected,
        "errors": 0,
    }:
        raise RuntimeError(
            f"XRT verification failed. Expected {expected} commands, got {delta}"
        )
    return {"pid": os.getpid(), **delta}
