"""Recompute the independent control outcomes from the exported measurements."""

import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_async(results):
    controls = read(results / "async-pcm.json")
    rows = controls["pcm_sha256"]
    assert len(rows) == controls["count"] == 48
    assert [row["row"] for row in rows] == list(range(48))
    matches = {
        tag: sum(row[tag] == row["rng_sync"] for row in rows)
        for tag in ("async_base", "async_fix")
    }
    assert matches == controls["pcm_matches_with_sync"]
    print("Matches with sync out of 48", matches)
    for file, key in (("A1", "rng_sync"), ("rng_full", "async_fix")):
        source = results / f"{file}.jsonl"
        if source.exists():
            with source.open(encoding="utf-8") as stream:
                matched = sum(
                    json.loads(next(stream))["pcm_sha256"] == row[key] for row in rows
                )
            print(f"Matches with first 48 rows of {file}", matched)


def verify_interrupted(results):
    path = results / "interrupted-runs.json"
    if not path.exists():
        return
    for name, run in read(path).items():
        rows = run["per_row"]
        assert [row[0] for row in rows] == list(range(1088))
        counts = Counter(row[1] for row in rows)
        assert counts["success"] == run["completed_requests"]
        assert len(rows) - counts["success"] == run["failed_requests"]
        first = next(row[0] for row in rows if row[1] != "success")
        assert first == run["first_failed_row_zero_based"]
        print(name, dict(counts))


def verify_kernels(folder):
    pairs = read(folder / "kernel-runs.json")
    supported = [r for r in pairs if r["rows"] <= 16]
    assert {(r["rank"], r["rows"]) for r in supported} == {
        (rank, size) for rank in (0, 1) for size in range(1, 17)
    }
    for row in pairs:
        for values, name in zip(row["trials"], ("default_us", "tuned_us"), strict=True):
            assert math.isclose(statistics.median(values), row[name])
    print(
        "Faster forced tiles at 1-16 rows",
        sum(r["tuned_us"] < r["default_us"] for r in supported),
        "of",
        len(supported),
    )
    probes = read(folder / "kernel-parity.json")
    assert all(r["samples"] * r["rows"] * 2048 == r["equal_elements"] for r in probes)
    assert all(
        {1, 16, 17, 223} <= {r["rows"] for r in probes if r["rank"] == rank}
        for rank in (0, 1)
    )
    replay = read(folder / "graph-parity.json")
    assert replay["bf16_values"] == replay["steps"] * 2048
    assert replay["experts"] == 256 and replay["differences"] == 0
    print("Graph replay", replay)


if __name__ == "__main__":
    results = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    verify_async(results)
    verify_interrupted(results)
    verify_kernels(Path(__file__).resolve().parent)
