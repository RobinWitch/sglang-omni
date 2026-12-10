"""Compare the first N ordered SeedTTS waveforms after identical warmup."""

import argparse
import hashlib
import json
import wave
from pathlib import Path


def hashes(folder, count):
    rows = json.loads((folder / "generated.json").read_text())[:count]
    assert len(rows) == count
    values = []
    for row in rows:
        assert row["is_success"]
        with wave.open(row["wav_path"], "rb") as audio:
            assert (
                audio.getnchannels() == 1
                and audio.getframerate() == 44100
                and audio.getsampwidth() == 2
            )
            pcm = audio.readframes(audio.getnframes())
        assert pcm
        values.append((row["sample_id"], hashlib.sha256(pcm).hexdigest()))
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()
    tags = ("rng_sync", "async_base", "async_fix")
    runs = {tag: hashes(args.root / tag / "seedtts", args.count) for tag in tags}
    rows = []
    for index in range(args.count):
        assert len({run[index][0] for run in runs.values()}) == 1
        rows.append({"row": index, **{tag: run[index][1] for tag, run in runs.items()}})
    summary = {
        tag: sum(row[tag] == row["rng_sync"] for row in rows) for tag in tags[1:]
    }
    results = {"count": len(rows), "pcm_matches_with_sync": summary, "pcm_sha256": rows}
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
