"""Export numeric SeedTTS results and PCM hashes without texts, audio, paths or hostnames."""

import argparse
import csv
import hashlib
import json
import statistics
import wave
from collections import Counter, defaultdict
from pathlib import Path

RUNS = {"A1": 1088, "B2": 1088, "B3": 128, "A3": 128}
PAIRS = (("A1", "B2"), ("A3", "B3"))
SPEED = (
    "latency_s",
    "audio_duration_s",
    "rtf",
    "audio_ttfp_s",
    "audio_chunk_count",
    "prompt_tokens",
    "completion_tokens",
    "first_audio_payload_bytes",
    "max_playback_underrun_s",
    "finish_reason",
    "inter_chunk_s",
    "chunk_audio_duration_s",
)
ERRORS = ("substitutions", "deletions", "insertions", "hits", "wer")
PERFORMANCE = (
    "completed_requests",
    "failed_requests",
    "max_token_hits",
    "wall_clock_s",
    "prompt_tokens_total",
    "output_tokens_total",
    "output_throughput",
    "inter_chunk_mean_s",
    "inter_chunk_p95_s",
    "max_playback_underrun_max_s",
    "audio_throughput_s_per_s",
    "throughput_qps",
    "rtf_mean",
    "latency_mean_s",
    "latency_median_s",
    "latency_p95_s",
    "latency_p99_s",
    "audio_ttfp_mean_s",
    "audio_ttfp_median_s",
    "audio_ttfp_p95_s",
    "audio_ttfp_p99_s",
    "audio_duration_mean_s",
)
COMPARE = (
    "audio_throughput_s_per_s",
    "rtf_mean",
    "latency_mean_s",
    "latency_p95_s",
    "audio_ttfp_median_s",
    "audio_ttfp_p95_s",
    "after_first_payload_mean_s",
)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def pcm_hash(path):
    with wave.open(str(path), "rb") as audio:
        assert (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) == (
            1,
            2,
            44100,
        )
        payload = audio.readframes(audio.getnframes())
        assert payload and len(payload) == audio.getnframes() * 2
        return hashlib.sha256(payload).hexdigest()


def indexed(rows, name="id"):
    result = {row[name]: row for row in rows}
    assert len(result) == len(rows)
    assert all(row["is_success"] for row in rows)
    return result


def summarize_run(root, run, ids, output):
    folder = root / run
    result_dir = folder / "seedtts"
    speed, wer, similarity = (
        json.loads((result_dir / f"{kind}_results.json").read_text())
        for kind in ("speed", "wer", "similarity")
    )
    requests = indexed(speed["per_request"])
    words = indexed(wer["per_sample"])
    speakers = indexed(similarity["per_sample"])
    assert requests.keys() == words.keys() == speakers.keys() == set(ids)
    assert all(words[sample]["is_transcribed"] for sample in ids)
    assert all(
        info["summary"]["evaluated"] == RUNS[run] and info["summary"]["skipped"] == 0
        for info in (wer, similarity)
    )
    assert speed["summary"]["failed_requests"] == 0
    summary = {key: speed["summary"][key] for key in PERFORMANCE}
    asr = json.loads((result_dir / "asr_speed_results.json").read_text())
    assert asr["evaluated"] == RUNS[run] and asr["failed_requests"] == 0
    summary["asr_total_time_s"] = asr["asr_total_time_s"]
    summary["asr_concurrency"] = asr["asr_concurrency"]
    summary["completion_reasons"] = dict(
        Counter(row["finish_reason"] for row in requests.values())
    )
    summary["after_first_payload_mean_s"] = statistics.mean(
        row["latency_s"] - row["audio_ttfp_s"] for row in requests.values()
    )
    summary["wer_corpus"] = wer["summary"]["wer_corpus"]
    summary["high_wer_count"] = wer["summary"]["n_above_50_pct_wer"]
    summary["speaker_similarity"] = similarity["summary"]["speaker_similarity_mean"]
    summary["startup_s"] = round(
        float((folder / "ready").read_text()) - float((folder / "start").read_text()), 2
    )
    memory = defaultdict(list)
    with (folder / "gpu.csv").open() as source:
        for row in csv.reader(source):
            memory[int(row[1])].append(int(row[2]))
    assert len(memory) == 2
    summary["peak_mib_per_gpu"] = {str(i): max(values) for i, values in memory.items()}
    summary["samples_per_gpu"] = {str(i): len(values) for i, values in memory.items()}
    rows = []
    with (output / f"{run}.jsonl").open("w", encoding="utf-8") as sink:
        for index, sample in enumerate(ids):
            request = requests[sample]
            row = {"row": index, "pcm_sha256": pcm_hash(request["wav_path"])}
            row.update({key: request[key] for key in SPEED})
            row.update({key: words[sample][key] for key in ERRORS})
            row["speaker_similarity"] = speakers[sample]["speaker_similarity"]
            assert (
                row["audio_ttfp_s"] is not None
                and row["latency_s"] >= row["audio_ttfp_s"]
            )
            assert row["audio_duration_s"] > 0 and row["speaker_similarity"] is not None
            sink.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            rows.append(row)
    return summary, rows


def validate(summary, rows):
    assert len(rows) == summary["completed_requests"]
    assert summary["failed_requests"] == 0
    assert [row["row"] for row in rows] == list(range(len(rows)))
    assert (
        sum(row["completion_tokens"] for row in rows) == summary["output_tokens_total"]
    )
    assert sum(row["prompt_tokens"] for row in rows) == summary["prompt_tokens_total"]
    throughput = sum(row["audio_duration_s"] for row in rows) / summary["wall_clock_s"]
    assert abs(throughput - summary["audio_throughput_s_per_s"]) < 0.001
    subs, dels, ins, hits = (sum(row[key] for row in rows) for key in ERRORS[:4])
    assert (
        abs((subs + dels + ins) / (subs + dels + hits) - summary["wer_corpus"]) < 1e-8
    )
    assert (
        abs(
            statistics.mean(row["speaker_similarity"] for row in rows)
            - summary["speaker_similarity"]
        )
        < 1e-5
    )
    assert (
        abs(
            statistics.mean(row["latency_s"] for row in rows)
            - summary["latency_mean_s"]
        )
        < 0.001
    )


def compare(summaries, rows):
    results = {}
    for baseline, candidate in PAIRS:
        before, after = summaries[baseline], summaries[candidate]
        assert before["peak_mib_per_gpu"].keys() == after["peak_mib_per_gpu"].keys()
        results[f"{baseline}_to_{candidate}"] = {
            "requests_per_arm": RUNS[baseline],
            "pcm_matches": sum(
                a["pcm_sha256"] == b["pcm_sha256"]
                for a, b in zip(rows[baseline], rows[candidate], strict=True)
            ),
            "percent_change": {
                key: round(100 * (after[key] / before[key] - 1), 4) for key in COMPARE
            },
            "wer_change_percentage_points": 100
            * (after["wer_corpus"] - before["wer_corpus"]),
            "speaker_similarity_change": after["speaker_similarity"]
            - before["speaker_similarity"],
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, help="Private run directory. Omit to verify exported data."
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--include-async",
        action="store_true",
        help="Also check a separate 1,088-row async run.",
    )
    args = parser.parse_args()
    if args.include_async:
        RUNS["rng_full"] = 1088
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    summaries, rows = {}, {}
    if args.root:
        ids = [
            line.split("|", 1)[0]
            for line in (args.root / "assets/seed/meta.lst").read_text().splitlines()
        ]
        assert len(ids) == len(set(ids)) == 1088
        for run, count in RUNS.items():
            summaries[run], rows[run] = summarize_run(
                args.root, run, ids[:count], output
            )
        write_json(output / "runs.json", summaries)
    else:
        summaries = json.loads((output / "runs.json").read_text())
        if "rng_full" in summaries:
            RUNS["rng_full"] = 1088
        for run in RUNS:
            rows[run] = [
                json.loads(line)
                for line in (output / f"{run}.jsonl").read_text().splitlines()
            ]
    for run in RUNS:
        assert len(rows[run]) == RUNS[run]
        validate(summaries[run], rows[run])
    comparison = compare(summaries, rows)
    if "rng_full" in RUNS:
        reference = rows["A1"]
        comparison["async_quality_cross_pair"] = {
            "requests": len(reference),
            "pcm_matches_with_A1": sum(
                a["pcm_sha256"] == b["pcm_sha256"]
                for a, b in zip(reference, rows["rng_full"], strict=True)
            ),
            "wer_corpus": summaries["rng_full"]["wer_corpus"],
            "speaker_similarity": summaries["rng_full"]["speaker_similarity"],
        }
    if args.root:
        write_json(output / "comparison.json", comparison)
    else:
        assert comparison == json.loads((output / "comparison.json").read_text())
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
