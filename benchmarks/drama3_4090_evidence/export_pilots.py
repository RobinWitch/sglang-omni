"""Summarize the interrupted secondary runs separately from the primary comparison."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
output = Path(sys.argv[2])
output.mkdir(exist_ok=True, parents=True)
report = {}
for name in ("B1", "A2"):
    data = json.loads((root / name / "seedtts/speed_results.json").read_text())
    log = (root / name / "server.log").read_text(errors="replace")
    assert "an illegal memory access was encountered" in log
    assert "Stage process failure reported: pipeline_tp1" in log
    assert "rank 1 sees CUDA_VISIBLE_DEVICES=2" in log
    rows = []
    for index, request in enumerate(data["per_request"]):
        error = request.get("error")
        if request["is_success"]:
            state = "success"
        elif "Cannot connect" in str(error):
            state = "connection_failed"
        elif "Response payload" in str(error):
            state = "interrupted_stream"
        else:
            state = "other_error"
        rows.append((index, state, request["latency_s"], request["audio_duration_s"]))
    report[name] = {
        "variant": "baseline" if name.startswith("A") else "candidate",
        "gpu_pair": [1, 2],
        "first_failed_row_zero_based": next(r[0] for r in rows if r[1] != "success"),
        "completed_requests": data["summary"]["completed_requests"],
        "failed_requests": data["summary"]["failed_requests"],
        "observed_failure": "CUDA illegal memory access, pipeline_tp1 on physical GPU 2",
        "per_row_fields": ["row", "status", "latency_s", "audio_duration_s"],
        "per_row": rows,
    }
(output / "interrupted-runs.json").write_text(
    json.dumps(report, separators=(",", ":")) + "\n"
)
